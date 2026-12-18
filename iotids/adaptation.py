"""Analyst feedback and incremental prototype adaptation on frozen embeddings.

Optional downstream component. Never alters frozen core checkpoints,
normalization statistics, old class prototypes or calibrated thresholds.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from iotids.data import read_cache, read_json
from iotids.detection import PrototypeDetector
from iotids.model import TrafficModel

UNKNOWN = -1
UNKNOWN_PREDICTION = UNKNOWN


def split_discovery_future_query(record_ids, salt='iotids-discovery-future-v1'):
    """Deterministically split unique record IDs 50/50 without accessing labels."""
    ids = np.asarray(record_ids, dtype=np.int64)
    if ids.ndim != 1 or len(ids) != len(np.unique(ids)):
        raise ValueError('record_ids must be 1-dimensional and unique')
    is_discovery = np.empty(len(ids), dtype=bool)
    for idx, rid in enumerate(ids):
        digest = hashlib.sha256(f'{salt}:{int(rid)}'.encode('utf-8')).digest()
        is_discovery[idx] = (int.from_bytes(digest[:8], 'big') % 2) == 0
    discovery_ids = ids[is_discovery]
    future_ids = ids[~is_discovery]
    rule = {
        'salt': salt,
        'hash': 'sha256',
        'total_records': int(len(ids)),
        'discovery_records': int(len(discovery_ids)),
        'future_query_records': int(len(future_ids)),
    }
    return discovery_ids, future_ids, rule


def _join_by_id(target_ids, source_ids, name):
    """Map target_ids onto source_ids strictly by record ID, never by position."""
    src = np.asarray(source_ids, dtype=np.int64)
    if len(src) != len(np.unique(src)):
        raise ValueError(f'Duplicate record_id values in {name}')
    lookup = {int(rid): i for i, rid in enumerate(src)}
    positions = np.empty(len(target_ids), dtype=np.int64)
    for out_i, rid in enumerate(target_ids):
        key = int(rid)
        if key not in lookup:
            raise KeyError(f'Missing record_id {key} in {name}')
        positions[out_i] = lookup[key]
    return positions


def load_discovery_bundle(discovery_dir):
    """Load exported discovery and future-query artifacts joined by record ID."""
    root = Path(discovery_dir)
    manifests = sorted(root.rglob('manifest.json'))
    if not manifests:
        raise FileNotFoundError(f'No manifest.json found under {root}')
    export_dir = manifests[0].parent
    groups_dir = export_dir.parent / 'groups'
    if not (groups_dir / 'review_list.json').exists():
        review_files = sorted(root.rglob('review_list.json'))
        if not review_files:
            raise FileNotFoundError(f'No review_list.json found under {root}')
        groups_dir = review_files[0].parent

    manifest = read_json(export_dir / 'manifest.json')
    ref = np.load(export_dir / 'reference.npz', allow_pickle=False)
    alerts = np.load(export_dir / 'discovery_alerts.npz', allow_pickle=False)
    future = np.load(export_dir / 'future_query.npz', allow_pickle=False)
    future_all_ids = np.asarray(np.load(export_dir / 'future_query_ids.npy', allow_pickle=False), dtype=np.int64)
    eval_truth = np.load(export_dir / 'evaluation_truth.npz', allow_pickle=False)
    future_truth = np.load(export_dir / 'future_truth.npz', allow_pickle=False)
    assignments = np.load(groups_dir / 'assignments.npz', allow_pickle=False)
    review_list = read_json(groups_dir / 'review_list.json')

    alert_ids = np.asarray(alerts['record_id'], dtype=np.int64)
    future_ids = np.asarray(future['record_id'], dtype=np.int64)
    if np.intersect1d(alert_ids, future_ids).size or np.intersect1d(alert_ids, future_all_ids).size:
        raise ValueError('Discovery alerts and future-query IDs are not disjoint')

    assign_pos = _join_by_id(alert_ids, assignments['record_id'], 'assignments.npz')
    eval_pos = _join_by_id(alert_ids, eval_truth['record_id'], 'evaluation_truth.npz')
    fut_pos = _join_by_id(future_ids, future_truth['record_id'], 'future_truth.npz')

    detector = AdaptivePrototypeDetector(
        mean=ref['detector_mean'],
        scale=ref['detector_scale'],
        centers=ref['prototype_centers'],
        classes=ref['prototype_classes'],
        threshold=float(manifest['threshold']),
        known_classes=list(manifest['known_classes']),
    )
    scores, nearest = detector.score(alerts['z'])
    max_diff = float(np.max(np.abs(scores - alerts['novelty_score']))) if len(alert_ids) else 0.0
    if max_diff > 1e-4 or not np.array_equal(nearest, np.asarray(alerts['nearest_known'], dtype=np.int64)):
        raise ValueError(f'Recomputed detector outputs diverged from discovery_alerts.npz (diff={max_diff})')

    return {
        'run_root': str(export_dir.parent),
        'manifest': manifest,
        'detector': detector,
        'max_score_reproduction_diff': max_diff,
        'discovery_record_id': alert_ids,
        'discovery_z': np.asarray(alerts['z'], dtype=np.float32),
        'discovery_novelty_score': np.asarray(alerts['novelty_score'], dtype=np.float32),
        'discovery_nearest_known': np.asarray(alerts['nearest_known'], dtype=np.int64),
        'discovery_group': np.asarray(assignments['group'][assign_pos], dtype=np.int64),
        'discovery_family': np.asarray([str(x) for x in eval_truth['family'][eval_pos]], dtype=object),
        'discovery_subtype': np.asarray([str(x) for x in eval_truth['subtype'][eval_pos]], dtype=object),
        'discovery_heldout': np.asarray(eval_truth['heldout'][eval_pos], dtype=bool),
        'future_record_id': future_ids,
        'future_all_record_id': future_all_ids,
        'future_z': np.asarray(future['z'], dtype=np.float32),
        'future_family': np.asarray([str(x) for x in future_truth['family'][fut_pos]], dtype=object),
        'future_subtype': np.asarray([str(x) for x in future_truth['subtype'][fut_pos]], dtype=object),
        'future_heldout': np.asarray(future_truth['heldout'][fut_pos], dtype=bool),
        'review_record_ids': [int(x) for x in review_list['record_ids']],
        'review_groups': [int(x) for x in review_list['groups']],
    }


def load_frozen_detector_artifacts(run_dir):
    """Load frozen prototypes, calibrated threshold and class names from a core run."""
    run_dir = Path(run_dir)
    proto = np.load(run_dir / 'prototypes_1.npz')
    metrics = read_json(run_dir / 'metrics.json')
    known_classes = list(metrics['known_classes'])
    return {
        'mean': np.asarray(proto['mean'], dtype=np.float64),
        'scale': np.asarray(proto['scale'], dtype=np.float64),
        'centers': np.asarray(proto['centers'], dtype=np.float64),
        'classes': np.asarray(proto['classes'], dtype=np.int64),
        'threshold': float(metrics['detectors']['prototype_1']['threshold']),
        'known_classes': known_classes,
        'benign_id': known_classes.index('Benign'),
        'cache_fingerprint': metrics.get('cache_fingerprint'),
    }


@torch.no_grad()
def reproduce_embeddings_and_scores(run_dir, cache_dir, part, device='cpu', batch_size=4096):
    """Reproduce frozen encoder embeddings and prototype scores for one cache split."""
    run_dir, cache_dir = Path(run_dir), Path(cache_dir)
    state, meta = read_json(cache_dir / 'transform.json'), read_json(cache_dir / 'metadata.json')
    artifacts = load_frozen_detector_artifacts(run_dir)
    if artifacts['cache_fingerprint'] and meta.get('cache_fingerprint') != artifacts['cache_fingerprint']:
        raise ValueError('Cache fingerprint mismatch with frozen checkpoint metrics')

    device = torch.device(device)
    sd = torch.load(run_dir / 'best.pt', map_location=device, weights_only=False)['state_dict']
    hidden, idx = [], 0
    while f'encoder.{idx}.weight' in sd:
        hidden.append(int(sd[f'encoder.{idx}.weight'].shape[0]))
        idx += 4
    embedding = hidden.pop()
    model = TrafficModel(state, len(artifacts['known_classes']), hidden=tuple(hidden), embedding=embedding).to(device)
    model.load_state_dict(sd)
    model.eval()

    x, missing, y = read_cache(cache_dir, part)
    z = np.empty((len(x), embedding), dtype=np.float32)
    for start in range(0, len(x), batch_size):
        xx = torch.as_tensor(np.array(x[start:start + batch_size], copy=True), device=device)
        mm = torch.as_tensor(np.array(missing[start:start + batch_size], copy=True), device=device)
        z[start:start + len(xx)] = model.encode(xx, mm).cpu().numpy()

    detector = PrototypeDetector()
    detector.mean, detector.scale = artifacts['mean'], artifacts['scale']
    detector.centers, detector.classes = artifacts['centers'], artifacts['classes']
    scores, nearest = detector.score(z)
    return {
        'record_id': np.asarray(np.load(cache_dir / f'{part}.indices.npy'), dtype=np.int64),
        'z': z,
        'novelty_score': scores,
        'nearest_known': nearest,
        'y': np.asarray(y, dtype=np.int64),
    }


def export_discovery_and_future_buffers(run_dir, cache_dir, output_dir, device='cpu', batch_size=4096, salt='iotids-discovery-future-v1'):
    """Export label-free discovery alerts, disjoint future-query vectors and separate truth."""
    run_dir, cache_dir, output_dir = Path(run_dir), Path(cache_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = read_json(cache_dir / 'metadata.json')
    threshold = load_frozen_detector_artifacts(run_dir)['threshold']

    known_out = reproduce_embeddings_and_scores(run_dir, cache_dir, 'test_known', device, batch_size)
    unknown_out = reproduce_embeddings_and_scores(run_dir, cache_dir, 'test_unknown', device, batch_size)

    all_ids = np.r_[known_out['record_id'], unknown_out['record_id']]
    all_z = np.r_[known_out['z'], unknown_out['z']]
    all_scores = np.r_[known_out['novelty_score'], unknown_out['novelty_score']]
    all_nearest = np.r_[known_out['nearest_known'], unknown_out['nearest_known']]
    known_names = np.asarray(meta['known_classes'], dtype=object)
    all_families = np.r_[known_names[known_out['y']], np.full(len(unknown_out['y']), meta['holdout'], dtype=object)]

    discovery_ids, future_ids, split_rule = split_discovery_future_query(all_ids, salt=salt)
    disc_pos = _join_by_id(discovery_ids, all_ids, 'all_ids')
    fut_pos = _join_by_id(future_ids, all_ids, 'all_ids')
    alert_pos = disc_pos[all_scores[disc_pos] > threshold]

    np.savez_compressed(output_dir / 'discovery_alerts.npz', record_id=all_ids[alert_pos], z=all_z[alert_pos],
                        novelty_score=all_scores[alert_pos], nearest_known=all_nearest[alert_pos])
    np.savez_compressed(output_dir / 'future_query.npz', record_id=all_ids[fut_pos], z=all_z[fut_pos],
                        novelty_score=all_scores[fut_pos], nearest_known=all_nearest[fut_pos])
    np.savez_compressed(output_dir / 'evaluation_truth.npz', record_id=all_ids, true_family=all_families.astype(str))
    np.savez_compressed(output_dir / 'split_ids.npz', discovery_id=discovery_ids, future_query_id=future_ids)
    (output_dir / 'split_rule.json').write_text(json.dumps(split_rule, indent=2), encoding='utf-8')
    return {'split_rule': split_rule, 'discovery_alerts_count': int(len(alert_pos)),
            'future_query_count': int(len(fut_pos)), 'threshold': threshold}


class AnalystFeedbackOracle:
    """Simulated analyst revealing labels only for queried discovery record IDs."""

    def __init__(self, record_ids, true_families, allowed_discovery_ids=None):
        ids = np.asarray(record_ids, dtype=np.int64)
        families = [str(f) for f in true_families]
        if len(ids) != len(families):
            raise ValueError('record_ids and true_families must have identical length')
        self._truth = {}
        for rid, fam in zip(ids, families):
            key = int(rid)
            if key in self._truth and self._truth[key] != fam:
                raise ValueError(f'Conflicting family labels for record_id {key}')
            self._truth[key] = fam
        self._allowed = None if allowed_discovery_ids is None else {int(x) for x in allowed_discovery_ids}

    @classmethod
    def from_npz(cls, truth_npz_path, allowed_discovery_ids=None):
        data = np.load(truth_npz_path, allow_pickle=False)
        key = 'family' if 'family' in data.files else 'true_family'
        return cls(data['record_id'], data[key], allowed_discovery_ids=allowed_discovery_ids)

    def query(self, queried_record_ids, manual_labels=None):
        """Return (record_id, confirmed_family) pairs strictly for queried discovery IDs."""
        responses = []
        for rid in queried_record_ids:
            key = int(rid)
            if self._allowed is not None and key not in self._allowed:
                raise ValueError(f'Queried record_id {key} is outside the discovery buffer')
            if manual_labels is not None:
                if key not in manual_labels:
                    raise KeyError(f'Missing manual label for queried record_id {key}')
                responses.append((key, str(manual_labels[key])))
            else:
                if key not in self._truth:
                    raise KeyError(f'Unknown record_id {key} in analyst oracle')
                responses.append((key, self._truth[key]))
        return responses


class AdaptivePrototypeDetector:
    """Frozen-encoder prototype detector supporting incremental new-family prototypes."""

    def __init__(self, mean, scale, centers, classes, threshold, known_classes, benign_id=None):
        self.old_mean = np.array(mean, dtype=np.float64, copy=True)
        self.old_scale = np.array(scale, dtype=np.float64, copy=True)
        self.old_centers = np.array(centers, dtype=np.float64, copy=True)
        self.old_classes = np.array(classes, dtype=np.int64, copy=True)
        self.threshold = float(threshold)
        self.known_classes = list(known_classes)
        self.benign_id = self.known_classes.index('Benign') if benign_id is None else int(benign_id)

        self.mean = self.old_mean.copy()
        self.scale = self.old_scale.copy()
        self.centers = self.old_centers.copy()
        self.classes = self.old_classes.copy()
        self.class_names = list(self.known_classes)
        self.confirmed_novel_families = []

    @classmethod
    def from_run_dir(cls, run_dir):
        art = load_frozen_detector_artifacts(run_dir)
        return cls(art['mean'], art['scale'], art['centers'], art['classes'],
                   art['threshold'], art['known_classes'], art['benign_id'])

    def copy(self):
        clone = AdaptivePrototypeDetector(self.old_mean, self.old_scale, self.old_centers,
                                          self.old_classes, self.threshold, self.known_classes, self.benign_id)
        clone.centers = self.centers.copy()
        clone.classes = self.classes.copy()
        clone.class_names = list(self.class_names)
        clone.confirmed_novel_families = list(self.confirmed_novel_families)
        return clone

    def adapt(self, z_queries, confirmed_labels, group_ids=None, prototype_mode='per_family'):
        """Append prototypes for confirmed unfamiliar families while keeping old state fixed."""
        if prototype_mode not in {'per_family', 'per_group'}:
            raise ValueError(f'Unknown prototype_mode: {prototype_mode}')
        z_queries = np.asarray(z_queries, dtype=np.float64)
        labels = [str(lbl) for lbl in confirmed_labels]
        if len(z_queries) != len(labels):
            raise ValueError('z_queries and confirmed_labels must have identical length')
        if group_ids is not None and len(group_ids) != len(labels):
            raise ValueError('group_ids and confirmed_labels must have identical length')

        known_set = set(self.known_classes)
        novel_by_family = {}
        for idx, fam in enumerate(labels):
            if fam not in known_set:
                novel_by_family.setdefault(fam, []).append(idx)

        for fam in sorted(novel_by_family):
            indices = novel_by_family[fam]
            if fam in self.class_names:
                class_id = self.class_names.index(fam)
                keep = self.classes != class_id
                self.centers, self.classes = self.centers[keep], self.classes[keep]
            else:
                class_id = len(self.class_names)
                self.class_names.append(fam)
                self.confirmed_novel_families.append(fam)

            if prototype_mode == 'per_family':
                buckets = [indices]
            else:
                by_group, ungrouped = {}, []
                for idx in indices:
                    gid = -1 if group_ids is None else int(group_ids[idx])
                    if gid < 0:
                        ungrouped.append([idx])
                    else:
                        by_group.setdefault(gid, []).append(idx)
                buckets = [by_group[g] for g in sorted(by_group)] + ungrouped

            added = np.asarray([((z_queries[b] - self.old_mean) / self.old_scale).mean(0) for b in buckets],
                               dtype=np.float64)
            self.centers = np.vstack([self.centers, added])
            self.classes = np.r_[self.classes, np.full(len(added), class_id, dtype=np.int64)]

        self.verify_old_prototypes_unchanged()
        return self

    def verify_old_prototypes_unchanged(self):
        n_old = len(self.old_centers)
        if not (np.array_equal(self.mean, self.old_mean) and np.array_equal(self.scale, self.old_scale)
                and np.array_equal(self.centers[:n_old], self.old_centers)
                and np.array_equal(self.classes[:n_old], self.old_classes)):
            raise AssertionError('Frozen normalization or old prototypes changed during adaptation')

    def score(self, z):
        z = np.asarray(z, dtype=np.float64)
        if not len(z):
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
        scores = np.empty(len(z), dtype=np.float32)
        nearest_classes = np.empty(len(z), dtype=np.int64)
        for start in range(0, len(z), 4096):
            zz = (z[start:start + 4096] - self.mean) / self.scale
            distances = np.mean((zz[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)
            nearest = distances.argmin(1)
            scores[start:start + len(zz)] = distances[np.arange(len(zz)), nearest]
            nearest_classes[start:start + len(zz)] = self.classes[nearest]
        return scores, nearest_classes

    def predict(self, z):
        scores, nearest = self.score(z)
        return np.where(scores > self.threshold, UNKNOWN, nearest), scores, nearest


def _macro_f1(truth_names, pred_names, label_names):
    if not len(truth_names):
        return 0.0
    to_id = {name: i for i, name in enumerate(label_names)}
    y_true = np.asarray([to_id.get(str(x), -1) for x in truth_names], dtype=np.int64)
    y_pred = np.asarray([to_id.get(str(x), -1) for x in pred_names], dtype=np.int64)
    f1s = []
    for c in range(len(label_names)):
        tc, pc = y_true == c, y_pred == c
        tp = int(np.sum(tc & pc))
        denom = 2 * tp + int(np.sum((~tc) & pc)) + int(np.sum(tc & (~pc)))
        f1s.append((2.0 * tp) / denom if denom > 0 else 0.0)
    return float(np.mean(f1s))


def _predict_names(detector, z):
    pred_ids, scores, _ = detector.predict(z)
    lookup = np.asarray(detector.class_names + ['__UNKNOWN__'], dtype=object)
    return lookup[np.where(pred_ids == UNKNOWN, len(detector.class_names), pred_ids)], scores


def _prepare_baseline(detector_before, z_future, future_true_families, future_record_ids,
                      discovery_record_ids, all_future_buffer_ids=None):
    fut_ids = np.asarray(future_record_ids, dtype=np.int64)
    disc_ids = np.asarray(discovery_record_ids, dtype=np.int64)
    if np.intersect1d(disc_ids, fut_ids).size:
        raise ValueError('Discovery and future-query record IDs must be strictly disjoint')
    if all_future_buffer_ids is not None and np.intersect1d(disc_ids, np.asarray(all_future_buffer_ids, dtype=np.int64)).size:
        raise ValueError('Discovery record IDs overlap full future-query buffer IDs')

    true_names = np.asarray([str(f) for f in future_true_families], dtype=object)
    if len(true_names) != len(z_future):
        raise ValueError('future_true_families length must match z_future')
    known_classes = list(detector_before.known_classes)
    known_set = set(known_classes)
    pred_before, scores_before = _predict_names(detector_before, z_future)
    known_mask = np.asarray([name in known_set for name in true_names], dtype=bool)
    benign_mask = true_names == 'Benign'
    unfamiliar_mask = ~known_mask
    all_eval_classes = sorted(set(known_classes) | set(true_names.tolist()))
    return {
        'fut_ids': fut_ids,
        'true_names': true_names,
        'known_classes': known_classes,
        'known_set': known_set,
        'known_mask': known_mask,
        'benign_mask': benign_mask,
        'unfamiliar_mask': unfamiliar_mask,
        'all_eval_classes': all_eval_classes,
        'pred_before': pred_before,
        'scores_before': scores_before,
        'old_known_f1_before': _macro_f1(true_names[known_mask], pred_before[known_mask], known_classes),
        'overall_f1_before': _macro_f1(true_names, pred_before, all_eval_classes),
        'benign_fpr_before': float(np.mean(pred_before[benign_mask] != 'Benign')) if benign_mask.any() else 0.0,
        'still_unknown_before': float(np.mean(pred_before[unfamiliar_mask] == '__UNKNOWN__')) if unfamiliar_mask.any() else 0.0,
        'called_known_before': float(np.mean(np.isin(pred_before[unfamiliar_mask], known_classes))) if unfamiliar_mask.any() else 0.0,
        'unknown_rate_before': float(np.mean(scores_before > detector_before.threshold)),
    }


def _score_adaptation(detector_before, detector_after, z_future, baseline, budget, queried_ids,
                      feedback_labels, future_subtypes=None, strategy_name='grouped', prototype_mode='per_family'):
    detector_after.verify_old_prototypes_unchanged()
    true_names = baseline['true_names']
    known_classes = baseline['known_classes']
    known_mask = baseline['known_mask']
    benign_mask = baseline['benign_mask']
    unfamiliar_mask = baseline['unfamiliar_mask']

    feedback = [str(lbl) for lbl in feedback_labels]
    reviewed_total = len(queried_ids)
    reviewed_unfamiliar = sum(1 for lbl in feedback if lbl not in baseline['known_set'])
    confirmed_novel = list(detector_after.confirmed_novel_families)
    added_prototypes = int(len(detector_after.centers) - len(detector_before.centers))

    if added_prototypes == 0:
        pred_after = baseline['pred_before']
        old_f1_after = baseline['old_known_f1_before']
        overall_f1_after = baseline['overall_f1_before']
        benign_fpr_after = baseline['benign_fpr_before']
        still_unk_after = baseline['still_unknown_before']
        called_known_after = baseline['called_known_before']
        unknown_rate_after = baseline['unknown_rate_before']
    else:
        pred_after, scores_after = _predict_names(detector_after, z_future)
        old_f1_after = _macro_f1(true_names[known_mask], pred_after[known_mask], known_classes)
        overall_f1_after = _macro_f1(true_names, pred_after, baseline['all_eval_classes'])
        benign_fpr_after = float(np.mean(pred_after[benign_mask] != 'Benign')) if benign_mask.any() else 0.0
        still_unk_after = float(np.mean(pred_after[unfamiliar_mask] == '__UNKNOWN__')) if unfamiliar_mask.any() else 0.0
        called_known_after = float(np.mean(np.isin(pred_after[unfamiliar_mask], known_classes))) if unfamiliar_mask.any() else 0.0
        unknown_rate_after = float(np.mean(scores_after > detector_after.threshold))

    known_taken = 0
    if confirmed_novel:
        confirmed_set = set(confirmed_novel)
        conf_mask = np.asarray([name in confirmed_set for name in true_names], dtype=bool)
        new_recall = float(np.mean(pred_after[conf_mask] == true_names[conf_mask])) if conf_mask.any() else 0.0
        recall_by_family = {
            fam: float(np.mean(pred_after[true_names == fam] == fam)) if np.any(true_names == fam) else 0.0
            for fam in confirmed_novel
        }
        known_taken = int(np.sum([p in confirmed_set for p in pred_after[known_mask]]))
        status = 'confirmed_novel_family'
    else:
        new_recall, recall_by_family, status = 0.0, {}, 'no_novel_family_confirmed'

    subtype_breakdown = {}
    if future_subtypes is not None and unfamiliar_mask.any():
        subtypes = np.asarray([str(s) for s in future_subtypes], dtype=object)
        for st in sorted(set(subtypes[unfamiliar_mask].tolist())):
            st_mask = unfamiliar_mask & (subtypes == st)
            st_preds = pred_after[st_mask]
            subtype_breakdown[st] = {
                'records': int(st_mask.sum()),
                'recognized': float(np.mean(st_preds == true_names[st_mask])) if confirmed_novel else 0.0,
                'still_unknown': float(np.mean(st_preds == '__UNKNOWN__')),
                'called_known': float(np.mean(np.isin(st_preds, known_classes))),
            }

    return {
        'strategy': strategy_name,
        'prototype_mode': prototype_mode,
        'budget': int(budget),
        'reviewed_records_total': int(reviewed_total),
        'reviewed_unfamiliar_records': int(reviewed_unfamiliar),
        'reviewed_false_alarms': int(reviewed_total - reviewed_unfamiliar),
        'confirmed_novel_families': confirmed_novel,
        'novel_family_confirmed': bool(confirmed_novel),
        'added_prototypes': added_prototypes,
        'status': status,
        'future_query_records': int(len(baseline['fut_ids'])),
        'future_query_known_records': int(known_mask.sum()),
        'future_query_unfamiliar_records': int(unfamiliar_mask.sum()),
        'new_family_recognition_recall': new_recall,
        'new_family_recognition_recall_by_family': recall_by_family,
        'heldout_still_unknown_before': baseline['still_unknown_before'],
        'heldout_called_known_before': baseline['called_known_before'],
        'heldout_still_unknown_after': still_unk_after,
        'heldout_called_known_after': called_known_after,
        'heldout_breakdown_by_subtype': subtype_breakdown,
        'overall_macro_f1_before': baseline['overall_f1_before'],
        'overall_macro_f1_after': overall_f1_after,
        'old_known_macro_f1_before': baseline['old_known_f1_before'],
        'old_known_macro_f1_after': old_f1_after,
        'old_known_macro_f1_change': float(old_f1_after - baseline['old_known_f1_before']),
        'known_records_taken_by_new_class': known_taken,
        'known_records_taken_by_new_class_rate': float(known_taken / max(1, int(known_mask.sum()))),
        'benign_fpr_before': baseline['benign_fpr_before'],
        'benign_fpr_after': benign_fpr_after,
        'unknown_rejection_rate_before': baseline['unknown_rate_before'],
        'unknown_rejection_rate_after': unknown_rate_after,
    }


def evaluate_adaptation(detector_before, detector_after, z_future, future_true_families, future_record_ids,
                        discovery_record_ids, budget, queried_record_ids, feedback_labels,
                        future_subtypes=None, all_future_buffer_ids=None,
                        strategy_name='grouped', prototype_mode='per_family'):
    """Evaluate zero-shot vs post-feedback detection on disjoint future-query records."""
    baseline = _prepare_baseline(detector_before, z_future, future_true_families, future_record_ids,
                                 discovery_record_ids, all_future_buffer_ids)
    return _score_adaptation(detector_before, detector_after, z_future, baseline, budget, queried_record_ids,
                             feedback_labels, future_subtypes, strategy_name, prototype_mode)


def _run_budgets_with_baseline(detector_before, disc_ids, discovery_z, future_z, oracle, ranked_query_ids,
                               budgets, baseline, manual_labels=None, discovery_group_ids=None,
                               future_subtypes=None, prototype_mode='per_family', strategy_name='grouped'):
    id_to_pos = {int(rid): i for i, rid in enumerate(disc_ids)}
    ranked = [int(rid) for rid in ranked_query_ids]
    rows = []
    for budget in budgets:
        taken = ranked[:max(0, int(budget))]
        detector_after = detector_before.copy()
        if taken:
            responses = oracle.query(taken, manual_labels=manual_labels)
            pos = [id_to_pos[rid] for rid, _ in responses]
            confirmed = [lbl for _, lbl in responses]
            q_groups = None if discovery_group_ids is None else [int(discovery_group_ids[p]) for p in pos]
            detector_after.adapt(discovery_z[pos], confirmed, group_ids=q_groups, prototype_mode=prototype_mode)
        else:
            confirmed = []
        rows.append(_score_adaptation(detector_before, detector_after, future_z, baseline, budget, taken,
                                      confirmed, future_subtypes, strategy_name, prototype_mode))
    return rows


def run_adaptation_budgets(detector_before, discovery_record_ids, discovery_z, future_record_ids,
                           future_z, future_true_families, oracle, ranked_query_ids, budgets=(0, 5, 20, 50),
                           manual_labels=None, discovery_group_ids=None, future_subtypes=None,
                           all_future_buffer_ids=None, prototype_mode='per_family', strategy_name='grouped'):
    """Run incremental analyst-feedback adaptation across review budgets."""
    disc_ids = np.asarray(discovery_record_ids, dtype=np.int64)
    baseline = _prepare_baseline(detector_before, future_z, future_true_families, future_record_ids,
                                 disc_ids, all_future_buffer_ids)
    return _run_budgets_with_baseline(detector_before, disc_ids, discovery_z, future_z, oracle,
                                      ranked_query_ids, budgets, baseline, manual_labels,
                                      discovery_group_ids, future_subtypes, prototype_mode, strategy_name)


def run_discovery_handoff_suite(discovery_dir, budgets=(0, 5, 20, 50), baseline_seed=2027):
    """Evaluate grouped review, per-family ablation and random/top-novelty baselines."""
    bundle = load_discovery_bundle(discovery_dir)
    disc_ids = bundle['discovery_record_id']
    oracle = AnalystFeedbackOracle(disc_ids, bundle['discovery_family'], allowed_discovery_ids=disc_ids)
    baseline = _prepare_baseline(bundle['detector'], bundle['future_z'], bundle['future_family'],
                                 bundle['future_record_id'], disc_ids, bundle['future_all_record_id'])

    max_b = max(budgets) if budgets else 0
    rng = np.random.default_rng(baseline_seed)
    random_ids = [int(disc_ids[i]) for i in rng.permutation(len(disc_ids))[:max_b]]
    top_novelty_ids = [int(disc_ids[i]) for i in np.argsort(-bundle['discovery_novelty_score'], kind='stable')[:max_b]]

    variants = [
        ('grouped', 'per_group', bundle['review_record_ids'], bundle['discovery_group']),
        ('grouped', 'per_family', bundle['review_record_ids'], None),
        ('random', 'per_group', random_ids, None),
        ('random', 'per_family', random_ids, None),
        ('top_novelty', 'per_group', top_novelty_ids, None),
        ('top_novelty', 'per_family', top_novelty_ids, None),
    ]
    runs = {
        f'{strategy}__{mode}': _run_budgets_with_baseline(
            bundle['detector'], disc_ids, bundle['discovery_z'], bundle['future_z'], oracle,
            ranked_ids, budgets, baseline, discovery_group_ids=group_ids,
            future_subtypes=bundle['future_subtype'], prototype_mode=mode, strategy_name=strategy)
        for strategy, mode, ranked_ids, group_ids in variants
    }
    return {
        'note': 'Few-shot post-feedback adaptation on disjoint future_query records; not a zero-shot metric.',
        'holdout': bundle['manifest']['holdout'],
        'run_root': bundle['run_root'],
        'threshold': bundle['detector'].threshold,
        'max_score_reproduction_diff': bundle['max_score_reproduction_diff'],
        'discovery_alerts': int(len(disc_ids)),
        'future_query_sample': int(len(bundle['future_record_id'])),
        'future_query_buffer_total': int(len(bundle['future_all_record_id'])),
        'variants': runs,
    }
