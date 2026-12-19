"""Export label-free discovery alerts from one frozen core checkpoint.

Optional discovery component; it does not retrain or alter the core detector.
Loads the fitted model, its one-prototype detector and the frozen benign
threshold, recomputes embeddings/scores for every cached test row, checks them
against the saved core predictions, and splits test records by record-ID hash
into a discovery buffer and a disjoint future-query buffer.

Outputs (in --output):
  discovery_alerts.npz   label-free: record_id, z, novelty_score, nearest_known, raw features
  reference.npz          known-training embedding/raw-feature sample, detector normalization
  evaluation_truth.npz   true family/subtype for the exported alerts (evaluation only)
  future_query_ids.npy   record IDs reserved for the separate feedback component
  future_query.npz       label-free embeddings of a uniform future-query sample
  future_truth.npz       true family/subtype of that sample (evaluation only)
  manifest.json          identities, threshold, counts and verification
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from iotids.data import read_cache, read_json
from iotids.detection import PrototypeDetector, calibrate
from iotids.discovery import DEFAULT_SALT, discovery_mask, uniform_cap

PRIMARY = 'prototype_1'


def check_cache_lineage(meta, state, expected_fingerprint, reference_cache=None):
    """Accept the cache if its fingerprint is the checkpoint's.

    A cache rebuilt in another session can differ only by floating-point
    roundoff in its normalization statistics, which changes the exact
    fingerprint. In that case the original cache metadata/transform saved with
    the core run must be given; it must carry the checkpoint's fingerprint, and
    the project's lineage audit must accept the rebuilt cache (identical
    populations and fields, <=1e-14 normalization drift). Returns the audit, or
    None when the fingerprints already match.
    """
    if meta['cache_fingerprint'] == expected_fingerprint:
        return None
    if reference_cache is None:
        raise ValueError('Checkpoint and cache fingerprints differ; pass the original cache '
                         'metadata.json/transform.json with --reference-cache to audit roundoff')
    sys.path.insert(0, str(ROOT/'scripts'))
    from cache_compatibility import compare_lineage
    reference_cache = Path(reference_cache)
    ref_meta = read_json(reference_cache/'metadata.json')
    ref_state = read_json(reference_cache/'transform.json')
    if ref_meta['cache_fingerprint'] != expected_fingerprint:
        raise ValueError('Reference cache is not the one used by the checkpoint')
    return compare_lineage(ref_meta, ref_state, meta, state)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_detector(path):
    saved = np.load(path)
    detector = PrototypeDetector()
    detector.mean, detector.scale = saved['mean'], saved['scale']
    detector.centers, detector.classes = saved['centers'], saved['classes']
    return detector


def load_model(run, cache, device):
    from iotids.model import TrafficModel
    config = read_json(run/'identity.json')['config']
    meta, state = read_json(cache/'metadata.json'), read_json(cache/'transform.json')
    model = TrafficModel(state, len(meta['known_classes']), hidden=tuple(config['hidden']),
                         embedding=config['embedding']).to(device)
    payload = torch.load(run/'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(payload['state_dict'])
    model.eval()
    return model, config, meta


@torch.no_grad()
def embed(model, x, missing, positions, device, batch):
    z = np.empty((len(positions), model.classifier.in_features), dtype=np.float32)
    for start in range(0, len(positions), batch):
        take = positions[start:start+batch]
        xx = torch.as_tensor(np.array(x[take], copy=True), device=device)
        mm = torch.as_tensor(np.array(missing[take], copy=True), device=device)
        z[start:start+len(take)] = model.classify(xx, mm)[0].cpu().numpy()
    return z


def truth_arrays(record_id, family_all, attack_all, pmeta, holdout):
    fam = np.asarray(family_all[record_id]).astype(np.int64)
    att = np.asarray(attack_all[record_id]).astype(np.int64)
    return dict(record_id=record_id,
                family=np.asarray([pmeta['families'][f] for f in fam], dtype=str),
                subtype=np.asarray([pmeta['attack_folders'][a] if a >= 0 else '__ambiguous_type__' for a in att], dtype=str),
                heldout=fam == pmeta['families'].index(holdout))


def export(run, cache, prepared, output, device='cpu', batch=4096, max_alerts=20000,
           sample_seed=2027, salt=DEFAULT_SALT, reference_records=100000, tolerance=1e-3,
           max_future=300000, reference_cache=None):
    run, cache, prepared, output = map(Path, (run, cache, prepared, output))
    for required in [run/'_SUCCESS', run/'best.pt', run/f'prototypes_1.npz', cache/'_SUCCESS']:
        if not required.exists():
            raise ValueError(f'Missing required artifact: {required}')
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Output directory must be empty; use a new namespace')
    device = torch.device(device)
    model, config, meta = load_model(run, cache, device)
    detector = load_detector(run/'prototypes_1.npz')
    calibration = np.load(run/'calibration_scores.npz')
    threshold = calibrate(calibration[PRIMARY], .01)
    metrics = read_json(run/'metrics.json')
    saved_threshold = metrics['detectors'][PRIMARY]['threshold']
    if not np.isclose(threshold, saved_threshold, rtol=1e-6, atol=1e-9):
        raise ValueError('Recomputed threshold differs from the saved core threshold')
    lineage_audit = check_cache_lineage(meta, read_json(cache/'transform.json'),
                                        metrics['cache_fingerprint'], reference_cache)
    known_names = list(meta['known_classes'])
    pmeta = read_json(prepared/'metadata.json')
    raw_features = np.load(prepared/'features.npy', mmap_mode='r')
    family_all = np.load(prepared/'family.npy', mmap_mode='r')
    attack_all = np.load(prepared/'attack.npy', mmap_mode='r')

    pieces, counts, max_diff = [], {}, 0.
    future_ids, future_z = [], []
    part_ids_all = {part: np.load(cache/f'{part}.indices.npy') for part in ['test_known', 'test_unknown']}
    future_all = np.sort(np.concatenate([ids[~discovery_mask(ids, salt)] for ids in part_ids_all.values()]))
    # Uniform future-query evaluation sample, fixed before any score or label is computed.
    future_selected = future_all[uniform_cap(len(future_all), max_future, sample_seed + 2)]
    for part in ['test_known', 'test_unknown']:
        x, missing, _ = read_cache(cache, part)
        ids = part_ids_all[part]
        saved = np.load(run/f'{part}.predictions.npz')
        in_discovery = discovery_mask(ids, salt)
        alert_ids, alert_z, alert_score, alert_near = [], [], [], []
        for start in range(0, len(ids), 200000):
            positions = np.arange(start, min(start+200000, len(ids)))
            z = embed(model, x, missing, positions, device, batch)
            score, nearest = detector.score(z)
            max_diff = max(max_diff, float(np.max(np.abs(score - saved[PRIMARY][positions]))))
            keep = in_discovery[positions] & (score > threshold)
            alert_ids.append(ids[positions][keep]); alert_z.append(z[keep])
            alert_score.append(score[keep]); alert_near.append(nearest[keep])
            fkeep = np.isin(ids[positions], future_selected, assume_unique=True)
            future_ids.append(ids[positions][fkeep]); future_z.append(z[fkeep])
        part_ids = np.concatenate(alert_ids)
        counts[part] = dict(records=int(len(ids)), discovery_records=int(in_discovery.sum()),
                            discovery_alerts=int(len(part_ids)))
        pieces.append((part_ids, np.concatenate(alert_z), np.concatenate(alert_score),
                       np.concatenate(alert_near)))
    if max_diff > tolerance:
        raise ValueError(f'Recomputed novelty scores differ from saved core predictions (max {max_diff:.3g})')
    # Merge both test files; the file of origin is deliberately not kept.
    record_id = np.concatenate([p[0] for p in pieces])
    order = np.argsort(record_id, kind='stable')
    record_id = record_id[order]
    z = np.concatenate([p[1] for p in pieces])[order]
    score = np.concatenate([p[2] for p in pieces])[order]
    nearest = np.concatenate([p[3] for p in pieces])[order]
    total_alerts = len(record_id)
    chosen = uniform_cap(total_alerts, max_alerts, sample_seed)
    record_id, z, score, nearest = record_id[chosen], z[chosen], score[chosen], nearest[chosen]
    raw = np.asarray(raw_features[record_id], dtype=np.float32) if len(record_id) else \
        np.zeros((0, raw_features.shape[1]), dtype=np.float32)
    np.savez_compressed(output/'discovery_alerts.npz', record_id=record_id, z=z, novelty_score=score,
                        nearest_known=nearest, raw_features=raw)

    # Known-training reference: uniform positions, no labels used.
    xt, mt, _ = read_cache(cache, 'train')
    train_ids = np.load(cache/'train.indices.npy')
    ref = uniform_cap(len(train_ids), reference_records, sample_seed + 1)
    np.savez_compressed(output/'reference.npz', train_z=embed(model, xt, mt, ref, device, batch),
                        train_raw_features=np.asarray(raw_features[train_ids[ref]], dtype=np.float32),
                        detector_mean=detector.mean, detector_scale=detector.scale,
                        prototype_centers=detector.centers, prototype_classes=detector.classes)

    np.savez_compressed(output/'evaluation_truth.npz',
                        **truth_arrays(record_id, family_all, attack_all, pmeta, meta['holdout']))
    np.save(output/'future_query_ids.npy', future_all)
    fid = np.concatenate(future_ids)
    forder = np.argsort(fid, kind='stable')
    fid, fz = fid[forder], np.concatenate(future_z)[forder]
    np.savez_compressed(output/'future_query.npz', record_id=fid, z=fz)
    np.savez_compressed(output/'future_truth.npz',
                        **truth_arrays(fid, family_all, attack_all, pmeta, meta['holdout']))
    if np.intersect1d(future_all, record_id).size:
        raise AssertionError('Discovery and future-query buffers overlap')

    manifest = dict(
        component='optional alert discovery; not part of the core zero-shot benchmark',
        run=str(run), holdout=meta['holdout'], known_classes=known_names,
        feature_names=list(pmeta['features']),
        detector=PRIMARY, threshold=threshold, cache_fingerprint=meta['cache_fingerprint'],
        checkpoint_cache_fingerprint=metrics['cache_fingerprint'], cache_lineage_audit=lineage_audit,
        checkpoint_sha256=sha256(run/'best.pt'), prototypes_sha256=sha256(run/'prototypes_1.npz'),
        model_config={k: config[k] for k in ['hidden', 'embedding']},
        split_rule=f'splitmix64(record_id XOR {salt}) even -> discovery; odd -> future query',
        split_salt=salt, counts=counts, discovery_alerts_total=int(total_alerts),
        exported_alerts=int(len(record_id)), alert_cap=max_alerts, alert_sample_seed=sample_seed,
        alert_sampling='uniform over all discovery alerts, independent of labels and source file',
        future_query_records=int(len(future_all)), future_query_sample=int(len(fid)),
        future_sampling='uniform over the future-query buffer, fixed before scoring',
        reference_records=int(len(ref)),
        max_abs_score_difference_vs_saved=max_diff, torch=torch.__version__, device=str(device))
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True, help='fit directory, e.g. .../Recon_grouped_mask_s17_m30/b010')
    parser.add_argument('--cache', type=Path, required=True, help='holdout cache used by that run')
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--max-alerts', type=int, default=20000)
    parser.add_argument('--reference-cache', type=Path, default=None,
                        help='directory with the original metadata.json/transform.json of the core run; '
                             'needed only if the rebuilt cache fingerprint differs by roundoff')
    args = parser.parse_args()
    print(json.dumps(export(args.run, args.cache, args.prepared, args.output, args.device,
                            max_alerts=args.max_alerts, reference_cache=args.reference_cache), indent=2))
