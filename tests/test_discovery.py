"""Synthetic checks for the optional alert-discovery component; not research results."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iotids.discovery import (NOISE, cluster_alerts, discovery_mask, evaluate_grouping,
                              fit_projection, review_order, simulate_review, uniform_cap)

HAS_TORCH = importlib.util.find_spec('torch') is not None


def module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_alerts(seed=3, dim=8):
    """Two held-out subtypes, one benign false-alarm mode and scattered noise."""
    rng = np.random.default_rng(seed)
    centers = {'Recon-HostDiscovery': 6., 'Recon-PortScan': -6., 'Benign': 0.}
    z, family, subtype = [], [], []
    for k, (name, c) in enumerate(centers.items()):
        center = np.zeros(dim); center[k] = c if c else 6.; center[(k+1) % dim] = c
        z.append(center + rng.normal(scale=.4, size=(300, dim)))
        family += ['Benign' if name == 'Benign' else 'Recon'] * 300
        subtype += [name] * 300
    z.append(rng.uniform(-12, 12, size=(30, dim)))
    family += ['DDoS'] * 30
    subtype += ['DDoS-SYN_Flood'] * 30
    return np.vstack(z), np.asarray(family), np.asarray(subtype)


class DiscoveryUnitTests(unittest.TestCase):
    def test_split_is_deterministic_disjoint_and_balanced(self):
        ids = np.arange(200000)
        mask = discovery_mask(ids)
        self.assertTrue(np.array_equal(mask, discovery_mask(ids)))
        self.assertAlmostEqual(mask.mean(), .5, delta=.01)
        self.assertEqual(np.intersect1d(ids[mask], ids[~mask]).size, 0)
        shuffled = np.random.default_rng(1).permutation(ids)
        self.assertTrue(np.array_equal(discovery_mask(shuffled), mask[shuffled]))
        with self.assertRaises(ValueError):
            discovery_mask([-1])

    def test_uniform_cap(self):
        self.assertTrue(np.array_equal(uniform_cap(10, 20, 0), np.arange(10)))
        picked = uniform_cap(1000, 100, 0)
        self.assertEqual(len(np.unique(picked)), 100)
        self.assertTrue(np.array_equal(picked, uniform_cap(1000, 100, 0)))

    def test_groups_recover_separated_patterns(self):
        z, family, subtype = synthetic_alerts()
        labels = cluster_alerts(z, min_cluster_size=50, min_samples=10)
        heldout = family == 'Recon'
        result = evaluate_grouping(labels, family, subtype, heldout)
        self.assertEqual(result['groups'], 3)
        # Recon is split into two subtype groups, so family ARI < 1 by design; purity is the check.
        self.assertGreater(result['weighted_family_purity'], .95)
        self.assertGreater(result['subtype_ari'], .95)
        self.assertEqual(result['heldout_majority_groups'], 2)
        self.assertGreater(result['heldout_capture'], .95)

    def test_empty_and_tiny_streams_are_all_noise(self):
        self.assertEqual(len(cluster_alerts(np.zeros((0, 4)))), 0)
        self.assertTrue(np.all(cluster_alerts(np.ones((10, 4))) == NOISE))
        result = evaluate_grouping(np.zeros(0, int), np.zeros(0, str), np.zeros(0, str), np.zeros(0, bool))
        self.assertEqual(result['groups'], 0)
        self.assertEqual(len(review_order(np.zeros(0, int), np.zeros((0, 2)), np.zeros(0), 5)), 0)

    def test_review_covers_groups_first_and_budgets_are_prefixes(self):
        z, family, subtype = synthetic_alerts()
        labels = cluster_alerts(z)
        scores = np.linalg.norm(z, axis=1)
        order = review_order(labels, z, scores, 50)
        self.assertEqual(len(set(order.tolist())), len(order))
        self.assertEqual(len(set(labels[order[:3]].tolist())), 3)  # one per group first
        heldout = family == 'Recon'
        review = simulate_review(order, labels, family, subtype, heldout, [5, 20, 50])
        self.assertEqual(review['5']['groups_confirmed_new'], 2)
        self.assertEqual(review['5']['false_alarms_wrongly_confirmed'], 0)
        self.assertLessEqual(review['5']['heldout_reviewed'], review['50']['heldout_reviewed'])
        self.assertEqual(review['5']['reviews_to_first_heldout'], 1 + int(not heldout[order[0]]))
        # All-noise labels: only individually reviewed alerts can be explained.
        baseline = simulate_review(order, np.full(len(labels), NOISE), family, subtype, heldout, [5])
        self.assertEqual(baseline['5']['groups_confirmed_new'], 0)
        self.assertLessEqual(baseline['5']['heldout_alerts_explained'], 5 / heldout.sum())

    def test_projection_uses_supplied_training_embeddings_only(self):
        train = np.random.default_rng(0).normal(size=(500, 16))
        projection = fit_projection(train, .9)
        self.assertGreaterEqual(projection.n_components_, 2)
        self.assertTrue(np.allclose(projection.mean_, train.mean(0)))


def write_fake_export(directory, seed=3):
    z, family, subtype = synthetic_alerts(seed)
    rng = np.random.default_rng(seed)
    n = len(z)
    ids = np.sort(rng.choice(10**6, n, replace=False))
    order = rng.permutation(n)
    z, family, subtype = z[order], family[order], subtype[order]
    names = [f'f{j}' for j in range(5)]
    raw = rng.lognormal(size=(n, 5)).astype(np.float32)
    raw[subtype == 'Recon-PortScan', 2] *= 50
    np.savez_compressed(directory/'discovery_alerts.npz', record_id=ids, z=z.astype(np.float32),
                        novelty_score=np.linalg.norm(z, axis=1), nearest_known=rng.integers(0, 3, n),
                        raw_features=raw)
    np.savez_compressed(directory/'reference.npz', train_z=rng.normal(size=(2000, z.shape[1])) * 4,
                        train_raw_features=rng.lognormal(size=(2000, 5)).astype(np.float32),
                        detector_mean=np.zeros(z.shape[1]), detector_scale=np.ones(z.shape[1]))
    np.savez_compressed(directory/'evaluation_truth.npz', record_id=ids, family=family, subtype=subtype,
                        heldout=family == 'Recon')
    (directory/'manifest.json').write_text(json.dumps(dict(
        run='synthetic', holdout='Recon', known_classes=['Benign', 'DDoS', 'DoS'], feature_names=names,
        discovery_alerts_total=n)))


class ClusterScriptTests(unittest.TestCase):
    def test_end_to_end_on_fake_export(self):
        script = module_from_file('cluster_alerts', ROOT/'scripts/cluster_alerts.py')
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            (temp/'export').mkdir()
            write_fake_export(temp/'export')
            with contextlib.redirect_stdout(io.StringIO()):
                result = script.run(temp/'export', temp/'out', plot=False)
            groups = json.loads((temp/'out/groups.json').read_text())
            self.assertEqual(groups['groups'], 3)
            self.assertTrue(all('distinctive_features' in card for card in groups['cards']))
            portscan = [c for c in groups['cards'] if c['group'] != NOISE and
                        c['distinctive_features'][0]['feature'] == 'f2']
            self.assertTrue(portscan)  # the planted feature shift is surfaced
            self.assertTrue((temp/'out/review_list.json').exists())
            self.assertGreater(result['grouping']['subtype_ari'], .9)
            grouped, rand = result['review']['grouped']['5'], result['review']['random']['5']
            self.assertGreaterEqual(grouped['heldout_alerts_explained'], rand['heldout_alerts_explained'])


@unittest.skipUnless(HAS_TORCH, 'PyTorch is required for checkpoint export')
class ExportTests(unittest.TestCase):
    """Export from a real (synthetic-data) core checkpoint, reproducing saved scores."""
    def test_export_reproduces_core_scores_and_buffers_are_disjoint(self):
        import torch
        sys.path.insert(0, str(ROOT/'tests'))
        import test_data_integrity as fixtures
        runner = module_from_file('training_runner_export', ROOT/'scripts/train.py')
        exporter = module_from_file('export_discovery', ROOT/'scripts/export_discovery.py')
        fixtures.DataIntegrityTests.setUpClass()
        try:
            root = fixtures.DataIntegrityTests.root
            config = runner.defaults()
            config.update(hidden=[24, 16], embedding=8, batch_size=128, pretrain_epochs=2,
                          finetune_epochs=3, patience=3, selection_cap=300)
            pipeline = dict(id='synthetic_grouped_mask', holdout='Recon', method='grouped_mask', seed=17,
                            mask_fraction=.3, label_fractions=[.1], study='test_only')
            torch.set_num_threads(1)
            with contextlib.redirect_stdout(io.StringIO()):
                runner.run_pipeline(fixtures.DataIntegrityTests.cache, root/'runs', pipeline, config,
                                    torch.device('cpu'))
            run = root/'runs/synthetic_grouped_mask/b010'
            manifest = exporter.export(run, fixtures.DataIntegrityTests.cache, fixtures.DataIntegrityTests.prepared,
                                       root/'export', 'cpu', batch=128, max_alerts=100, reference_records=200)
            self.assertLess(manifest['max_abs_score_difference_vs_saved'], 1e-4)
            future = np.load(root/'export/future_query_ids.npy')
            with np.load(root/'export/discovery_alerts.npz') as alerts:
                self.assertEqual(np.intersect1d(alerts['record_id'], future).size, 0)
                self.assertTrue(np.all(alerts['novelty_score'] > manifest['threshold']))
                self.assertLessEqual(len(alerts['record_id']), 100)
                self.assertNotIn('family', alerts.files)
            with np.load(root/'export/future_query.npz') as sample, \
                    np.load(root/'export/future_truth.npz') as truth:
                self.assertNotIn('family', sample.files)
                self.assertTrue(np.all(np.isin(sample['record_id'], future)))
                self.assertEqual(len(sample['record_id']), len(sample['z']))
                self.assertTrue(np.array_equal(truth['record_id'], sample['record_id']))
            with np.load(root/'export/reference.npz') as reference:
                self.assertIn('prototype_centers', reference.files)
            with self.assertRaises(ValueError):  # refuses to overwrite a namespace
                exporter.export(run, fixtures.DataIntegrityTests.cache, fixtures.DataIntegrityTests.prepared,
                                root/'export', 'cpu')
        finally:
            fixtures.DataIntegrityTests.tearDownClass()

    def test_rebuilt_cache_roundoff_needs_audited_reference(self):
        import copy
        exporter = module_from_file('export_discovery_lineage', ROOT/'scripts/export_discovery.py')
        compat = module_from_file('compat_lineage', ROOT/'scripts/cache_compatibility.py')
        parts = compat.PARTS
        meta = dict(holdout='Recon', counts={p: 10 for p in parts},
                    selected_index_sha256={p: 'a'*64 for p in parts})
        state = dict(mean=[.28419842020570873], median=[3.9], scale=[1.1], features=['size'])
        meta['cache_fingerprint'] = compat.fingerprint(meta, state)
        self.assertIsNone(exporter.check_cache_lineage(meta, state, meta['cache_fingerprint']))
        rebuilt_meta, rebuilt_state = copy.deepcopy(meta), copy.deepcopy(state)
        rebuilt_state['mean'][0] = .2841984202057086   # last-bit roundoff
        rebuilt_meta['cache_fingerprint'] = compat.fingerprint(rebuilt_meta, rebuilt_state)
        with self.assertRaises(ValueError):  # no reference given
            exporter.check_cache_lineage(rebuilt_meta, rebuilt_state, meta['cache_fingerprint'])
        with tempfile.TemporaryDirectory() as temp:
            reference = Path(temp)
            (reference/'metadata.json').write_text(json.dumps(meta))
            (reference/'transform.json').write_text(json.dumps(state))
            audit = exporter.check_cache_lineage(rebuilt_meta, rebuilt_state, meta['cache_fingerprint'], reference)
            self.assertLess(audit['max_absolute_difference_by_field']['mean'], 1e-14)
            changed_meta, changed_state = copy.deepcopy(meta), copy.deepcopy(state)
            changed_state['mean'][0] += 1e-6     # a real change is still refused
            changed_meta['cache_fingerprint'] = compat.fingerprint(changed_meta, changed_state)
            with self.assertRaises(ValueError):
                exporter.check_cache_lineage(changed_meta, changed_state, meta['cache_fingerprint'], reference)
            with self.assertRaises(ValueError):  # reference must be the checkpoint's own cache
                exporter.check_cache_lineage(rebuilt_meta, rebuilt_state, 'f'*64, reference)


if __name__ == '__main__':
    unittest.main()
