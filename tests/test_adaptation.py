"""Synthetic checks for analyst-feedback adaptation; not real corpus results."""
from __future__ import annotations

import contextlib
import io
import json
import unittest

import numpy as np
import torch

import test_data_integrity as fixtures
from test_data_integrity import ROOT, module_from_file
from iotids.adaptation import (
    AdaptivePrototypeDetector,
    AnalystFeedbackOracle,
    export_discovery_and_future_buffers,
    reproduce_embeddings_and_scores,
    run_adaptation_budgets,
    run_discovery_handoff_suite,
    split_discovery_future_query,
)

runner = module_from_file('training_runner_adapt', ROOT / 'scripts/train.py')


class AdaptationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        fixtures.DataIntegrityTests.setUpClass()
        cls.cache = fixtures.DataIntegrityTests.cache
        cls.output = fixtures.DataIntegrityTests.root / 'adapt_runs'
        cls.config = runner.defaults()
        cls.config.update(hidden=[24, 16], embedding=8, batch_size=128,
                          pretrain_epochs=2, finetune_epochs=3, patience=3, selection_cap=300)
        cls.pipeline = dict(id='synthetic_grouped_mask_adapt', holdout='Recon', method='grouped_mask',
                            seed=17, mask_fraction=.3, label_fractions=[.1], study='test_only')
        with contextlib.redirect_stdout(io.StringIO()):
            runner.run_pipeline(cls.cache, cls.output, cls.pipeline, cls.config, torch.device('cpu'))
        cls.run_dir = cls.output / cls.pipeline['id'] / 'b010'

    @classmethod
    def tearDownClass(cls):
        fixtures.DataIntegrityTests.tearDownClass()

    def test_reproduce_frozen_embeddings_and_disjoint_split(self):
        reproduced = reproduce_embeddings_and_scores(self.run_dir, self.cache, 'test_unknown', device='cpu')
        saved = np.load(self.run_dir / 'test_unknown.predictions.npz')
        self.assertTrue(np.allclose(reproduced['novelty_score'], saved['prototype_1'], atol=1e-5))
        self.assertTrue(np.array_equal(reproduced['nearest_known'], saved['nearest_known_context']))

        buf_dir = self.output / 'buffers'
        summary = export_discovery_and_future_buffers(self.run_dir, self.cache, buf_dir, device='cpu')
        split_ids = np.load(buf_dir / 'split_ids.npz')
        self.assertEqual(np.intersect1d(split_ids['discovery_id'], split_ids['future_query_id']).size, 0)
        self.assertGreater(summary['future_query_count'], 0)

        ids = np.arange(100, 200, dtype=np.int64)
        d1, f1, _ = split_discovery_future_query(ids)
        d2, f2, _ = split_discovery_future_query(ids[::-1])
        self.assertEqual(set(d1.tolist()), set(d2.tolist()))
        self.assertEqual(set(f1.tolist()), set(f2.tolist()))

    def test_feedback_adaptation_edge_cases_and_budgets(self):
        known = ['Benign', 'DDoS', 'DoS']
        centers = np.array([[0., 0., 0., 0.], [10., 0., 0., 0.], [0., 10., 0., 0.]])
        detector = AdaptivePrototypeDetector(np.zeros(4), np.ones(4), centers, np.array([0, 1, 2]), 1.5, known)

        rng = np.random.default_rng(42)
        disc_ids = np.arange(1000, 1060, dtype=np.int64)
        fut_ids = np.arange(2000, 2080, dtype=np.int64)
        disc_z = np.vstack([
            np.array([2., 2., 0., 0.]) + 0.05 * rng.normal(size=(10, 4)),
            np.array([12., 0., 0., 0.]) + 0.05 * rng.normal(size=(10, 4)),
            np.array([0., 0., 10., 0.]) + 0.05 * rng.normal(size=(20, 4)),
            np.array([0., 0., 10.2, 0.1]) + 0.05 * rng.normal(size=(20, 4)),
        ])
        fut_z = np.vstack([
            np.array([0., 0., 0., 0.]) + 0.05 * rng.normal(size=(20, 4)),
            np.array([10., 0., 0., 0.]) + 0.05 * rng.normal(size=(20, 4)),
            np.array([0., 10., 0., 0.]) + 0.05 * rng.normal(size=(20, 4)),
            np.array([0., 0., 10.1, 0.05]) + 0.05 * rng.normal(size=(20, 4)),
        ])
        oracle = AnalystFeedbackOracle(disc_ids, ['Benign'] * 10 + ['DDoS'] * 10 + ['Recon'] * 40, disc_ids)
        ranked = np.r_[disc_ids[:5], disc_ids[10:15], disc_ids[20:30], disc_ids[5:10], disc_ids[15:20], disc_ids[30:60]]
        results = run_adaptation_budgets(
            detector, disc_ids, disc_z, fut_ids, fut_z,
            ['Benign'] * 20 + ['DDoS'] * 20 + ['DoS'] * 20 + ['Recon'] * 20,
            oracle, ranked, budgets=(0, 5, 20, 50),
        )
        self.assertFalse(results[0]['novel_family_confirmed'])
        self.assertFalse(results[1]['novel_family_confirmed'])
        self.assertEqual(results[1]['reviewed_unfamiliar_records'], 0)
        self.assertEqual(results[1]['old_known_macro_f1_change'], 0.0)
        self.assertEqual(results[2]['confirmed_novel_families'], ['Recon'])
        self.assertGreater(results[2]['new_family_recognition_recall'], 0.9)
        self.assertEqual(results[3]['reviewed_unfamiliar_records'], 30)

        self.assertEqual(detector.copy().adapt(np.empty((0, 4)), []).confirmed_novel_families, [])
        with self.assertRaises(ValueError):
            oracle.query([int(fut_ids[0])])
        with self.assertRaises(ValueError):
            AnalystFeedbackOracle([1, 1], ['Recon', 'Mirai'])

    def test_discovery_bundle_contract_joins_by_record_id_and_per_group_prototypes(self):
        bundle_root = self.output / 'discovery_bundle'
        export_dir, groups_dir = bundle_root / 'nested/export', bundle_root / 'nested/groups'
        export_dir.mkdir(parents=True)
        groups_dir.mkdir(parents=True)

        mean, scale = np.zeros(4), np.ones(4)
        centers, classes = np.array([[0., 0., 0., 0.], [10., 0., 0., 0.]]), np.array([0, 1])
        known = ['Benign', 'DDoS']
        det = AdaptivePrototypeDetector(mean, scale, centers, classes, 1.0, known)

        rng = np.random.default_rng(123)
        disc_ids = np.array([10, 11, 12, 13, 14, 15], dtype=np.int64)
        disc_z = np.array([
            [2.5, 0., 0., 0.], [0., 10., 0., 0.], [0., -10., 0., 0.],
            [0., 10.1, 0., 0.], [0., -10.1, 0., 0.], [12.5, 0., 0., 0.],
        ], dtype=np.float32)
        scores, nearest = det.score(disc_z)

        np.savez(export_dir / 'reference.npz', detector_mean=mean, detector_scale=scale,
                 prototype_centers=centers, prototype_classes=classes)
        (export_dir / 'manifest.json').write_text(json.dumps({'known_classes': known, 'threshold': 1.0, 'holdout': 'Recon'}))
        np.savez(export_dir / 'discovery_alerts.npz', record_id=disc_ids, z=disc_z,
                 novelty_score=scores, nearest_known=nearest.astype(np.int16))

        perm = np.array([3, 0, 5, 2, 4, 1])
        np.savez(export_dir / 'evaluation_truth.npz', record_id=disc_ids[perm],
                 family=np.array(['Benign', 'Recon', 'Recon', 'Recon', 'Recon', 'DDoS'])[perm],
                 subtype=np.array(['Benign', 'PortScan', 'HostDiscovery', 'PortScan', 'HostDiscovery', 'DDoS'])[perm],
                 heldout=np.array([False, True, True, True, True, False])[perm])
        np.savez(groups_dir / 'assignments.npz', record_id=disc_ids[perm],
                 group=np.array([-1, 7, 8, 7, 8, 3], dtype=np.int64)[perm])
        (groups_dir / 'review_list.json').write_text(json.dumps({
            'record_ids': [10, 11, 12, 13, 14, 15], 'groups': [-1, 7, 8, 7, 8, 3],
        }))

        fut_ids = np.arange(100, 160, dtype=np.int64)
        fut_z = np.vstack([
            np.array([0., 0., 0., 0.]) + 0.05 * rng.normal(size=(20, 4)),
            np.array([10., 0., 0., 0.]) + 0.05 * rng.normal(size=(20, 4)),
            np.array([0., 10., 0., 0.]) + 0.05 * rng.normal(size=(10, 4)),
            np.array([0., -10., 0., 0.]) + 0.05 * rng.normal(size=(10, 4)),
        ]).astype(np.float32)
        fperm = rng.permutation(len(fut_ids))
        np.savez(export_dir / 'future_query.npz', record_id=fut_ids, z=fut_z)
        np.savez(export_dir / 'future_truth.npz', record_id=fut_ids[fperm],
                 family=np.array(['Benign'] * 20 + ['DDoS'] * 20 + ['Recon'] * 20)[fperm],
                 subtype=np.array(['Benign'] * 20 + ['DDoS'] * 20 + ['PortScan'] * 10 + ['HostDiscovery'] * 10)[fperm],
                 heldout=np.array([False] * 40 + [True] * 20)[fperm])
        np.save(export_dir / 'future_query_ids.npy', fut_ids)

        suite = run_discovery_handoff_suite(bundle_root, budgets=(0, 5))
        g_group, g_family = suite['variants']['grouped__per_group'][1], suite['variants']['grouped__per_family'][1]
        self.assertEqual(g_group['added_prototypes'], 2)
        self.assertGreater(g_group['new_family_recognition_recall'], 0.95)
        self.assertEqual(g_family['added_prototypes'], 1)
        self.assertEqual(g_family['new_family_recognition_recall'], 0.0)


if __name__ == '__main__':
    unittest.main()
