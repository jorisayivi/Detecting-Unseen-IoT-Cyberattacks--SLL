"""Synthetic checks for the clustering-method comparison; not research results."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tests'))
from iotids.clustering_compare import agreement, hdbscan_noise_destination, run_methods
from iotids.discovery import NOISE, cluster_alerts
from test_discovery import module_from_file, synthetic_alerts, write_fake_export


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z, cls.family, cls.subtype = synthetic_alerts()
        cls.hdb = cluster_alerts(cls.z)
        cls.methods, cls.info = run_methods(cls.z, cls.hdb, seed=1, k_range=range(2, 8))

    def test_all_protocols_present_and_k_is_reused(self):
        expected = {'hdbscan', 'kmeans_khdb_same_points', 'kmeans_khdb_full', 'kmeans_khdb_matched_noise',
                    'ward_khdb_full', 'ward_khdb_matched_noise', 'kmeans_silhouette_full',
                    'kmeans_silhouette_matched_noise', 'gmm_bic_full', 'gmm_bic_matched_noise'}
        self.assertEqual(set(self.methods), expected)
        self.assertEqual(self.info['k_hdbscan'], 3)
        self.assertEqual(self.methods['kmeans_khdb_full']['k'], 3)

    def test_noise_protocols(self):
        hdb_noise = self.hdb == NOISE
        same = self.methods['kmeans_khdb_same_points']['labels']
        self.assertTrue(np.array_equal(same == NOISE, hdb_noise))
        self.assertFalse(np.any(self.methods['kmeans_khdb_full']['labels'] == NOISE))
        for name in ['kmeans_khdb_matched_noise', 'ward_khdb_matched_noise', 'gmm_bic_matched_noise']:
            self.assertEqual(np.sum(self.methods[name]['labels'] == NOISE), np.sum(hdb_noise))

    def test_separated_blobs_agree_across_methods(self):
        result = agreement(self.hdb, self.methods['kmeans_khdb_same_points']['labels'])
        self.assertGreater(result['ari'], .99)
        self.assertEqual(agreement(self.hdb, self.hdb)['noise_jaccard'], 1.)
        destination = hdbscan_noise_destination(self.methods, self.hdb)
        self.assertIn('kmeans_khdb_full', destination)

    def test_degenerate_inputs(self):
        methods, info = run_methods(np.zeros((5, 3)), np.full(5, NOISE))
        self.assertEqual(set(methods), {'hdbscan'})
        all_noise = np.random.default_rng(0).normal(size=(60, 3))
        methods, info = run_methods(all_noise, np.full(60, NOISE), k_range=range(2, 4))
        self.assertNotIn('kmeans_khdb_full', methods)  # no HDBSCAN k to reuse
        self.assertIn('gmm_bic_full', methods)

    def test_script_end_to_end(self):
        clusterer = module_from_file('cluster_alerts_cmp', ROOT/'scripts/cluster_alerts.py')
        comparer = module_from_file('compare_clustering', ROOT/'scripts/compare_clustering.py')
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            (temp/'export').mkdir()
            write_fake_export(temp/'export')
            with contextlib.redirect_stdout(io.StringIO()):
                clusterer.run(temp/'export', temp/'groups', plot=False)
                rows = comparer.run(temp/'export', temp/'groups', temp/'cmp', plot=False)
            self.assertIn('kmeans_khdb_same_points', rows)
            self.assertTrue((temp/'cmp/COMPARISON.md').exists())
            saved = json.loads((temp/'cmp/agreement.json').read_text())
            self.assertEqual(saved['info']['k_hdbscan'], 3)


if __name__ == '__main__':
    unittest.main()
