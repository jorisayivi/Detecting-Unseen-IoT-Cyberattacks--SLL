"""Verify data exclusion, conflicting duplicates, and nested label budgets."""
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
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iotids.data import labeled_subset, transform


def module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare_module = module_from_file('prepare_data', ROOT / 'scripts/prepare_data.py')
cache_module = module_from_file('cache_holdout', ROOT / 'scripts/cache_holdout.py')


class DataIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='iot-integrity-')
        cls.root = Path(cls.temp.name)
        cls.raw = cls.root / 'raw'
        spec = json.loads((ROOT / 'configs/dataset_spec.json').read_text())
        features = [x for group in spec['feature_groups'].values() for x in group]
        columns = features + ['IAT', 'Number']
        representatives = {}
        for folder, family in spec['folder_to_family'].items():
            representatives.setdefault(family, folder)
        rng = np.random.default_rng(771)
        frames = {}
        for family, folder in representatives.items():
            frame = pd.DataFrame(rng.lognormal(size=(400, len(columns))), columns=columns)
            for name in spec['feature_groups']['protocol_indicators']:
                frame[name] = rng.choice([0., .5, 1.], len(frame))
            frame['Protocol Type'] = 99 if family == 'Recon' else rng.choice([6, 17], len(frame))
            frames[family] = frame
        # Identical retained features in two families must be quarantined globally.
        families = list(frames)
        first, second = families[0], families[1]
        cls.conflict_family = first
        frames[second] = pd.concat([frames[second], frames[first].iloc[[0]]], ignore_index=True)
        # Same-family duplicates collapse even if excluded recording columns differ.
        dup = frames[first].iloc[[1, 1]].copy()
        dup['IAT'] = [1e15, 1e16]
        frames[first] = pd.concat([frames[first], dup], ignore_index=True)
        for family, frame in frames.items():
            folder = cls.raw / representatives[family]
            folder.mkdir(parents=True)
            frame.to_csv(folder / 'fixture.csv', index=False)
        # Fine-type ambiguity within the Web family must not invent a specific type.
        extra = cls.raw / 'BrowserHijacking'
        if extra.name != representatives['Web']:
            extra.mkdir()
            frames['Web'].iloc[[5]].to_csv(extra / 'fixture.csv', index=False)
        cls.prepared = cls.root / 'prepared'
        with contextlib.redirect_stdout(io.StringIO()):
            cls.meta = prepare_module.prepare(cls.raw, cls.prepared, ROOT / 'configs/dataset_spec.json',
                                               ROOT / 'configs/ciciot2023_manifest.json', True, chunk_rows=73)
            cls.cache = cls.root / 'cache'
            cache_module.cache_holdout(cls.prepared, cls.cache, 'Recon', max_train=700)

    @classmethod
    def tearDownClass(cls):
        # Each production writer closes its memory maps before returning.
        cls.temp.cleanup()

    def test_cross_family_duplicates_quarantined(self):
        self.assertEqual(self.meta['cross_family_conflicting_groups_quarantined'], 1)
        self.assertEqual(self.meta['cross_family_conflicting_rows_quarantined'], 2)
        self.assertEqual(self.meta['retained_unique_records'], 3199)
        self.assertGreaterEqual(self.meta['ambiguous_fine_types_with_consistent_family'], 1)

    def test_partition_groups_are_disjoint(self):
        ids = np.load(self.prepared / 'hash.npy')
        self.assertEqual(len(ids), len(np.unique(ids)))
        parts = [np.load(self.cache / f'{p}.indices.npy') for p in ['train','dev','cal','test_known','test_unknown']]
        for i, left in enumerate(parts):
            for right in parts[i+1:]:
                self.assertEqual(len(np.intersect1d(left, right)), 0)

    def test_unknown_protocol_does_not_enter_fitted_vocabulary(self):
        state = json.loads((self.cache / 'transform.json').read_text())
        j = state['features'].index('Protocol Type')
        self.assertNotIn(99., state['categorical'][str(j)])
        unknown = np.load(self.cache / 'test_unknown.x.npy')
        self.assertTrue(np.all(unknown[:, j] == 0))
        self.assertEqual(state['fit_records'], len(np.load(self.cache / 'train.indices.npy')))
        original_y = np.load(self.prepared / 'family.npy')
        unknown_id = self.meta['families'].index('Recon')
        for part in ['train', 'dev', 'cal', 'test_known']:
            indices = np.load(self.cache / f'{part}.indices.npy')
            self.assertTrue(np.all(original_y[indices] != unknown_id))

    def test_nested_label_budgets_and_class_support(self):
        y = np.load(self.cache / 'train.y.npy')
        one = labeled_subset(y, .01, 17)
        ten = labeled_subset(y, .1, 17)
        all_ids = labeled_subset(y, 1., 17)
        self.assertTrue(set(one) <= set(ten) <= set(all_ids))
        self.assertEqual(set(y[one]), set(y))
        self.assertTrue(np.array_equal(ten, labeled_subset(y, .1, 17)))

    def test_transform_handles_missing_and_extreme_values_without_refit(self):
        state = json.loads((self.cache / 'transform.json').read_text())
        x = np.full((2, len(state['features'])), np.nan)
        x[1] = 1e30
        before = json.dumps(state, sort_keys=True)
        out, missing = transform(x, state)
        self.assertTrue(np.isfinite(out).all())
        self.assertTrue(missing[0].all())
        self.assertEqual(before, json.dumps(state, sort_keys=True))


if __name__ == '__main__':
    unittest.main()
