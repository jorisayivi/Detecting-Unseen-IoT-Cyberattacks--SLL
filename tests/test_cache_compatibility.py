"""Keep aggregation strict while recognizing documented CPU/GPU float roundoff."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('compatibility', ROOT/'scripts/cache_compatibility.py')
compat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compat)
sys.path.insert(0,str(ROOT/'scripts'))
from merge_kaggle_results import find_fits


class CompatibilityTests(unittest.TestCase):
    def fixture(self):
        meta = dict(holdout='Mirai', source_revision='fixed', counts={p:10 for p in compat.PARTS},
                    selected_index_sha256={p:'a'*64 for p in compat.PARTS})
        state = dict(mean=[.28419842020570873], median=[3.9045887658199345], scale=[1.144239007867026],
                     features=['size'], groups={'size':[0]}, categorical={})
        meta['cache_fingerprint'] = compat.fingerprint(meta, state)
        return meta, state

    def test_accepts_last_bit_drift_and_preserves_original_identity(self):
        a, x = self.fixture();b, y = copy.deepcopy(a), copy.deepcopy(x)
        y['mean'][0] = .2841984202057086
        b['cache_fingerprint'] = compat.fingerprint(b, y)
        original = copy.deepcopy((a, x, b, y))
        self.assertNotEqual(a['cache_fingerprint'], b['cache_fingerprint'])
        audit = compat.compare_lineage(a, x, b, y)
        self.assertLess(audit['max_absolute_difference_by_field']['mean'],1e-14)
        self.assertEqual((a,x,b,y), original)

    def test_rejects_population_changes_and_material_normalization_changes(self):
        a, x = self.fixture();b, y = copy.deepcopy(a), copy.deepcopy(x)
        b['selected_index_sha256']['test_unknown'] = 'b'*64
        b['cache_fingerprint'] = compat.fingerprint(b, y)
        with self.assertRaises(ValueError):compat.compare_lineage(a, x, b, y)
        b, y = copy.deepcopy(a), copy.deepcopy(x)
        y['mean'][0] += 1e-6
        b['cache_fingerprint'] = compat.fingerprint(b, y)
        with self.assertRaises(ValueError):compat.compare_lineage(a, x, b, y)

    def test_rejects_tampered_fingerprint_and_other_transform_changes(self):
        a, x = self.fixture();b, y = copy.deepcopy(a), copy.deepcopy(x)
        y['scale'][0] += 1e-16;b['cache_fingerprint']='invalid'
        with self.assertRaises(ValueError):compat.compare_lineage(a, x, b, y)
        b, y = copy.deepcopy(a), copy.deepcopy(x)
        y['groups'] = {'different':[0]}
        b['cache_fingerprint'] = compat.fingerprint(b, y)
        with self.assertRaises(ValueError):compat.compare_lineage(a, x, b, y)

    def test_merger_requires_opt_in_and_rejects_mismatched_fit_lineage(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for i in range(2):
                meta,state=self.fixture()
                if i:state['mean'][0]=.2841984202057086
                meta['cache_fingerprint']=compat.fingerprint(meta,state)
                session=root/f'session{i}';fit=session/f'runs/pipeline{i}/b010'
                fit.mkdir(parents=True)
                lineage=session/'cache_provenance/Mirai';lineage.mkdir(parents=True)
                (lineage/'metadata.json').write_text(json.dumps(meta))
                (lineage/'transform.json').write_text(json.dumps(state))
                (session/'session_identity.json').write_text(json.dumps(dict(test_only=False)))
                (fit/'metrics.json').write_text(json.dumps(dict(pipeline=dict(
                    id=f'pipeline{i}',holdout='Mirai',study='main'),label_fraction=.1)))
                (fit/'identity.json').write_text(json.dumps(dict(cache_fingerprint=meta['cache_fingerprint'])))
                (fit/'_SUCCESS').write_text('fit')
            with self.assertRaises(ValueError):find_fits([root])
            audit=[]
            fits,_=find_fits([root],allow_transform_roundoff=True,compatibility_audit=audit)
            self.assertEqual(len(fits),2);self.assertEqual(len(audit),1)
            (fit/'identity.json').write_text(json.dumps(dict(cache_fingerprint='tampered')))
            with self.assertRaises(ValueError):find_fits([root],allow_transform_roundoff=True)


if __name__ == '__main__':
    unittest.main()
