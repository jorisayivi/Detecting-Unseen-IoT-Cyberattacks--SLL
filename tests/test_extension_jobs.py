"""Submission-matrix and collector checks without credentials or network calls."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from extension_session import BATCHES
from collect_extension import collect, VARIANTS


class ExtensionJobTests(unittest.TestCase):
    def test_full_batches_cover_nine_cases_once_without_pilots(self):
        cases=[tuple(case) for batch in BATCHES.values() for case in batch]
        self.assertEqual(len(cases),9)
        self.assertEqual(set(cases),{(h,s) for h in ['Recon','Web','Mirai'] for s in [17,29,43]})
        config=json.loads((ROOT/'configs/extension_v1.json').read_text())
        self.assertFalse(config['gpu_pilot'])
        self.assertEqual(len(cases)*4,config['expected_new_fits'])
        self.assertEqual(len(cases),config['expected_new_pretraining_checkpoints'])

    def test_collector_requires_complete_comparisons_and_original_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            base=dict(unknown_recall_at_benign_calibration_threshold=.2,unknown_auroc=.6,
                unknown_precision=.1,unknown_f1=.13,known_macro_f1_before_rejection=.5,
                benign_rejection_fpr=.01,benign_total_alert_fpr=.2)
            alert=dict(benign_total_alert_fpr=.01,unknown_recall=.1,unknown_f1=.09,
                heldout_binary_malicious_recall=.4,known_macro_f1=.3)
            for variant in VARIANTS:
                directory=root/variant;directory.mkdir()
                record=dict(study='extension_reference' if variant.startswith('original') else 'extension_v1',
                    holdout='Recon',seed=17,variant=variant,cache_fingerprint='a',
                    detectors={'prototype_1':base},calibrated_alert=alert)
                (directory/'metrics.json').write_text(json.dumps(record))
                (directory/'identity.json').write_text(json.dumps(dict(holdout='Recon',seed=17,
                    variant=variant,cache_fingerprint='a',code_sha256='same_source')))
                (directory/'_SUCCESS').touch()
            result=collect(root,root/'results',1)
            self.assertEqual(result['trained_fits'],4)
            self.assertEqual(result['original_postprocessing_references'],2)
            with self.assertRaises(ValueError):collect(root,root/'incomplete',9)
            (root/'mlp_masked_contrastive'/'_SUCCESS').unlink()
            with self.assertRaises(ValueError):collect(root,root/'missing_marker',1)


if __name__=='__main__':unittest.main()
