"""End-to-end tests on synthetic data; these are not research results."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import unittest

import numpy as np
import torch

import test_data_integrity as fixtures
from test_data_integrity import module_from_file, ROOT
from iotids.detection import calibrate, evaluate, PrototypeDetector

runner = module_from_file('training_runner', ROOT/'scripts/train.py')
planner = module_from_file('overnight_planner', ROOT/'scripts/make_overnight_plan.py')


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        fixtures.DataIntegrityTests.setUpClass()
        cls.cache = fixtures.DataIntegrityTests.cache
        cls.output = fixtures.DataIntegrityTests.root/'runs'
        cls.config = runner.defaults()
        cls.config.update(hidden=[24,16], embedding=8, batch_size=128,
                          pretrain_epochs=2, finetune_epochs=3, patience=3,
                          selection_cap=300, iforest_trees=10, iforest_cap=300)

    @classmethod
    def tearDownClass(cls):
        fixtures.DataIntegrityTests.tearDownClass()

    def test_all_methods_train_calibrate_and_save(self):
        for method in ['supervised_mlp','independent_mask','grouped_mask','shuffled_groups','isolation_forest']:
            pipeline = dict(id=f'synthetic_{method}', holdout='Recon', method=method, seed=17,
                            mask_fraction=.3, label_fractions=[.1], study='test_only')
            with contextlib.redirect_stdout(io.StringIO()):
                runner.run_pipeline(self.cache, self.output, pipeline, self.config, torch.device('cpu'))
                # Identical rerun must reuse completed artifacts.
                runner.run_pipeline(self.cache, self.output, pipeline, self.config, torch.device('cpu'))
            directory = self.output/pipeline['id']
            if method != 'isolation_forest':
                directory /= 'b010'
                self.assertTrue((directory/'best.pt').exists())
                self.assertTrue((directory/'test_unknown.predictions.npz').exists())
            self.assertTrue((directory/'_SUCCESS').exists())
            metrics = json.loads((directory/'metrics.json').read_text())
            for values in metrics['detectors'].values():
                self.assertTrue(0 <= values['unknown_auroc'] <= 1)
                self.assertTrue(0 <= values['benign_rejection_fpr'] <= 1)
            if method != 'isolation_forest':
                changed = dict(self.config, embedding=9)
                with self.assertRaises(ValueError):
                    runner.run_pipeline(self.cache, self.output, pipeline, changed, torch.device('cpu'))
        # Exercise the real collector with one deliberately incomplete study.
        collector = module_from_file('result_collector', ROOT/'scripts/collect_results.py')
        study = self.output/'collector_fixture'
        source = self.output/'synthetic_grouped_mask/b010'
        target = study/'Recon_grouped_mask_s17_m30/b010'
        target.parent.mkdir(parents=True)
        shutil.copytree(source,target)
        with contextlib.redirect_stdout(io.StringIO()):
            summary = collector.collect(study,self.output/'collected_fixture')
        self.assertEqual(summary['completed_fits'],1)
        self.assertEqual(summary['missing_fits'],104)
        self.assertEqual(summary['metric_rows'],4)
        self.assertTrue((self.output/'collected_fixture/unknown_auroc.pdf').exists())

    def test_calibration_ties_are_conservative(self):
        threshold = calibrate(np.ones(200))
        self.assertEqual(threshold, 1.)
        m = evaluate(np.ones(3), np.ones(2)*2, np.array([0,1,0]), np.array([0,1,0]), 0, threshold, 2)
        self.assertEqual(m['benign_rejection_fpr'], 0.)
        self.assertEqual(m['unknown_recall_at_benign_calibration_threshold'], 1.)

    def test_prototype_fit_uses_only_supplied_training_embeddings(self):
        train = np.array([[0.,0.],[1.,1.],[10.,10.],[11.,11.]])
        detector = PrototypeDetector().fit(train, np.array([0,0,1,1]))
        before = detector.centers.copy()
        scores, nearest = detector.score(np.array([[.5,.5],[500.,500.]]))
        self.assertLess(scores[0], scores[1])
        self.assertTrue(np.array_equal(before, detector.centers))
        self.assertEqual(nearest[0], 0)

    def test_overnight_accounting_and_unique_ids(self):
        plan = planner.build()
        self.assertEqual(plan['accounting']['pretraining_checkpoints'], 33)
        self.assertEqual(plan['accounting']['neural_fits'], 96)
        self.assertEqual(len({p['id'] for p in plan['gpu']}), 60)
        main = [p for p in plan['gpu'] if p['study']=='main']
        self.assertEqual(sum(len(p['label_fractions']) for p in main), 81)


if __name__ == '__main__':
    unittest.main()
