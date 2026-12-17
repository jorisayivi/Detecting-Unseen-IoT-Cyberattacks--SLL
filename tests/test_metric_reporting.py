"""Check class imbalance and exact reconstruction of reported decisions."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('metric_report', ROOT/'tools/report_standard_metrics.py')
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class MetricReportingTests(unittest.TestCase):
    def test_high_accuracy_can_hide_zero_unknown_recall(self):
        fit = dict(pipeline=dict(id='fixture', holdout='Recon', seed=17, method='isolation_forest'),
            label_fraction=None, detectors={'isolation_forest':dict(test_known_records=950,
                test_unknown_records=50, unknown_recall_at_benign_calibration_threshold=0,
                known_rejection_rate=0, benign_rejection_fpr=0,
                unknown_auroc=.5, unknown_average_precision=.05)})
        metrics = report.standard(fit)['unknown_detection']
        self.assertEqual(metrics['accuracy'], .95)
        self.assertEqual(metrics['recall'], 0)
        self.assertEqual(metrics['precision'], 0)
        self.assertEqual(metrics['f1'], 0)
        self.assertEqual(metrics['tn'], 950)
        self.assertEqual(metrics['fn'], 50)

    def test_rounded_rates_cannot_silently_invent_counts(self):
        self.assertEqual(report.count(3/7, 7), 3)
        with self.assertRaises(ValueError):
            report.count(.333, 10)
        with self.assertRaises(ValueError):
            report.count(1.1, 100)

    def test_protocol_fields_keep_main_and_ablation_results_separate(self):
        fit = dict(pipeline=dict(id='fixture', holdout='Recon', seed=17,
            method='grouped_mask', study='mask_rate', mask_fraction=.5), label_fraction=.1,
            detectors={'prototype_1':dict(test_known_records=950,test_unknown_records=50,
                unknown_recall_at_benign_calibration_threshold=.2,known_rejection_rate=0,
                benign_rejection_fpr=0,unknown_auroc=.8,unknown_average_precision=.4)})
        row=report.standard(fit)
        self.assertEqual(row['study'],'mask_rate')
        self.assertEqual(row['mask_fraction'],.5)
        self.assertEqual(row['label_fraction'],.1)


if __name__ == '__main__':
    unittest.main()
