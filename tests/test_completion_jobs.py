"""The completion schedule must cover missing work without repeating first fits."""
import ast
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('completion_builder', ROOT/'tools/build_completion_jobs.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class CompletionJobTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((ROOT/'configs/overnight_plan.json').read_text())

    def test_exact_complement_of_first_twelve_fits(self):
        batches = builder.remaining_batches()
        completed = builder.verify_matrix(self.plan, batches)
        self.assertEqual(len(completed), 12)
        self.assertEqual([len(builder.expected_fits(self.plan, b['chunks'])) for b in batches], [33, 54, 6])
        sources = [builder.driver_source(b, self.plan) for b in batches]
        for source in sources:
            ast.parse(source)
            self.assertIn('"--max-train", 2_000_000', source)
            self.assertIn('"--eval-cap", 0', source)
            self.assertIn('"--pretrain-epochs", 30', source)
            self.assertIn('"--finetune-epochs", 60', source)

    def test_duplicate_or_missing_chunks_are_rejected(self):
        batches = builder.remaining_batches()
        batches[0]['chunks'].append(('Recon', 29, 'main'))
        with self.assertRaises(ValueError):
            builder.verify_matrix(self.plan, batches)
        batches = builder.remaining_batches()
        batches[1]['chunks'].pop()
        with self.assertRaises(ValueError):
            builder.verify_matrix(self.plan, batches)


if __name__ == '__main__':
    unittest.main()
