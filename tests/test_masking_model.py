import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iotids.model import MaskPolicy, TrafficModel, reconstruction_loss


class MaskingTests(unittest.TestCase):
    def test_mask_counts_are_matched_and_never_empty_or_full(self):
        spec = json.loads((ROOT / 'configs/dataset_spec.json').read_text())
        groups = spec['feature_groups']
        features = [n for group in groups.values() for n in group]
        for fraction in [.15, .3, .5]:
            a = MaskPolicy(features, groups, fraction, 'grouped_mask', 17)
            b = MaskPolicy(features, groups, fraction, 'independent_mask', 17)
            grouped, random = a.sample(10000, 'cpu'), b.sample(10000, 'cpu')
            self.assertTrue(torch.equal(grouped.sum(1), random.sum(1)))
            self.assertTrue((grouped.sum(1) > 0).all())
            self.assertTrue((grouped.sum(1) < len(features)).all())
            self.assertAlmostEqual(float(grouped.float().mean()), fraction, delta=.015)
            for group in groups.values():
                columns = [features.index(x) for x in group]
                self.assertTrue(torch.all(grouped[:, columns] == grouped[:, columns[:1]]))
            self.assertFalse(torch.equal(grouped, random))

    def test_hidden_missing_targets_do_not_affect_reconstruction_loss(self):
        state = {'features': ['a','b'], 'continuous': [0], 'bounded': [1], 'categorical': {}}
        predictions = torch.zeros((2,2), requires_grad=True)
        output = {'numeric': predictions, 'categorical': {}}
        target = torch.tensor([[.5,.3],[.2,.7]])
        missing = torch.tensor([[True,False],[False,False]])
        mask = torch.ones((2,2), dtype=torch.bool)
        before = reconstruction_loss(output, target, missing, mask, state)
        changed = target.clone()
        changed[0,0] = 1e20
        after = reconstruction_loss(output, changed, missing, mask, state)
        self.assertEqual(before.item(), after.item())
        before.backward()
        self.assertEqual(predictions.grad[0,0].item(), 0.)
        self.assertTrue(torch.isfinite(predictions.grad).all())

    def test_forward_supports_fractional_and_categorical_features(self):
        state = {'features': ['continuous','fraction','protocol'], 'continuous': [0],
                 'bounded': [1], 'categorical': {'2':[6,17]}}
        model = TrafficModel(state, 3, hidden=(16,8), embedding=4, dropout=0)
        x = torch.tensor([[1.,.5,1.],[-1.,.2,2.],[0.,0.,0.]])
        missing = torch.zeros_like(x, dtype=torch.bool)
        mask = torch.tensor([[False,True,False],[True,False,True],[True,True,False]])
        out = model.reconstruct(x, missing, mask)
        loss = reconstruction_loss(out, x, missing, mask, state)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        embedding, logits = model.classify(x, missing)
        self.assertEqual(tuple(embedding.shape), (3,4))
        self.assertEqual(tuple(logits.shape), (3,3))
        self.assertIsNotNone(model.encoder[0].weight.grad)


if __name__ == '__main__':
    unittest.main()
