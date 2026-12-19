"""Behavioral and end-to-end checks; synthetic outputs are never benchmark scores."""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'scripts'))
from iotids.extension import (TransformerTrafficModel, supervised_contrastive_loss,
                             fit_alert_rule, apply_alert_rule)
from iotids.model import reconstruction_loss
from extension_inputs import materialize, verify_original
from train_extension import fine_tune, fit_transformer_pretraining
import test_data_integrity as fixtures


class ExtensionUnitTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_transformer_hidden_values_cannot_change_embedding_and_gradients_flow(self):
        state = dict(features=['size','flag','protocol'], continuous=[0], bounded=[1], categorical={'2':[6,17]})
        model = TransformerTrafficModel(state, 2, width=8, layers=2, heads=2, feedforward=16, dropout=0)
        x = torch.tensor([[1.,.2,1.],[2.,.7,2.]])
        mask = torch.tensor([[True,False,True],[True,False,True]])
        changed = x.clone(); changed[:,0] = 100.; changed[:,2] = 0.
        model.eval()
        a, b = model.encode(x, mask=mask), model.encode(changed, mask=mask)
        self.assertTrue(torch.equal(a,b))
        missing = torch.zeros_like(mask)
        result = model.reconstruct(x, missing, mask)
        loss = reconstruction_loss(result, x, missing, mask, state)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.encoder.mask_value.grad)
        self.assertGreater(float(model.encoder.blocks.layers[0].self_attn.in_proj_weight.grad.abs().sum()), 0.)
        self.assertEqual(tuple(model.classify(x)[1].shape),(2,2))

    def test_contrastive_chunking_preserves_full_objective_and_gradient(self):
        torch.manual_seed(13)
        a = torch.randn(6,2,8,requires_grad=True)
        b = a.detach().clone().requires_grad_()
        labels = torch.tensor([0,0,1,1,2,2])
        weights = torch.tensor([1.,2.,.5])
        loss_a = supervised_contrastive_loss(a, labels, class_weights=weights, chunk_size=3)
        loss_b = supervised_contrastive_loss(b, labels, class_weights=weights, chunk_size=100)
        loss_a.backward(); loss_b.backward()
        self.assertAlmostEqual(float(loss_a),float(loss_b),places=5)
        self.assertTrue(torch.allclose(a.grad,b.grad,atol=2e-6,rtol=2e-5))

    def test_contrastive_prefers_same_class_neighbors_and_handles_singletons(self):
        labels = torch.tensor([0,0,1,1])
        good = torch.tensor([[[1.,0.]]*2]*2+[[[0.,1.]]*2]*2,requires_grad=True)
        bad = good.detach().clone()[torch.tensor([0,2,1,3])].requires_grad_()
        self.assertLess(float(supervised_contrastive_loss(good,labels)),float(supervised_contrastive_loss(bad,labels)))
        loss = supervised_contrastive_loss(torch.randn(3,2,5,requires_grad=True),torch.arange(3))
        loss.backward(); self.assertTrue(torch.isfinite(loss))
        with self.assertRaises(ValueError): supervised_contrastive_loss(torch.zeros(3,1,5),torch.arange(3))

    def test_complete_alert_calibration_counts_union_and_ties(self):
        rng = np.random.default_rng(5)
        scores, logits = rng.uniform(size=1000), rng.normal(size=(1000,3))
        rule = fit_alert_rule(scores,logits,0,.01)
        prediction = apply_alert_rule(scores,logits,rule)
        self.assertLessEqual(float((prediction != 0).mean()),.01)
        ties = fit_alert_rule(np.ones(100),np.zeros((100,3)),0,.01)
        self.assertTrue(np.all(apply_alert_rule(np.ones(100),np.zeros((100,3)),ties)==0))
        manual = dict(benign_id=0, novelty_threshold=1., attack_threshold=.8)
        p = apply_alert_rule(np.array([2.,0.,0.]),np.array([[5.,0.,0.],[0.,0.,5.],[5.,0.,0.]]),manual)
        self.assertEqual(p.tolist(),[3,2,0])
        with self.assertRaises(ValueError): fit_alert_rule(np.ones(100),np.ones((99,3)),0)


class ExtensionIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        fixtures.DataIntegrityTests.setUpClass()
        cls.root = fixtures.DataIntegrityTests.root
        cls.cache = fixtures.DataIntegrityTests.cache
        cls.meta = json.loads((cls.cache/'metadata.json').read_text())
        cls.state = json.loads((cls.cache/'transform.json').read_text())
        cls.config = json.loads((ROOT/'configs/extension_v1.json').read_text())
        cls.config.update(hidden=[24,16], embedding=8, batch_size=64, pretrain_epochs=2,
            finetune_epochs=2, patience=2, selection_cap=100, transformer_layers=1,
            attention_heads=2, transformer_ffn=16, transformer_amp=False, contrastive_chunk=32)

    @classmethod
    def tearDownClass(cls):
        fixtures.DataIntegrityTests.tearDownClass()

    def test_saved_preprocessing_and_population_reused_exactly(self):
        output = self.root/'restored_exact'
        with contextlib.redirect_stdout(io.StringIO()):
            meta = materialize(fixtures.DataIntegrityTests.prepared,self.cache,output,testing=True)
        self.assertEqual(meta,self.meta)
        for part in ['train','dev','cal','test_known','test_unknown']:
            for suffix in ['x','missing','y','indices']:
                self.assertTrue(np.array_equal(np.load(output/f'{part}.{suffix}.npy'),np.load(self.cache/f'{part}.{suffix}.npy')))
        changed = json.loads((output/'metadata.json').read_text()); changed['holdout']='Web'
        (output/'metadata.json').write_text(json.dumps(changed))
        with self.assertRaises(ValueError): materialize(fixtures.DataIntegrityTests.prepared,self.cache,output,testing=True)

    def test_new_objectives_train_select_calibrate_and_enforce_identity(self):
        out = self.root/'extension_fit'
        with contextlib.redirect_stdout(io.StringIO()):
            encoder = fit_transformer_pretraining(self.cache,out/'pretrain',self.config,self.state,self.meta,'Recon',17,torch.device('cpu'))
            for variant in ['mlp_scratch_contrastive','transformer_masked_ce','transformer_masked_contrastive']:
                init = encoder if variant.startswith('transformer') else None
                fine_tune(self.cache,out/variant,variant,init,{'test_only':True},self.config,self.state,self.meta,'Recon',17,torch.device('cpu'))
                self.assertTrue((out/variant/'_SUCCESS').exists())
                result = json.loads((out/variant/'metrics.json').read_text())
                self.assertTrue(0 <= result['detectors']['prototype_1']['unknown_auroc'] <= 1)
                self.assertLessEqual(result['calibrated_alert']['calibration']['empirical_benign_alert_rate'],.01)
                predictions = np.load(out/variant/'test_unknown.predictions.npz')
                self.assertEqual(len(predictions['y']),self.meta['counts']['test_unknown'])
            with self.assertRaises(ValueError):
                fine_tune(self.cache,out/'mlp_scratch_contrastive','mlp_scratch_contrastive',None,
                    {'test_only':True},dict(self.config,temperature=.2),self.state,self.meta,'Recon',17,torch.device('cpu'))

    def test_original_checkpoint_mismatch_is_not_silently_imported(self):
        directory = self.root/'fake_import'; directory.mkdir()
        (directory/'identity.json').write_text(json.dumps(dict(stage='pretrain',pipeline=dict(
            holdout='Recon',seed=17,method='grouped_mask',study='main'),code_sha256='changed',
            cache_fingerprint=self.meta['cache_fingerprint'])))
        with self.assertRaises(ValueError): verify_original(directory,self.meta,'Recon',17)


if __name__ == '__main__': unittest.main()
