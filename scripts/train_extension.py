"""Train the approved attention/contrastive follow-up; never run a GPU pilot.

One process handles a family/seed: import the frozen masked MLP encoder, train
three or four controlled variants, and evaluate only after known-dev selection.
Original runs are inputs; all writes use a new experiment namespace.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from iotids.data import labeled_subset, read_cache, read_json, stratified_cap
from iotids.detection import PrototypeDetector, calibrate, evaluate
from iotids.model import TrafficModel, MaskPolicy, reconstruction_loss
from iotids.extension import (TransformerTrafficModel, supervised_contrastive_loss,
                             fit_alert_rule, apply_alert_rule, attack_probability)
from extension_inputs import verify_original, original_run, sha256
from train import seed_all, checkpoint, load_checkpoint, tensors, dev_f1, infer, claim, dump


def source_hash():
    digest = hashlib.sha256()
    for path in [Path(__file__), ROOT/'scripts/extension_inputs.py', ROOT/'scripts/train.py',
                 *sorted((ROOT/'iotids').glob('*.py'))]:
        digest.update(path.name.encode()); digest.update(path.read_bytes())
    return digest.hexdigest()


def make_model(state, classes, architecture, config, device):
    if architecture == 'mlp':
        model = TrafficModel(state, classes, hidden=tuple(config['hidden']), embedding=config['embedding'])
    elif architecture == 'transformer':
        model = TransformerTrafficModel(state, classes, width=config['embedding'],
                layers=config['transformer_layers'], heads=config['attention_heads'],
                feedforward=config['transformer_ffn'])
    else:
        raise ValueError('Unknown architecture')
    return model.to(device)


def amp_context(device, enabled):
    return torch.autocast(device_type='cuda', dtype=torch.float16) if enabled and device.type == 'cuda' else contextlib.nullcontext()


def identity_base(meta, config, family, seed):
    return dict(study='extension_v1', holdout=family, seed=seed, config=config,
                code_sha256=source_hash(), cache_fingerprint=meta['cache_fingerprint'],
                selected_index_sha256=meta['selected_index_sha256'])


def fit_transformer_pretraining(cache, directory, config, state, meta, family, seed, device):
    identity = dict(identity_base(meta, config, family, seed), stage='pretrain', architecture='transformer',
                    objective='type_aware_group_mask_reconstruction', mask_fraction=.3)
    seed_all(seed)
    model = make_model(state, len(meta['known_classes']), 'transformer', config, device)
    if claim(directory, identity):
        load_checkpoint(directory/'best.pt', model)
        return {k:v.cpu().clone() for k,v in model.encoder.state_dict().items()}
    train = tensors(cache, 'train', device)
    _, _, dev_y = read_cache(cache, 'dev')
    dev_indices = stratified_cap(dev_y, config['selection_cap'], 445)
    np.save(directory/'dev_selection.indices.npy', dev_indices)
    dev = tensors(cache, 'dev', device, dev_indices)
    policy = MaskPolicy(state['features'], state['groups'], .3, 'grouped_mask', seed)
    dump(directory/'mask_policy.json', policy.description())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['transformer_lr'], weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == 'cuda' and config['transformer_amp'])
    history, best, stale = [], float('inf'), 0
    for epoch in range(config['pretrain_epochs']):
        began = time.monotonic(); model.train(); loss_sum = 0.; count = 0
        order = torch.randperm(len(train[0]), device=device)
        for start in range(0, len(order), config['batch_size']):
            take = order[start:start+config['batch_size']]
            x, missing = train[0][take], train[1][take]
            mask = policy.sample(len(x), device)
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device, config['transformer_amp']):
                outputs = model.reconstruct(x, missing, mask)
                loss = reconstruction_loss(outputs, x, missing, mask, state)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite transformer reconstruction loss')
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=not scaler.is_enabled())
            scaler.step(optimizer); scaler.update()
            loss_sum += float(loss.detach())*len(x); count += len(x)
        model.eval(); validation_sum = 0.; validation_n = 0
        val_policy = MaskPolicy(state['features'], state['groups'], .3, 'grouped_mask', 9381)
        with torch.no_grad():
            for start in range(0, len(dev[0]), config['batch_size']):
                x, missing = dev[0][start:start+config['batch_size']], dev[1][start:start+config['batch_size']]
                mask = val_policy.sample(len(x), device)
                with amp_context(device, config['transformer_amp']):
                    loss = reconstruction_loss(model.reconstruct(x, missing, mask), x, missing, mask, state)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite known-development reconstruction loss')
                validation_sum += float(loss)*len(x); validation_n += len(x)
        score = validation_sum/validation_n
        row = dict(epoch=epoch+1, train_loss=loss_sum/count, known_dev_loss=score,
                   seconds=time.monotonic()-began)
        history.append(row); print(json.dumps(dict(stage='transformer_pretrain', holdout=family, seed=seed, **row)), flush=True)
        if score < best-1e-6:
            best, stale = score, 0; checkpoint(directory/'best.pt', model, row)
        else:
            stale += 1
        dump(directory/'history.json', history)
        if stale >= config['patience']:
            break
    load_checkpoint(directory/'best.pt', model)
    encoder = {k:v.cpu().clone() for k,v in model.encoder.state_dict().items()}
    dump(directory/'cost.json', dict(epochs=len(history), epoch_seconds=sum(r['seconds'] for r in history)))
    (directory/'_SUCCESS').write_text('pretrained and known-dev-selected\n')
    del train, dev, model, optimizer; gc.collect()
    if device.type == 'cuda': torch.cuda.empty_cache()
    return encoder


def evaluate_selected(model, cache, directory, selected, state, meta, config, device, seed):
    """Fixed detector and both alert policies, with all threshold fitting benign-only."""
    classes, benign = len(meta['known_classes']), meta['benign_id']
    z, _, labels = infer(model, cache, 'train', device, config['batch_size'], selected)
    detector = PrototypeDetector().fit(z, labels, prototypes=1, seed=seed)
    detector.save(directory/'prototypes_1.npz'); del z, labels
    _, _, cal_y = read_cache(cache, 'cal')
    cal_indices = np.flatnonzero(cal_y == benign)
    z, logits, _ = infer(model, cache, 'cal', device, config['batch_size'], cal_indices)
    cal_scores = detector.score(z)[0]
    threshold = calibrate(cal_scores, .01)
    rule = fit_alert_rule(cal_scores, logits, benign, .01)
    dump(directory/'alert_rule.json', rule)
    np.savez_compressed(directory/'calibration_scores.npz', indices=cal_indices,
                        prototype_1=cal_scores, logits=logits, attack_probability=attack_probability(logits, benign))
    del z, logits
    parts = {}
    for part in ['test_known', 'test_unknown']:
        z, logits, y = infer(model, cache, part, device, config['batch_size'])
        scores, nearest = detector.score(z)
        pred = logits.argmax(1)
        calibrated = apply_alert_rule(scores, logits, rule)
        sample = stratified_cap(y, 20000, 2026)
        np.savez_compressed(directory/f'{part}.embedding_sample.npz', z=z[sample], y=y[sample],
                            cache_indices=sample, predicted=pred[sample])
        np.savez_compressed(directory/f'{part}.predictions.npz', y=y, logits=logits,
                            prototype_1=scores, predicted=pred, nearest_known_context=nearest,
                            calibrated_prediction=calibrated)
        parts[part] = dict(y=y, scores=scores, predicted=pred, calibrated=calibrated)
        del z, logits
    known, unknown = parts['test_known'], parts['test_unknown']
    base = evaluate(known['scores'], unknown['scores'], known['y'], known['predicted'],
                    benign, threshold, classes)
    base['benign_calibration_rejection'] = float((cal_scores > threshold).mean())
    base['benign_calibration_records'] = len(cal_scores)
    truth = np.r_[known['y'], np.full(len(unknown['y']), classes)]
    decision = np.r_[np.where(known['scores'] > threshold, classes, known['predicted']),
                      np.where(unknown['scores'] > threshold, classes, unknown['predicted'])]
    base['open_set_macro_f1'] = float(f1_score(truth, decision, labels=list(range(classes+1)), average='macro', zero_division=0))
    base['heldout_binary_malicious_recall'] = float(((unknown['predicted'] != benign) | (unknown['scores'] > threshold)).mean())
    classic_p, classic_r, classic_f, _ = precision_recall_fscore_support(truth == classes, decision == classes, average='binary', zero_division=0)
    base.update(unknown_precision=float(classic_p), unknown_recall=float(classic_r), unknown_f1=float(classic_f),
                known_accuracy=float((known['y'] == known['predicted']).mean()))
    final_pred = np.r_[known['calibrated'], unknown['calibrated']]
    p, r, f, _ = precision_recall_fscore_support(truth == classes, final_pred == classes, average='binary', zero_division=0)
    operational = dict(unknown_precision=float(p), unknown_recall=float(r), unknown_f1=float(f),
        benign_total_alert_fpr=float((known['calibrated'][known['y'] == benign] != benign).mean()),
        known_attack_binary_recall=float((known['calibrated'][known['y'] != benign] != benign).mean()),
        heldout_binary_malicious_recall=float((unknown['calibrated'] != benign).mean()),
        known_macro_f1=float(f1_score(known['y'], known['calibrated'], labels=list(range(classes)), average='macro', zero_division=0)),
        open_set_macro_f1=float(f1_score(truth, final_pred, labels=list(range(classes+1)), average='macro', zero_division=0)),
        confusion_matrix=confusion_matrix(truth, final_pred, labels=list(range(classes+1))).tolist(),
        calibration=rule)
    return dict(prototype_1=base), operational


def fine_tune(cache, directory, variant, encoder, initialization, config, state, meta, family, seed, device):
    identity = dict(identity_base(meta, config, family, seed), stage='fit', variant=variant,
                    label_fraction=.1, initialization=initialization)
    if claim(directory, identity):
        return
    seed_all(seed+100)
    architecture = 'transformer' if variant.startswith('transformer') else 'mlp'
    contrastive = variant.endswith('contrastive')
    model = make_model(state, len(meta['known_classes']), architecture, config, device)
    if encoder is not None:
        model.encoder.load_state_dict(encoder, strict=True)
    _, _, train_y = read_cache(cache, 'train')
    selected = labeled_subset(train_y, .1, seed)
    np.save(directory/'labeled_cache.indices.npy', selected)
    train = tensors(cache, 'train', device, selected)
    _, _, dev_y = read_cache(cache, 'dev')
    dev_indices = stratified_cap(dev_y, config['selection_cap'], 445)
    np.save(directory/'dev_selection.indices.npy', dev_indices)
    dev = tensors(cache, 'dev', device, dev_indices)
    counts = np.bincount(train_y[selected], minlength=len(meta['known_classes']))
    weights = torch.tensor(len(selected)/(len(counts)*counts), device=device, dtype=torch.float32)
    lr = config['transformer_lr'] if architecture == 'transformer' else config['finetune_lr']
    parameters = list(model.encoder.parameters())+list(model.classifier.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=1e-4)
    amp = architecture == 'transformer' and config['transformer_amp']
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == 'cuda' and amp)
    history, best, stale = [], -1., 0
    began_fit = time.monotonic()
    for epoch in range(config['finetune_epochs']):
        began = time.monotonic(); model.train()
        order = torch.randperm(len(selected), device=device)
        sums = np.zeros(3); records = 0
        for start in range(0, len(order), config['batch_size']):
            take = order[start:start+config['batch_size']]
            x, missing, y = (v[take] for v in train)
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device, amp):
                z, logits = model.classify(x, missing)
                ce = torch.nn.functional.cross_entropy(logits.float(), y, weight=weights)
                metric = ce*0.
                if contrastive:
                    z2 = model.encode(x, missing)
                    # Keep temperature/log-sum-exp arithmetic in FP32 even when
                    # the transformer forward pass uses mixed precision.
                    with torch.autocast(device_type=device.type, enabled=False):
                        metric = supervised_contrastive_loss(torch.stack([z.float(), z2.float()], 1), y,
                            config['temperature'], weights, config['contrastive_chunk'])
                loss = ce + config['contrastive_weight']*metric
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite fine-tuning loss')
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=not scaler.is_enabled())
            scaler.step(optimizer); scaler.update()
            sums += np.array([float(loss.detach()), float(ce.detach()), float(metric.detach())])*len(take)
            records += len(take)
        score = dev_f1(model, dev, config['batch_size'], len(meta['known_classes']))
        row = dict(epoch=epoch+1, train_loss=sums[0]/records, classification_loss=sums[1]/records,
                   contrastive_loss=sums[2]/records, known_dev_macro_f1=score, seconds=time.monotonic()-began)
        history.append(row); print(json.dumps(dict(stage='finetune', variant=variant, holdout=family, seed=seed, **row)), flush=True)
        if score > best+1e-6:
            best, stale = score, 0; checkpoint(directory/'best.pt', model, row)
        else:
            stale += 1
        dump(directory/'history.json', history)
        if stale >= config['patience']:
            break
    selected_epoch = load_checkpoint(directory/'best.pt', model)
    del train, dev, optimizer; gc.collect()
    if device.type == 'cuda': torch.cuda.empty_cache()
    detectors, operational = evaluate_selected(model, cache, directory, selected, state, meta, config, device, seed)
    dump(directory/'metrics.json', dict(holdout=family, seed=seed, variant=variant, study='extension_v1',
         label_fraction=.1, labeled_records=len(selected), labeled_records_by_class=counts.tolist(),
         known_classes=meta['known_classes'], cache_fingerprint=meta['cache_fingerprint'],
         detectors=detectors, calibrated_alert=operational, selected_epoch=selected_epoch,
         epochs=len(history), seconds=time.monotonic()-began_fit,
         parameters=sum(p.numel() for p in model.parameters()),
         environment=dict(torch=torch.__version__, device=str(device),
             gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'),
         evaluation_population='complete original feature-hash-disjoint test; follow-up motivated by core results'))
    (directory/'_SUCCESS').write_text('fit, known-dev-selected and evaluated\n')
    del model; gc.collect()
    if device.type == 'cuda': torch.cuda.empty_cache()


def evaluate_original(cache, directory, run, method, config, state, meta, family, seed, device):
    imported = verify_original(run/'b010', meta, family, seed, 'fit', method)
    identity = dict(identity_base(meta, config, family, seed), stage='original_postprocessing',
                    variant=f'original_{method}', initialization=imported)
    if claim(directory, identity): return
    seed_all(seed+100)
    model = make_model(state, len(meta['known_classes']), 'mlp', config, device)
    load_checkpoint(run/'b010/best.pt', model)
    selected = np.load(run/'b010/labeled_cache.indices.npy')
    _, _, labels = read_cache(cache, 'train')
    if not np.array_equal(selected, labeled_subset(labels, .1, seed)):
        raise ValueError('Original labeled subset differs from the paired extension')
    detectors, operational = evaluate_selected(model, cache, directory, selected, state, meta, config, device, seed)
    # Verify inference reproduces the original primary result before comparing.
    original = read_json(run/'b010/metrics.json')['detectors']['prototype_1']
    for key in ['unknown_auroc', 'unknown_recall_at_benign_calibration_threshold', 'benign_rejection_fpr',
                'known_macro_f1_before_rejection', 'benign_total_alert_fpr']:
        if not math.isclose(detectors['prototype_1'][key], original[key], abs_tol=5e-5):
            raise ValueError(f'Original checkpoint reproduction failed: {key}')
    dump(directory/'metrics.json', dict(holdout=family, seed=seed, variant=f'original_{method}',
         study='extension_reference', label_fraction=.1, known_classes=meta['known_classes'],
         cache_fingerprint=meta['cache_fingerprint'], detectors=detectors, calibrated_alert=operational,
         original_checkpoint=imported, note='Postprocessing only, not an additional trained fit'))
    (directory/'_SUCCESS').write_text('original reproduced; full-alert rule evaluated\n')
    del model; gc.collect()
    if device.type == 'cuda': torch.cuda.empty_cache()


def run_case(cache, inputs, output, family, seed, config, device, testing=False):
    cache, output = Path(cache), Path(output)
    meta, state = read_json(cache/'metadata.json'), read_json(cache/'transform.json')
    if not (cache/'_SUCCESS').exists() or meta['holdout'] != family:
        raise ValueError('Cache/family mismatch or incomplete cache')
    if meta['subset_for_testing_only'] and not testing:
        raise ValueError('A synthetic fixture cannot enter the full study')
    original = original_run(inputs, family, seed)
    imported = verify_original(original/'pretrain', meta, family, seed)
    payload = torch.load(original/'pretrain/best.pt', map_location='cpu', weights_only=False)
    encoder = {k.removeprefix('encoder.'):v for k,v in payload['state_dict'].items() if k.startswith('encoder.')}
    del payload
    output.mkdir(parents=True, exist_ok=True)
    for variant, initial_encoder, initial_id in [
        ('mlp_scratch_contrastive', None, dict(kind='random_initialization')),
        ('mlp_masked_contrastive', encoder, imported)]:
        fine_tune(cache, output/variant, variant, initial_encoder, initial_id, config, state, meta, family, seed, device)
    del encoder
    tf_directory = output/'transformer_pretrain'
    encoder = fit_transformer_pretraining(cache, tf_directory, config, state, meta, family, seed, device)
    initial_id = dict(kind='extension_transformer_pretraining', sha256=sha256(tf_directory/'best.pt'))
    for variant in ['transformer_masked_ce', 'transformer_masked_contrastive']:
        fine_tune(cache, output/variant, variant, encoder, initial_id, config, state, meta, family, seed, device)
    del encoder
    for method in ['supervised_mlp', 'grouped_mask']:
        evaluate_original(cache, output/f'original_{method}', original_run(inputs, family, seed, method),
                          method, config, state, meta, family, seed, device)
    summary = dict(holdout=family, seed=seed, trained_fits=4, pretraining_checkpoints=1,
                   reproduced_references=2, status='complete', test_only=testing)
    dump(output/'case_summary.json', summary)
    (output/'_SUCCESS').write_text('case complete\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['cache', 'inputs', 'output', 'config']:
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--holdout', choices=['Recon','Web','Mirai'], required=True)
    parser.add_argument('--seed', type=int, choices=[17,29,43], required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('This study requires an allocated GPU')
    run_case(args.cache, args.inputs, args.output, args.holdout, args.seed,
             read_json(args.config), device)
