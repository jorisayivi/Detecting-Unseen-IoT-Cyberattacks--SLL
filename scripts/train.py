"""Run reproducible SSL/classification/detection pipelines on one allocated GPU.

No reserved family enters fitting, early stopping, prototypes or calibration.
The test splits are evaluated only after a checkpoint has been selected.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score
from scipy.special import logsumexp, softmax

from iotids.data import labeled_subset, read_cache, read_json, stratified_cap
from iotids.detection import PrototypeDetector, calibrate, evaluate
from iotids.model import MaskPolicy, TrafficModel, reconstruction_loss


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # LayerNorm reductions can still differ slightly across GPUs; record hardware.


def code_hash():
    h = hashlib.sha256()
    for path in [Path(__file__), ROOT/'iotids/model.py', ROOT/'iotids/data.py', ROOT/'iotids/detection.py']:
        h.update(path.read_bytes())
    return h.hexdigest()


def claim(directory, identity):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'identity.json'
    if path.exists() and read_json(path) != identity:
        raise ValueError(f'Configuration/code changed for {directory}; use a new output root')
    dump(path, identity)
    return (directory / '_SUCCESS').exists()


def checkpoint(path, model, info):
    temp = path.with_suffix('.tmp')
    torch.save({'state_dict': model.state_dict(), 'info': info}, temp)
    os.replace(temp, path)


def load_checkpoint(path, model):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(payload['state_dict'])
    return payload['info']


def model_for(state, classes, config, device):
    return TrafficModel(state, classes, hidden=tuple(config['hidden']),
                        embedding=config['embedding']).to(device)


def tensors(cache, part, device, indices=None):
    x, missing, y = read_cache(cache, part)
    if indices is not None:
        x, missing, y = x[indices], missing[indices], y[indices]
    return tuple(torch.as_tensor(np.array(v, copy=True), device=device) for v in (x, missing, y))


@torch.no_grad()
def dev_f1(model, data, batch, classes):
    model.eval()
    x, missing, y = data
    prediction = torch.cat([model.classify(x[k:k+batch], missing[k:k+batch])[1].argmax(1)
                            for k in range(0, len(x), batch)]).cpu().numpy()
    return float(f1_score(y.cpu().numpy(), prediction, labels=list(range(classes)), average='macro', zero_division=0))


def pretrain(cache, directory, pipeline, config, state, meta, device):
    identity = dict(stage='pretrain', pipeline=pipeline, config=config,
                    cache_fingerprint=meta['cache_fingerprint'], code_sha256=code_hash())
    seed = pipeline['seed']
    seed_all(seed)
    model = model_for(state, len(meta['known_classes']), config, device)
    if claim(directory, identity):
        load_checkpoint(directory/'best.pt', model)
        return {k: v.cpu().clone() for k, v in model.encoder.state_dict().items()}
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    train = tensors(cache, 'train', device)
    _, _, dev_y = read_cache(cache, 'dev')
    dev_idx = stratified_cap(dev_y, config['selection_cap'], 445)
    dev = tensors(cache, 'dev', device, dev_idx)
    np.save(directory/'dev_selection.indices.npy', dev_idx)
    groups = copy.deepcopy(state['groups'])
    if pipeline['method'] == 'shuffled_groups':
        order = np.random.default_rng(20261217).permutation(state['features']).tolist()
        offset = 0
        for key, group in groups.items():
            groups[key] = order[offset:offset+len(group)]
            offset += len(group)
    mode = 'independent_mask' if pipeline['method'] == 'independent_mask' else 'grouped_mask'
    policy = MaskPolicy(state['features'], groups, pipeline['mask_fraction'], mode, seed)
    dump(directory/'mask_policy.json', dict(policy.description(), realized_groups=groups))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['pretrain_lr'], weight_decay=1e-4)
    best, stale, records = float('inf'), 0, []
    coverage = torch.zeros(len(state['features']), device=device)
    seen = 0
    batch = config['batch_size']
    for epoch in range(config['pretrain_epochs']):
        began = time.perf_counter()
        model.train()
        order = torch.randperm(len(train[0]), device=device)
        losses = []
        for start in range(0, len(order), batch):
            take = order[start:start+batch]
            x, missing = train[0][take], train[1][take]
            mask = policy.sample(len(take), device)
            coverage += mask.sum(0)
            seen += len(take)
            optimizer.zero_grad(set_to_none=True)
            loss = reconstruction_loss(model.reconstruct(x, missing, mask), x, missing, mask, state)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite SSL loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            losses.append((float(loss.detach()), len(take)))
        model.eval()
        val = []
        # Reset each epoch: checkpoint selection uses the same known-only masks.
        val_policy = MaskPolicy(state['features'], groups, pipeline['mask_fraction'], mode, 9381)
        with torch.no_grad():
            for start in range(0, len(dev[0]), batch):
                x, missing = dev[0][start:start+batch], dev[1][start:start+batch]
                mask = val_policy.sample(len(x), device)
                value = reconstruction_loss(model.reconstruct(x, missing, mask), x, missing, mask, state)
                val.append((float(value), len(x)))
        train_loss = sum(v*n for v,n in losses)/sum(n for _,n in losses)
        val_loss = sum(v*n for v,n in val)/sum(n for _,n in val)
        row = dict(epoch=epoch+1, train_loss=train_loss, known_dev_loss=val_loss,
                   seconds=time.perf_counter()-began)
        records.append(row)
        print(json.dumps(dict(stage='pretrain', pipeline=pipeline['id'], **row)), flush=True)
        if val_loss < best - 1e-6:
            best, stale = val_loss, 0
            checkpoint(directory/'best.pt', model, row)
        else:
            stale += 1
        dump(directory/'history.json', records)
        if stale >= config['patience']:
            break
    dump(directory/'mask_coverage.json', dict(zip(state['features'], (coverage/seen).cpu().tolist())))
    load_checkpoint(directory/'best.pt', model)
    dump(directory/'cost.json', dict(peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
         epochs=len(records), total_epoch_seconds=sum(r['seconds'] for r in records)))
    (directory/'_SUCCESS').write_text('pretrained\n')
    return {k: v.cpu().clone() for k, v in model.encoder.state_dict().items()}


@torch.no_grad()
def infer(model, cache, part, device, batch, indices=None):
    model.eval()
    x, missing, labels = read_cache(cache, part)
    indices = np.arange(len(x)) if indices is None else np.asarray(indices)
    z = np.empty((len(indices), model.classifier.in_features), dtype=np.float32)
    logits = np.empty((len(indices), model.classifier.out_features), dtype=np.float32)
    for start in range(0, len(indices), batch):
        take = indices[start:start+batch]
        xx = torch.as_tensor(np.array(x[take], copy=True), device=device)
        mm = torch.as_tensor(np.array(missing[take], copy=True), device=device)
        zz, ll = model.classify(xx, mm)
        z[start:start+len(take)], logits[start:start+len(take)] = zz.cpu().numpy(), ll.cpu().numpy()
    return z, logits, np.asarray(labels[indices])


def evaluate_model(model, cache, directory, selected, meta, config, device, seed):
    classes, benign = len(meta['known_classes']), meta['benign_id']
    ztrain, _, ytrain = infer(model, cache, 'train', device, config['batch_size'], selected)
    detectors = {}
    for count in [1, 3]:
        detector = PrototypeDetector().fit(ztrain, ytrain, count, seed)
        detector.save(directory/f'prototypes_{count}.npz')
        detectors[f'prototype_{count}'] = detector
    del ztrain
    _, _, cal_y = read_cache(cache, 'cal')
    benign_idx = np.flatnonzero(cal_y == benign)
    if not len(benign_idx):
        raise ValueError('No benign calibration records')
    cal_z, cal_logits, _ = infer(model, cache, 'cal', device, config['batch_size'], benign_idx)
    score_cal = {name: obj.score(cal_z)[0] for name, obj in detectors.items()}
    score_cal['softmax'] = 1-softmax(cal_logits, axis=1).max(1)
    score_cal['energy'] = -logsumexp(cal_logits, axis=1)  # T=1 fixed, no OOD tuning.
    thresholds = {k: calibrate(v, .01) for k,v in score_cal.items()}
    np.savez_compressed(directory/'calibration_scores.npz', indices=benign_idx, **score_cal)
    del cal_z, cal_logits
    parts = {}
    for part in ['test_known', 'test_unknown']:
        zz, logits, yy = infer(model, cache, part, device, config['batch_size'])
        scores = {name: obj.score(zz)[0] for name, obj in detectors.items()}
        nearest = detectors['prototype_1'].score(zz)[1]
        scores['softmax'] = 1-softmax(logits, axis=1).max(1)
        scores['energy'] = -logsumexp(logits, axis=1)
        predicted = logits.argmax(1)
        np.savez_compressed(directory/f'{part}.predictions.npz', y=yy, predicted=predicted,
                            nearest_known_context=nearest, logits=logits, **scores)
        # Small, deterministically stratified visualization artifact; metrics use every test row.
        sample = stratified_cap(yy, 20000, 2026)
        np.savez_compressed(directory/f'{part}.embedding_sample.npz', z=zz[sample], y=yy[sample],
                            cache_indices=sample, predicted=predicted[sample])
        parts[part] = dict(scores=scores, y=yy, predicted=predicted)
        del zz, logits
    known, unknown = parts['test_known'], parts['test_unknown']
    prepared = Path(meta['prepared_metadata']).parent
    prepared_meta = read_json(prepared/'metadata.json')
    unknown_raw = np.load(cache/'test_unknown.indices.npy')
    unknown_type = np.asarray(np.load(prepared/'attack.npy',mmap_mode='r')[unknown_raw])
    result = {}
    for name in thresholds:
        metrics = evaluate(known['scores'][name], unknown['scores'][name], known['y'], known['predicted'],
                           benign, thresholds[name], classes)
        truth = np.r_[known['y'], np.full(len(unknown['y']), classes)]
        predicted = np.r_[np.where(known['scores'][name] > thresholds[name], classes, known['predicted']),
                          np.where(unknown['scores'][name] > thresholds[name], classes, unknown['predicted'])]
        metrics['open_set_macro_f1'] = float(f1_score(truth, predicted, labels=list(range(classes+1)), average='macro', zero_division=0))
        metrics['benign_calibration_records'] = len(benign_idx)
        metrics['benign_calibration_rejection'] = float((score_cal[name] > thresholds[name]).mean())
        flagged = unknown['scores'][name] > thresholds[name]
        metrics['heldout_binary_malicious_recall'] = float(((unknown['predicted'] != benign) | flagged).mean())
        metrics['unknown_recall_by_original_type'] = {
            prepared_meta['attack_folders'][int(t)] if t>=0 else '__ambiguous_type__':
                dict(records=int(np.sum(unknown_type==t)), recall=float(flagged[unknown_type==t].mean()))
            for t in np.unique(unknown_type)
        }
        result[name] = metrics
    return result


@torch.no_grad()
def benchmark(model, cache, device, batch):
    """Time model forward passes with inputs already on device; excludes data IO."""
    x,missing,_=read_cache(cache,'dev')
    xx=torch.as_tensor(np.array(x[:batch],copy=True),device=device)
    mm=torch.as_tensor(np.array(missing[:batch],copy=True),device=device)
    model.eval()
    for _ in range(3): model.classify(xx,mm)
    if device.type=='cuda':
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(device);start.record()
        for _ in range(10): model.classify(xx,mm)
        end.record();torch.cuda.synchronize(device)
        seconds=start.elapsed_time(end)/1000
    else:
        start=time.perf_counter()
        for _ in range(10): model.classify(xx,mm)
        seconds=time.perf_counter()-start
    return dict(model_only_records_per_second=len(xx)*10/max(seconds,1e-9),
                measured_batch_records=len(xx), repetitions=10,
                encoder_classifier_parameters=sum(p.numel() for module in [model.encoder,model.classifier] for p in module.parameters()),
                total_parameters_including_decoder=sum(p.numel() for p in model.parameters()),
                peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
                timing_scope='encoder+classifier on resident tensors; excludes preprocessing, IO and novelty scoring')


def fit(cache, directory, pipeline, fraction, config, state, meta, encoder, device):
    identity = dict(stage='fit', pipeline=pipeline, label_fraction=fraction, config=config,
                    cache_fingerprint=meta['cache_fingerprint'], code_sha256=code_hash())
    if claim(directory, identity):
        print(f'Already complete: {directory}', flush=True)
        return
    started = time.perf_counter()
    seed_all(pipeline['seed'] + 100)
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    classes = len(meta['known_classes'])
    model = model_for(state, classes, config, device)
    if encoder is not None:
        model.encoder.load_state_dict(encoder)
    _, _, train_y = read_cache(cache, 'train')
    selected = labeled_subset(train_y, fraction, pipeline['seed'])
    np.save(directory/'labeled_cache.indices.npy', selected)
    train = tensors(cache, 'train', device, selected)
    _, _, dev_y = read_cache(cache, 'dev')
    dev_idx = stratified_cap(dev_y, config['selection_cap'], 445)
    dev = tensors(cache, 'dev', device, dev_idx)
    np.save(directory/'dev_selection.indices.npy', dev_idx)
    counts = np.bincount(np.asarray(train_y[selected]), minlength=classes)
    weights = torch.tensor(len(selected)/(classes*counts), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(list(model.encoder.parameters())+list(model.classifier.parameters()),
                                 lr=config['finetune_lr'], weight_decay=1e-4)
    best, stale, history = -1., 0, []
    batch = config['batch_size']
    for epoch in range(config['finetune_epochs']):
        began = time.perf_counter()
        model.train()
        order = torch.randperm(len(selected), device=device)
        loss_total = 0.
        for start in range(0, len(order), batch):
            take = order[start:start+batch]
            optimizer.zero_grad(set_to_none=True)
            _, logits = model.classify(train[0][take], train[1][take])
            loss = torch.nn.functional.cross_entropy(logits, train[2][take], weight=weights)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite classification loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            loss_total += float(loss.detach())*len(take)
        score = dev_f1(model, dev, batch, classes)
        row = dict(epoch=epoch+1, train_loss=loss_total/len(selected), known_dev_macro_f1=score,
                   seconds=time.perf_counter()-began)
        print(json.dumps(dict(stage='fit', pipeline=pipeline['id'], label_fraction=fraction, **row)), flush=True)
        history.append(row)
        if score > best + 1e-6:
            best, stale = score, 0
            checkpoint(directory/'best.pt', model, row)
        else:
            stale += 1
        dump(directory/'history.json', history)
        if stale >= config['patience']:
            break
    selected_epoch = load_checkpoint(directory/'best.pt', model)
    # Free training-only tensors before potentially large test inference.
    del train, dev, optimizer
    metrics = evaluate_model(model, cache, directory, selected, meta, config, device, pipeline['seed'])
    cost = benchmark(model, cache, device, config['batch_size'])
    dump(directory/'metrics.json', dict(pipeline=pipeline, label_fraction=fraction,
        labeled_records=len(selected), labeled_records_by_class=counts.tolist(), selected_epoch=selected_epoch,
        cache_fingerprint=meta['cache_fingerprint'], known_classes=meta['known_classes'],
        detectors=metrics, seconds=time.perf_counter()-started, cost=cost,
        environment=dict(torch=torch.__version__, device=str(device),
                         gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'),
        evaluation_population='all cache test rows; feature-hash-disjoint, not capture-independent'))
    (directory/'_SUCCESS').write_text('fit and evaluated\n')


def iforest(cache, directory, pipeline, meta, config):
    identity = dict(stage='isolation_forest', pipeline=pipeline, config=config,
                    cache_fingerprint=meta['cache_fingerprint'], code_sha256=code_hash())
    if claim(directory, identity):
        return
    started = time.perf_counter()
    x, missing, y = read_cache(cache, 'train')
    selected = stratified_cap(y, config['iforest_cap'], pipeline['seed'])
    state = read_json(cache/'transform.json')
    def expanded(xx, mm):
        # Same categorical semantics as neural input; no ordinal category distances.
        categorical = {int(k): len(v)+1 for k,v in state['categorical'].items()}
        numeric = [j for j in range(xx.shape[1]) if j not in categorical]
        pieces = [xx[:, numeric], mm.astype(np.float32)]
        for j,size in categorical.items():
            pieces.append(np.eye(size, dtype=np.float32)[xx[:,j].astype(int)])
        return np.concatenate(pieces, axis=1)
    model = IsolationForest(n_estimators=config['iforest_trees'], max_samples=min(1024,len(selected)),
        random_state=pipeline['seed'], n_jobs=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    model.fit(expanded(np.asarray(x[selected]), np.asarray(missing[selected])))
    import pickle
    with (directory/'model.pkl').open('wb') as handle:
        pickle.dump(model, handle)
    np.save(directory/'fit_cache.indices.npy', selected)
    def scores(part, take=None):
        xx, mm, yy = read_cache(cache, part)
        idx = np.arange(len(xx)) if take is None else take
        out = np.empty(len(idx), dtype=np.float32)
        for start in range(0,len(idx),50000):
            ii = idx[start:start+50000]
            out[start:start+len(ii)] = -model.score_samples(expanded(xx[ii], mm[ii]))
        return out, np.asarray(yy[idx])
    _, _, cal_y = read_cache(cache, 'cal')
    cal, _ = scores('cal', np.flatnonzero(cal_y == meta['benign_id']))
    threshold = calibrate(cal)
    known, known_y = scores('test_known')
    unknown, unknown_y = scores('test_unknown')
    metrics = evaluate(known, unknown, known_y, None, meta['benign_id'], threshold, len(meta['known_classes']))
    np.savez_compressed(directory/'predictions.npz', known_score=known, unknown_score=unknown, known_y=known_y)
    dump(directory/'metrics.json', dict(pipeline=pipeline, label_fraction=None, labeled_records=0,
        known_classes=meta['known_classes'], cache_fingerprint=meta['cache_fingerprint'],
        detectors={'isolation_forest':metrics}, seconds=time.perf_counter()-started,
        note='No attack-family classifier; known-family macro-F1 is not applicable.'))
    (directory/'_SUCCESS').write_text('fit and evaluated\n')


def defaults():
    return dict(hidden=[256,128], embedding=64, batch_size=4096, pretrain_epochs=30,
                finetune_epochs=60, patience=7, pretrain_lr=.001, finetune_lr=.001,
                selection_cap=100000, iforest_cap=200000, iforest_trees=300)


def run_pipeline(cache, output, pipeline, config, device):
    cache, output = Path(cache), Path(output)
    if not (cache/'_SUCCESS').exists():
        raise ValueError(f'Incomplete cache: {cache}')
    meta, state = read_json(cache/'metadata.json'), read_json(cache/'transform.json')
    if meta['holdout'] != pipeline['holdout']:
        raise ValueError('Holdout/cache mismatch')
    if pipeline['method'] == 'isolation_forest':
        iforest(cache, output/pipeline['id'], pipeline, meta, config)
        return
    encoder = None
    if pipeline['method'] != 'supervised_mlp':
        encoder = pretrain(cache, output/pipeline['id']/'pretrain', pipeline, config, state, meta, device)
    for fraction in pipeline['label_fractions']:
        fit(cache, output/pipeline['id']/f'b{round(fraction*100):03}', pipeline, fraction,
            config, state, meta, encoder, device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=ROOT/'configs/overnight_plan.json')
    parser.add_argument('--kind', choices=['gpu','cpu','pilot'], default='gpu')
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--cache-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--pretrain-epochs', type=int, default=30)
    parser.add_argument('--finetune-epochs', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=4096)
    args = parser.parse_args()
    torch.set_num_threads(min(8, int(os.environ.get('SLURM_CPUS_PER_TASK','4'))))
    config = defaults()
    config.update(pretrain_epochs=args.pretrain_epochs, finetune_epochs=args.finetune_epochs, batch_size=args.batch_size)
    device = torch.device('cpu' if args.kind == 'cpu' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required but unavailable; request a GPU allocation')
    if args.kind == 'pilot':
        config.update(pretrain_epochs=2, finetune_epochs=3, patience=3, selection_cap=10000)
        for method in ['supervised_mlp','independent_mask','grouped_mask']:
            run_pipeline(args.cache_root/'pilot_Recon', args.output/'pilot',
                dict(id=f'pilot_{method}', holdout='Recon', method=method, seed=17,
                     mask_fraction=.3, label_fractions=[.1], study='pilot'), config, device)
    else:
        pipeline = read_json(args.plan)[args.kind][args.index]
        run_pipeline(args.cache_root/pipeline['holdout'], args.output, pipeline, config, device)
