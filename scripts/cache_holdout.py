"""Build train-only transformed caches for a completely withheld attack family."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iotids.data import fit_transform_state, stratified_cap, transform


def cache_holdout(prepared, output, holdout, max_train=2000000, max_eval_per_family=0):
    prepared, output = Path(prepared), Path(output)
    if not (prepared / '_SUCCESS').exists():
        raise ValueError('Prepared dataset is incomplete')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Cache output must be empty; use a fresh directory')
    meta = json.loads((prepared / 'metadata.json').read_text(encoding='utf-8'))
    if holdout not in meta['families'] or holdout == 'Benign':
        raise ValueError('Holdout must be an attack family')
    x = np.load(prepared / 'features.npy', mmap_mode='r')
    y = np.load(prepared / 'family.npy', mmap_mode='r')
    split = np.load(prepared / 'split.npy', mmap_mode='r')
    unknown_id = meta['families'].index(holdout)
    known = [n for n in meta['families'] if n != holdout]
    mapping = {meta['families'].index(n): i for i, n in enumerate(known)}
    indices = {}
    for part, code in [('train',0),('dev',1),('cal',2),('test_known',3)]:
        idx = np.flatnonzero((split == code) & (y != unknown_id))
        if part == 'train':
            idx = idx[stratified_cap(y[idx], max_train, 1207)]
        elif max_eval_per_family:
            keep = []
            for label in np.unique(y[idx]):
                group = idx[y[idx] == label]
                keep.append(group[stratified_cap(np.zeros(len(group)), max_eval_per_family, 1207)])
            idx = np.sort(np.concatenate(keep))
        if not len(idx):
            raise ValueError(f'No eligible records in {part}')
        indices[part] = idx
    idx = np.flatnonzero((split == 3) & (y == unknown_id))
    if max_eval_per_family:
        idx = idx[stratified_cap(np.zeros(len(idx)), max_eval_per_family, 1207)]
    if not len(idx):
        raise ValueError('Reserved family has no eligible test records')
    indices['test_unknown'] = idx
    if set(np.unique(y[indices['train']])) != set(mapping):
        raise ValueError('A known family has no training support after preprocessing')
    assert all(np.all(y[v] != unknown_id) for k, v in indices.items() if k != 'test_unknown')
    state = fit_transform_state(x[indices['train']], meta['features'], meta['feature_groups'])
    output.mkdir(parents=True, exist_ok=True)
    for part, idx in indices.items():
        xx = np.lib.format.open_memmap(output / f'{part}.x.npy', mode='w+', dtype=np.float32,
                                      shape=(len(idx), len(meta['features'])))
        mm = np.lib.format.open_memmap(output / f'{part}.missing.npy', mode='w+', dtype=bool, shape=xx.shape)
        for start in range(0, len(idx), 100000):
            transformed, missing = transform(x[idx[start:start+100000]], state)
            xx[start:start+len(transformed)] = transformed
            mm[start:start+len(transformed)] = missing
        xx.flush(); mm.flush()
        yy = np.full(len(idx), -1, dtype=np.int64) if part == 'test_unknown' else np.asarray([mapping[int(v)] for v in y[idx]], dtype=np.int64)
        np.save(output / f'{part}.y.npy', yy)
        np.save(output / f'{part}.indices.npy', idx)
        print(f'{holdout} {part}: {len(idx):,}', flush=True)
    (output / 'transform.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
    identity = {'holdout': holdout, 'known_classes': known, 'benign_id': known.index('Benign'),
                'source_revision': meta['source_revision'], 'prepared_metadata': str(prepared / 'metadata.json'),
                'counts': {k: len(v) for k, v in indices.items()}, 'max_train_records': max_train,
                'selected_index_sha256': {
                    k: hashlib.sha256(np.asarray(v, dtype='<i8').tobytes()).hexdigest()
                    for k, v in indices.items()
                },
                'max_eval_per_family': max_eval_per_family, 'sampling_seed': 1207,
                'train_pool_sampling': 'family-balanced cap retaining rare families; identical for all methods/budgets',
                'split_protocol': meta['split_protocol'],
                'unknown_pool': 'reserved-family test-hash partition only; all other reserved-family rows unused',
                'subset_for_testing_only': meta['subset_for_testing_only']}
    identity['cache_fingerprint'] = hashlib.sha256((json.dumps(identity, sort_keys=True) + json.dumps(state, sort_keys=True)).encode()).hexdigest()
    (output / 'metadata.json').write_text(json.dumps(identity, indent=2), encoding='utf-8')
    (output / '_SUCCESS').write_text('cached\n', encoding='utf-8')
    return identity


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--holdout', required=True)
    parser.add_argument('--max-train', type=int, default=2000000)
    parser.add_argument('--max-eval-per-family', type=int, default=0, help='0 means all; nonzero is a declared pilot cap')
    args = parser.parse_args()
    cache_holdout(args.prepared, args.output, args.holdout, args.max_train, args.max_eval_per_family)
