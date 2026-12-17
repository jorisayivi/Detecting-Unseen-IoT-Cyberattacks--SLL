"""Train-only preprocessing and reproducible selections."""
from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np


def stratified_cap(labels, limit, seed):
    """Water-fill a class cap, retaining rare classes before sampling large ones."""
    labels = np.asarray(labels)
    if limit is None or limit <= 0 or len(labels) <= limit:
        return np.arange(len(labels))
    classes, counts = np.unique(labels, return_counts=True)
    if limit < len(classes):
        raise ValueError('Record cap cannot be smaller than the number of classes')
    quotas = np.zeros(len(classes), dtype=int)
    remaining = int(limit)
    while remaining:
        active = np.flatnonzero(quotas < counts)
        amount = max(1, remaining // len(active))
        for k in active:
            take = min(amount, int(counts[k] - quotas[k]), remaining)
            quotas[k] += take
            remaining -= take
            if not remaining:
                break
    rng = np.random.default_rng(seed)
    result = [rng.choice(np.flatnonzero(labels == c), size=int(n), replace=False)
              for c, n in zip(classes, quotas)]
    return np.sort(np.concatenate(result))


def labeled_subset(labels, fraction, seed):
    """Class-stratified nested subsets, generated identically for every method."""
    if not 0 < fraction <= 1:
        raise ValueError('fraction must be in (0, 1]')
    rng = np.random.default_rng(seed)
    selected = []
    for label in np.unique(labels):
        order = rng.permutation(np.flatnonzero(labels == label))
        selected.append(order[:max(1, int(np.ceil(len(order) * fraction)))])
    return np.sort(np.concatenate(selected))


def fit_transform_state(x, features, groups):
    """Fit semantics, imputations and scaling on eligible training records only."""
    x = np.asarray(x, dtype=np.float64)
    if not len(x):
        raise ValueError('Cannot fit preprocessing without known training records')
    bounded_names = {n for n in features if n.endswith('_flag_number')}
    bounded_names |= set(groups.get('protocol_indicators', [])) - {'Protocol Type'}
    state = {'features': list(features), 'groups': groups, 'continuous': [], 'bounded': [],
             'categorical': {}, 'median': [0.] * len(features), 'mean': [0.] * len(features),
             'scale': [1.] * len(features), 'constant_training_features': [],
             'continuous_transform': 'signed_log1p_then_standardize; fixed z clip [-20,20]',
             'fit_records': len(x), 'fit_population': 'eligible known training pool only'}
    for j, name in enumerate(features):
        column = x[:, j]
        observed = column[np.isfinite(column)]
        if name == 'Protocol Type' and len(observed):
            values = np.unique(observed)
            if len(values) <= 256 and np.all(values == np.round(values)):
                state['categorical'][str(j)] = values.tolist()
                continue
        if name in bounded_names and len(observed) and observed.min() >= 0 and observed.max() <= 1:
            state['bounded'].append(j)
            state['median'][j] = float(np.median(observed))
            continue
        state['continuous'].append(j)
        transformed = np.sign(column) * np.log1p(np.abs(column))
        transformed[~np.isfinite(transformed)] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            median = np.nanmedian(transformed)
        median = float(median) if np.isfinite(median) else 0.
        filled = np.nan_to_num(transformed, nan=median)
        state['median'][j] = median
        state['mean'][j] = float(filled.mean())
        std = float(filled.std())
        if std < 1e-8:
            state['constant_training_features'].append(name)
        state['scale'][j] = max(std, 1e-8)
    return state


def transform(x, state):
    x = np.asarray(x, dtype=np.float64)
    missing = ~np.isfinite(x)
    out = np.zeros(x.shape, dtype=np.float32)
    for j in state['continuous']:
        column = x[:, j]
        column = np.sign(column) * np.log1p(np.abs(column))
        column = np.where(np.isfinite(column), column, state['median'][j])
        out[:, j] = np.clip((column - state['mean'][j]) / state['scale'][j], -20, 20)
    for j in state['bounded']:
        out[:, j] = np.clip(np.where(missing[:, j], state['median'][j], x[:, j]), 0, 1)
    for key, values in state['categorical'].items():
        j = int(key)
        vocabulary = np.asarray(values)
        positions = np.searchsorted(vocabulary, x[:, j])
        clipped = np.minimum(positions, len(vocabulary) - 1)
        valid = (~missing[:, j]) & (positions < len(vocabulary)) & (vocabulary[clipped] == x[:, j])
        # Zero is an unknown/missing category, fitted without seeing test protocols.
        out[:, j] = np.where(valid, positions + 1, 0)
    return out, missing


def read_cache(directory, part):
    directory = Path(directory)
    return (np.load(directory / f'{part}.x.npy', mmap_mode='r'),
            np.load(directory / f'{part}.missing.npy', mmap_mode='r'),
            np.load(directory / f'{part}.y.npy', mmap_mode='r'))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))
