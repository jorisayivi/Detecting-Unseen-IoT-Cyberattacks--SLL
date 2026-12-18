"""Rebuild caches with the EXACT saved training transforms and selected rows.

This imports original artifacts for a new experiment; it never resumes old
training with changed code or accepts normalization-roundoff substitutions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iotids.data import transform
from cache_compatibility import fingerprint

PARTS = ('train', 'dev', 'cal', 'test_known', 'test_unknown')
PREPARED_SHA256 = '1bc926d25898dc75205369dda202ef0724da49a08eca5194a45b6568752a63a3'
ORIGINAL_TRAINING_SHA256 = 'e1521d90f1a6d97e73b81c29157654f7f7df6d5cd50247c9f560aa23eb0f0aa5'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def find_prepared(inputs):
    candidates = [p.parent for p in Path(inputs).rglob('platform_manifest.json')
                  if read(p).get('kind') == 'unseen_iot_prepared']
    if len(candidates) != 1:
        raise ValueError('Attach exactly one completed preparation notebook')
    prepared = candidates[0]
    if sha256(prepared/'metadata.json') != PREPARED_SHA256 or not (prepared/'_SUCCESS').exists():
        raise ValueError('Prepared input identity differs from the verified study')
    return prepared


def original_run(inputs, holdout, seed, method='grouped_mask'):
    name = f'{holdout}_{method}_s{seed}' + ('_m30' if method == 'grouped_mask' else '_b010')
    paths = list(Path(inputs).rglob(name))
    paths = [p for p in paths if p.is_dir() and (p/'b010/identity.json').exists()]
    if len(paths) != 1:
        raise ValueError(f'Expected exactly one original run {name}, found {len(paths)}')
    return paths[0]


def original_lineage(run, holdout):
    for parent in [Path(run), *Path(run).parents]:
        lineage = parent/'cache_provenance'/holdout
        if (lineage/'metadata.json').exists():
            return lineage
    raise ValueError('Original cache lineage is missing')


def materialize(prepared, lineage, output, testing=False):
    prepared, lineage, output = map(Path, (prepared, lineage, output))
    metadata, state = read(lineage/'metadata.json'), read(lineage/'transform.json')
    if fingerprint(metadata, state) != metadata['cache_fingerprint']:
        raise ValueError('Original preprocessing fingerprint failed')
    source = read(prepared/'metadata.json')
    if not testing and (source['subset_for_testing_only'] or sha256(prepared/'metadata.json') != PREPARED_SHA256):
        raise ValueError('Study requires the complete verified prepared input')
    if source['features'] != state['features'] or source['source_revision'] != metadata['source_revision']:
        raise ValueError('Prepared schema/revision and original transform disagree')
    if (output/'_SUCCESS').exists():
        if read(output/'metadata.json') != metadata or read(output/'transform.json') != state:
            raise ValueError('Existing cache belongs to another original lineage')
        return metadata
    output.mkdir(parents=True, exist_ok=True)
    x = np.load(prepared/'features.npy', mmap_mode='r')
    family = np.load(prepared/'family.npy', mmap_mode='r')
    split = np.load(prepared/'split.npy', mmap_mode='r')
    unknown = source['families'].index(metadata['holdout'])
    mapping = np.full(len(source['families']), -1, dtype=np.int64)
    for k, name in enumerate(metadata['known_classes']):
        mapping[source['families'].index(name)] = k
    for part in PARTS:
        idx = np.load(lineage/f'{part}.indices.npy')
        digest = hashlib.sha256(np.asarray(idx, dtype='<i8').tobytes()).hexdigest()
        if digest != metadata['selected_index_sha256'][part] or len(idx) != metadata['counts'][part]:
            raise ValueError(f'Original selected rows changed for {part}')
        expected_split = {'train':0, 'dev':1, 'cal':2, 'test_known':3, 'test_unknown':3}[part]
        if len(idx) == 0 or idx.min() < 0 or idx.max() >= len(x) or not np.all(split[idx] == expected_split):
            raise ValueError('Invalid row membership in original split')
        if part == 'test_unknown':
            if not np.all(family[idx] == unknown):
                raise ValueError('Unknown test rows have wrong family')
        elif np.any(family[idx] == unknown):
            raise ValueError('Withheld family leaked into a known partition')
        xx = np.lib.format.open_memmap(output/f'{part}.x.npy', mode='w+', dtype=np.float32,
                                      shape=(len(idx), len(state['features'])))
        mm = np.lib.format.open_memmap(output/f'{part}.missing.npy', mode='w+', dtype=bool, shape=xx.shape)
        for start in range(0, len(idx), 100000):
            values, missing = transform(x[idx[start:start+100000]], state)
            xx[start:start+len(values)] = values
            mm[start:start+len(values)] = missing
        xx.flush(); mm.flush()
        del xx, mm
        np.save(output/f'{part}.y.npy', mapping[family[idx]])
        shutil.copyfile(lineage/f'{part}.indices.npy', output/f'{part}.indices.npy')
        print(f'Restored exact {metadata["holdout"]} {part}: {len(idx):,}', flush=True)
    for name in ['metadata.json', 'transform.json']:
        shutil.copyfile(lineage/name, output/name)
    (output/'_SUCCESS').write_text('exact saved transform and indexed populations\n')
    return metadata


def verify_original(directory, metadata, holdout, seed, stage='pretrain', method='grouped_mask'):
    directory = Path(directory)
    identity = read(directory/'identity.json')
    pipeline = identity['pipeline']
    if (identity['stage'] != stage or pipeline['holdout'] != holdout or pipeline['seed'] != seed
            or pipeline['method'] != method or pipeline['study'] != 'main'
            or identity['code_sha256'] != ORIGINAL_TRAINING_SHA256
            or identity['cache_fingerprint'] != metadata['cache_fingerprint']):
        raise ValueError('Original checkpoint provenance does not match this import')
    expected = read(ROOT/'configs/run_registry.json')['frozen_training_config']
    if identity['config'] != expected or not (directory/'_SUCCESS').exists() or not (directory/'best.pt').exists():
        raise ValueError('Original checkpoint incomplete or training recipe changed')
    if stage == 'fit' and identity.get('label_fraction') != .1:
        raise ValueError('Wrong labeled subset for original reference')
    return dict(path=str(directory/'best.pt'), sha256=sha256(directory/'best.pt'),
                original_identity=identity, import_mode='initialization_only_not_resume')
