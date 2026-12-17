"""Stream CSV ingestion, global feature-hash deduplication and fixed partitions.

This provides a feature-hash-disjoint fallback, NOT independent-capture evaluation.
No scaler, imputation statistic or representation is fitted at this stage.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def line_capacity(path):
    lines, last = 0, b''
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            lines += block.count(b'\n')
            last = block[-1:]
    return max(0, lines + (last != b'\n') - 1)


def hashes(x):
    x = np.ascontiguousarray(x, dtype='<f8')
    x[~np.isfinite(x)] = np.nan
    x[x == 0] = 0.  # Canonicalize negative zero.
    out = np.empty(len(x), dtype='V16')
    for i, row in enumerate(x):
        out[i] = np.void(hashlib.blake2b(row.tobytes(), digest_size=16, person=b'iotids-v1').digest())
    return out


def prepare(data, output, spec_path, manifest_path, allow_subset=False, chunk_rows=100000):
    started = time.perf_counter()
    data, output = Path(data), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Prepared output must be empty; use a fresh directory to preserve earlier artifacts')
    spec = json.loads(Path(spec_path).read_text(encoding='utf-8'))
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    paths = sorted(data.rglob('*.csv'))
    if not paths:
        raise ValueError('No source CSVs found')
    actual = {p.relative_to(data).as_posix() for p in paths}
    expected = {x['relative_path'] for x in manifest['files']}
    if not allow_subset:
        if actual != expected:
            raise ValueError(f'Incomplete/unexpected source corpus: {len(expected-actual)} missing, {len(actual-expected)} extra')
        receipt = json.loads((data / 'download_receipt.json').read_text(encoding='utf-8'))
        if receipt['revision'] != manifest['revision'] or receipt['failures'] or len(receipt['verified_files']) != len(expected):
            raise ValueError('Download receipt is incomplete or has a different revision')
    header = list(pd.read_csv(paths[0], nrows=0).columns)
    features = [n for n in header if n not in spec['excluded_columns_if_present']]
    grouped = [n for g in spec['feature_groups'].values() for n in g]
    if len(grouped) != len(set(grouped)) or set(features) != set(grouped):
        raise ValueError('Source features and disjoint masking groups disagree')
    names = sorted(set(spec['folder_to_family'].values()))
    attacks = sorted(spec['folder_to_family'])
    print(f'Checking row capacity across {len(paths)} source files...', flush=True)
    capacity = sum(line_capacity(path) for path in paths)
    print(f'Allocated capacity: {capacity:,} rows; beginning full numeric audit and hashing.', flush=True)
    if not capacity:
        raise ValueError('Source corpus has no data rows')
    output.mkdir(parents=True, exist_ok=True)
    scratch = {
        'x': np.lib.format.open_memmap(output / '_ingest_x.npy', mode='w+', dtype=np.float64, shape=(capacity, len(features))),
        'hash': np.lib.format.open_memmap(output / '_ingest_hash.npy', mode='w+', dtype='V16', shape=(capacity,)),
        'family': np.lib.format.open_memmap(output / '_ingest_family.npy', mode='w+', dtype=np.int16, shape=(capacity,)),
        'attack': np.lib.format.open_memmap(output / '_ingest_attack.npy', mode='w+', dtype=np.int16, shape=(capacity,)),
        'file': np.lib.format.open_memmap(output / '_ingest_file.npy', mode='w+', dtype=np.int16, shape=(capacity,)),
        'row': np.lib.format.open_memmap(output / '_ingest_row.npy', mode='w+', dtype=np.int64, shape=(capacity,)),
    }
    offset, file_records, counts = 0, [], Counter()
    for file_id, path in enumerate(paths):
        relative = path.relative_to(data)
        folder = relative.parts[0]
        family = spec['folder_to_family'][folder]
        file_start = offset
        missing_values = 0
        for frame in pd.read_csv(path, chunksize=chunk_rows, low_memory=False):
            if list(frame.columns) != header:
                raise ValueError(f'Unexpected schema/order in {relative}')
            x = np.ascontiguousarray(frame[features].apply(pd.to_numeric, errors='raise').to_numpy(dtype=np.float64))
            missing_values += int((~np.isfinite(x)).sum())
            x[~np.isfinite(x)] = np.nan
            stop = offset + len(x)
            if stop > capacity:
                raise ValueError('CSV row count exceeded preallocated capacity')
            scratch['x'][offset:stop] = x
            scratch['hash'][offset:stop] = hashes(x)
            scratch['family'][offset:stop] = names.index(family)
            scratch['attack'][offset:stop] = attacks.index(folder)
            scratch['file'][offset:stop] = file_id
            scratch['row'][offset:stop] = np.arange(offset-file_start, stop-file_start)
            offset = stop
        count = offset - file_start
        counts[family] += count
        file_records.append({'id': file_id, 'source': relative.as_posix(), 'attack': folder,
                             'family': family, 'rows': count, 'nonfinite_values': missing_values})
        print(f'Ingested {file_id+1}/{len(paths)}: {relative}, {count:,} rows', flush=True)
    for item in scratch.values():
        item.flush()
    print(f'Global deduplication of {offset:,} rows...', flush=True)
    unique, first, inverse, multiplicity = np.unique(scratch['hash'][:offset], return_index=True,
                                                    return_inverse=True, return_counts=True)
    fmin = np.full(len(unique), 32767, dtype=np.int16)
    fmax = np.full(len(unique), -1, dtype=np.int16)
    amin = np.full(len(unique), 32767, dtype=np.int16)
    amax = np.full(len(unique), -1, dtype=np.int16)
    np.minimum.at(fmin, inverse, scratch['family'][:offset])
    np.maximum.at(fmax, inverse, scratch['family'][:offset])
    np.minimum.at(amin, inverse, scratch['attack'][:offset])
    np.maximum.at(amax, inverse, scratch['attack'][:offset])
    good = fmin == fmax
    selected = first[good]
    n = len(selected)
    clean = np.lib.format.open_memmap(output / 'features.npy', mode='w+', dtype=np.float64, shape=(n, len(features)))
    for start in range(0, n, chunk_rows):
        clean[start:start+chunk_rows] = scratch['x'][selected[start:start+chunk_rows]]
    clean.flush()
    np.save(output / 'family.npy', fmin[good])
    # Multiple fine-grained labels within a consistent family remain explicitly ambiguous.
    fine = np.where(amin[good] == amax[good], amin[good], -1).astype(np.int16)
    np.save(output / 'attack.npy', fine)
    np.save(output / 'source_file.npy', np.asarray(scratch['file'][selected]))
    np.save(output / 'source_row.npy', np.asarray(scratch['row'][selected]))
    np.save(output / 'multiplicity.npy', multiplicity[good].astype(np.int64))
    np.save(output / 'hash.npy', unique[good])
    # Feature-hash groups are indivisible. Ratios 60/10/10/20, fixed across model seeds.
    bits = np.ascontiguousarray(unique[good]).view('<u8').reshape(-1, 2)[:, 0] % 10000
    split = np.select([bits < 6000, bits < 7000, bits < 8000], [0, 1, 2], default=3).astype(np.uint8)
    np.save(output / 'split.npy', split)
    retained = {name: int(np.sum(fmin[good] == i)) for i, name in enumerate(names)}
    metadata = {'features': features, 'feature_groups': spec['feature_groups'], 'families': names,
                'attack_folders': attacks, 'source_revision': manifest['revision'], 'files': file_records,
                'source_records': offset, 'source_records_by_family': dict(counts),
                'unique_hash_groups': len(unique), 'cross_family_conflicting_groups_quarantined': int((~good).sum()),
                'cross_family_conflicting_rows_quarantined': int(multiplicity[~good].sum()),
                'retained_unique_records': n, 'retained_unique_records_by_family': retained,
                'ambiguous_fine_types_with_consistent_family': int(np.sum(fine == -1)),
                'split_counts': {name: int(np.sum(split == i)) for i, name in enumerate(['train','dev','cal','test'])},
                'deduplication': '128-bit BLAKE2b of retained float64 features, canonical NaN and signed zero',
                'split_protocol': 'feature-hash-disjoint 60/10/10/20; not capture/chronological independent',
                'evaluation_population': 'one representative per unambiguous-family feature hash; not raw duplicate-weighted traffic',
                'model_statistics_fitted': False, 'seconds': time.perf_counter() - started,
                'subset_for_testing_only': bool(allow_subset)}
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    (output / '_SUCCESS').write_text('prepared\n', encoding='utf-8')
    # Remove only our explicitly named ingestion files, after the final artifacts exist.
    del clean
    for name in list(scratch):
        item = scratch.pop(name)
        item._mmap.close()
        del item
        (output / f'_ingest_{name}.npy').unlink()
    print(json.dumps({k: v for k, v in metadata.items() if k != 'files'}, indent=2), flush=True)
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--spec', type=Path, default=ROOT / 'configs/dataset_spec.json')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'configs/ciciot2023_manifest.json')
    parser.add_argument('--allow-subset', action='store_true', help='Testing fixture only; marks outputs as subset')
    args = parser.parse_args()
    prepare(args.data, args.output, args.spec, args.manifest, args.allow_subset)
