"""Audit actual CSV headers/types with explicitly bounded per-file sampling."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rows-per-file', type=int, default=2000)
    parser.add_argument('--spec', type=Path, default=ROOT / 'configs' / 'dataset_spec.json')
    args = parser.parse_args()
    if args.rows_per_file < 1:
        parser.error('rows-per-file must be positive')
    spec = json.loads(args.spec.read_text(encoding='utf-8'))
    paths = sorted(args.data.rglob('*.csv'))
    if not paths:
        raise SystemExit('No CSV files found')
    expected_features = {name for group in spec['feature_groups'].values() for name in group}
    files, errors = [], []
    family_counts = Counter()
    for path in paths:
        relative = path.relative_to(args.data)
        folder = relative.parts[0]
        family = spec['folder_to_family'].get(folder)
        if family is None:
            errors.append({'path': str(relative), 'error': 'Unknown label folder; do not guess a family.'})
            continue
        try:
            frame = pd.read_csv(path, nrows=args.rows_per_file, low_memory=False)
            retained = [x for x in frame.columns if x not in spec['excluded_columns_if_present']]
            numeric = frame[retained].apply(pd.to_numeric, errors='raise')
            missing_features = sorted(expected_features - set(retained))
            extra_features = sorted(set(retained) - expected_features)
            if missing_features or extra_features:
                raise ValueError(f'Schema mismatch: missing={missing_features}, extra={extra_features}')
            values = numeric.to_numpy(dtype=np.float64)
            fractions = []
            for column in numeric:
                observed = numeric[column].dropna().to_numpy()
                observed = observed[np.isfinite(observed)]
                if len(observed) and np.any((observed > 0) & (observed < 1)):
                    fractions.append(column)
            files.append({'path': str(relative), 'family': family, 'attack_folder': folder,
                          'rows_examined': len(frame), 'columns': list(frame.columns),
                          'retained_feature_count': len(retained), 'missing_values': int(np.isnan(values).sum()),
                          'infinite_values': int(np.isinf(values).sum()),
                          'columns_with_values_between_zero_and_one': fractions})
            family_counts[family] += len(frame)
        except Exception as error:
            errors.append({'path': str(relative), 'error': str(error)})
    result = {'scope': f'First at most {args.rows_per_file} rows per file, not a random sample or full count',
              'files_found': len(paths), 'files_audited': len(files),
              'sampled_rows_by_family_not_population_counts': dict(family_counts),
              'errors': errors, 'files': files,
              'provenance_note': 'Directory/file names are source metadata, not proof of independent sessions.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'files'}, indent=2))
    if errors:
        raise SystemExit('Data audit found errors; inspect the JSON before preprocessing.')


if __name__ == '__main__':
    main()
