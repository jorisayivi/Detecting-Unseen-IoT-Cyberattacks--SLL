"""Evaluate analyst-feedback prototype adaptation on frozen checkpoint outputs.

Usage with an exported discovery directory:
  python scripts/adapt_feedback.py --discovery-dir runs/discovery/Recon_s17_b010 --output runs/adaptation/Recon
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iotids.adaptation import (
    AdaptivePrototypeDetector,
    AnalystFeedbackOracle,
    export_discovery_and_future_buffers,
    run_adaptation_budgets,
    run_discovery_handoff_suite,
)


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def _load_selected_ids(path):
    if path.suffix == '.json':
        payload = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(payload, dict):
            for key in ('selected_record_ids', 'representative_ids', 'record_ids'):
                if key in payload:
                    return [int(x) for x in payload[key]]
            raise ValueError(f'No known ID key found in {path}')
        return [int(x) for x in payload]
    if path.suffix == '.npy':
        return [int(x) for x in np.load(path)]
    if path.suffix == '.npz':
        return [int(x) for x in np.load(path)['record_id']]
    raise ValueError(f'Unsupported selected-ids format: {path}')


def _summary_rows(suite):
    rows = []
    for variant, budgets in suite['variants'].items():
        for r in budgets:
            rows.append({
                'variant': variant,
                'budget': r['budget'],
                'heldout_reviewed': r['reviewed_unfamiliar_records'],
                'prototypes_added': r['added_prototypes'],
                'heldout_recall': round(r['new_family_recognition_recall'], 4),
                'still_unknown': round(r['heldout_still_unknown_after'], 4),
                'called_known': round(r['heldout_called_known_after'], 4),
                'old_f1_delta': round(r['old_known_macro_f1_change'], 4),
                'known_taken_rate': round(r['known_records_taken_by_new_class_rate'], 5),
                'benign_alert_rate': round(r['benign_fpr_after'], 4),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--discovery-dir', type=Path, default=None, help='directory containing discovery export/ and groups/')
    parser.add_argument('--run-dir', type=Path, default=None, help='frozen checkpoint directory (e.g. b010)')
    parser.add_argument('--cache-dir', type=Path, default=None, help='optional holdout cache to export buffers')
    parser.add_argument('--alerts', type=Path, default=None)
    parser.add_argument('--future-query', type=Path, default=None)
    parser.add_argument('--truth', type=Path, default=None)
    parser.add_argument('--selected-ids', type=Path, default=None)
    parser.add_argument('--budgets', type=int, nargs='+', default=[0, 5, 20, 50])
    parser.add_argument('--baseline-seed', type=int, default=2027)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.discovery_dir is not None:
        suite = run_discovery_handoff_suite(args.discovery_dir, budgets=args.budgets, baseline_seed=args.baseline_seed)
        out_path = args.output / 'adaptation_results.json'
        summary = _summary_rows(suite)
        dump(out_path, suite)
        dump(args.output / 'adaptation_summary.json', summary)
        print(json.dumps({'output': str(out_path), 'holdout': suite['holdout'], 'summary': summary}, indent=2))
        return

    if args.run_dir is None or args.selected_ids is None:
        raise ValueError('Provide --discovery-dir or (--run-dir and --selected-ids)')
    if args.cache_dir is not None:
        buf_dir = args.output / 'buffers'
        export_discovery_and_future_buffers(args.run_dir, args.cache_dir, buf_dir, device=args.device)
        alerts_path, future_path, truth_path = buf_dir / 'discovery_alerts.npz', buf_dir / 'future_query.npz', buf_dir / 'evaluation_truth.npz'
    else:
        if not (args.alerts and args.future_query and args.truth):
            raise ValueError('Provide --cache-dir or all of --alerts, --future-query and --truth')
        alerts_path, future_path, truth_path = args.alerts, args.future_query, args.truth

    alerts = np.load(alerts_path, allow_pickle=False)
    future = np.load(future_path, allow_pickle=False)
    truth = np.load(truth_path, allow_pickle=False)
    family_key = 'family' if 'family' in truth.files else 'true_family'
    truth_map = {int(rid): str(fam) for rid, fam in zip(truth['record_id'], truth[family_key])}
    future_ids = np.asarray(future['record_id'], dtype=np.int64)

    results = run_adaptation_budgets(
        AdaptivePrototypeDetector.from_run_dir(args.run_dir),
        alerts['record_id'],
        alerts['z'],
        future_ids,
        future['z'],
        [truth_map[int(rid)] for rid in future_ids],
        AnalystFeedbackOracle.from_npz(truth_path, allowed_discovery_ids=alerts['record_id']),
        _load_selected_ids(args.selected_ids),
        budgets=args.budgets,
    )
    out_path = args.output / 'adaptation_metrics.json'
    dump(out_path, {'budgets': results})
    print(json.dumps({'output': str(out_path), 'budgets': results}, indent=2))


if __name__ == '__main__':
    main()
