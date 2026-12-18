"""Collect complete extension cases, never silently treat partial runs as final."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

VARIANTS = {'mlp_scratch_contrastive', 'mlp_masked_contrastive', 'transformer_masked_ce',
            'transformer_masked_contrastive', 'original_supervised_mlp', 'original_grouped_mask'}


def collect(inputs, output, expected_cases):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    fits = {}; cases = set(); sources = []; identities = set()
    for path in Path(inputs).rglob('metrics.json'):
        record = json.loads(path.read_text())
        if record.get('study') not in ['extension_v1', 'extension_reference']: continue
        case = (record['holdout'], record['seed'])
        key = (*case, record['variant'])
        if key in fits: raise ValueError('Duplicate extension fit; attach each saved source once')
        if not (path.parent/'_SUCCESS').exists(): raise ValueError('Metrics lack a completed stage marker')
        identity_path = path.parent/'identity.json'
        identity = json.loads(identity_path.read_text())
        if identity['holdout'] != case[0] or identity['seed'] != case[1] or identity['variant'] != record['variant']:
            raise ValueError('Metric and source identity disagree')
        if identity['cache_fingerprint'] != record['cache_fingerprint']:
            raise ValueError('Metric and cache identity disagree')
        identities.add(identity['code_sha256'])
        fits[key] = record; cases.add(case)
        sources.append(dict(file=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            identity_sha256=hashlib.sha256(identity_path.read_bytes()).hexdigest()))
    if len(identities) != 1:
        raise ValueError('Do not aggregate extension fits from different training source versions')
    if len(cases) != expected_cases or len(fits) != expected_cases*6:
        raise ValueError(f'Incomplete extension: {len(cases)} cases and {len(fits)} evaluated variants')
    for case in cases:
        if {v for h,s,v in fits if (h,s)==case} != VARIANTS:
            raise ValueError('A case is missing a required comparison')
    if expected_cases == 9 and cases != {(h,s) for h in ['Recon','Web','Mirai'] for s in [17,29,43]}:
        raise ValueError('The full study must contain all three families and all three seeds')
    rows = []
    for (holdout, seed, variant), record in sorted(fits.items()):
        base = record['detectors']['prototype_1']; cal = record['calibrated_alert']
        rows.append(dict(holdout=holdout, seed=seed, variant=variant,
             unknown_recall=base['unknown_recall_at_benign_calibration_threshold'],
             unknown_auroc=base['unknown_auroc'], unknown_precision=base['unknown_precision'],
             unknown_f1=base['unknown_f1'], known_macro_f1=base['known_macro_f1_before_rejection'],
             benign_novelty_fpr=base['benign_rejection_fpr'], total_benign_alerts_original=base['benign_total_alert_fpr'],
             total_benign_alerts_calibrated=cal['benign_total_alert_fpr'],
             calibrated_unknown_recall=cal['unknown_recall'], calibrated_unknown_f1=cal['unknown_f1'],
             calibrated_heldout_malicious_recall=cal['heldout_binary_malicious_recall'],
             calibrated_known_macro_f1=cal['known_macro_f1']))
    with (output/'all_runs.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows: groups[(row['holdout'],row['variant'])].append(row)
    aggregates = []
    for (holdout, variant), group in sorted(groups.items()):
        numeric = [k for k in group[0] if k not in ['holdout','seed','variant']]
        aggregates.append(dict(holdout=holdout, variant=variant, seeds=[r['seed'] for r in group],
            metrics={k:dict(mean=statistics.mean(r[k] for r in group),
                sample_std=statistics.stdev(r[k] for r in group) if len(group)>1 else None) for k in numeric}))
    summary = dict(cases=len(cases), trained_fits=sum(r['study']=='extension_v1' for r in fits.values()),
                   original_postprocessing_references=sum(r['study']=='extension_reference' for r in fits.values()),
                   expected_cases=expected_cases, complete=True, results=aggregates, source_metrics=sources,
                   note='Sample SD across available seeds; full study requires 9 cases and all seeds 17/29/43.')
    (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps({k:v for k,v in summary.items() if k not in ['results','source_metrics']}), flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--expected-cases', type=int, default=9)
    a = p.parse_args(); collect(a.input, a.output, a.expected_cases)
