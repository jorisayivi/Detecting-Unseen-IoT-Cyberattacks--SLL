"""Expand main-study stage dependencies; make_overnight_plan.py includes ablations."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def expand(study):
    stages = []
    for holdout, seed in itertools.product(study['held_out_families'], study['seeds']):
        for method in study['pretraining_methods']:
            stages.append({'id': f'pretrain__{holdout}__{method}__s{seed}', 'stage': 'pretrain',
                           'holdout': holdout, 'method': method, 'seed': seed, 'depends_on': []})
        for method, fraction in itertools.product(study['neural_methods'], study['label_fractions']):
            dependencies = [f'pretrain__{holdout}__{method}__s{seed}'] if method in study['pretraining_methods'] else []
            stages.append({'id': f'fit__{holdout}__{method}__l{fraction:g}__s{seed}', 'stage': 'fit',
                           'holdout': holdout, 'method': method, 'label_fraction': fraction,
                           'seed': seed, 'depends_on': dependencies})
        for method in study['non_neural_methods']:
            stages.append({'id': f'baseline__{holdout}__{method}__s{seed}', 'stage': 'baseline',
                           'holdout': holdout, 'method': method, 'seed': seed, 'depends_on': [],
                           'label_fraction': None, 'note': 'Fit once; independent of neural label budget'})
    return stages


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'configs' / 'experiment_stages.json')
    args = parser.parse_args()
    study = json.loads((ROOT / 'configs' / 'study.json').read_text(encoding='utf-8'))
    stages = expand(study)
    ids = {x['id'] for x in stages}
    assert len(ids) == len(stages)
    by_id = {x['id']: x for x in stages}
    for stage in stages:
        for dependency in stage['depends_on']:
            parent = by_id[dependency]
            assert (parent['holdout'], parent['seed']) == (stage['holdout'], stage['seed'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stages, indent=2), encoding='utf-8')
    print(json.dumps({'stage_count': len(stages), 'by_stage': dict(Counter(x['stage'] for x in stages)),
                      'output': str(args.output)}, indent=2))
