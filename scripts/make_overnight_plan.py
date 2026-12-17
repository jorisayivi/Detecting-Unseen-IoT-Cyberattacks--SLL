"""Create independent GPU pipelines, each reusing its own pretraining checkpoint."""
import argparse
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    study = json.loads((ROOT / 'configs/study.json').read_text())
    gpu, cpu = [], []
    for holdout in study['held_out_families']:
        for seed in study['seeds']:
            for method in ['independent_mask', 'grouped_mask']:
                gpu.append(dict(id=f'{holdout}_{method}_s{seed}_m30', holdout=holdout,
                    method=method, seed=seed, mask_fraction=.3, label_fractions=study['label_fractions'], study='main'))
            for fraction in study['label_fractions']:
                gpu.append(dict(id=f'{holdout}_supervised_mlp_s{seed}_b{int(fraction*100):03}', holdout=holdout,
                    method='supervised_mlp', seed=seed, mask_fraction=.3, label_fractions=[fraction], study='main'))
            cpu.append(dict(id=f'{holdout}_isolation_forest_s{seed}', holdout=holdout,
                            seed=seed, method='isolation_forest', study='main'))
    for seed in study['seeds']:
        for method in ['independent_mask', 'grouped_mask']:
            for fraction in [.15, .5]:
                gpu.append(dict(id=f'Recon_{method}_s{seed}_m{int(fraction*100)}', holdout='Recon',
                    method=method, seed=seed, mask_fraction=fraction, label_fractions=[.1], study='mask_rate'))
        gpu.append(dict(id=f'Recon_shuffled_groups_s{seed}_m30', holdout='Recon',
            method='shuffled_groups', seed=seed, mask_fraction=.3, label_fractions=[.1], study='group_semantics'))
    assert len(gpu) == 60 and len(cpu) == 9
    return {'gpu': gpu, 'cpu': cpu, 'accounting': {
        'gpu_pipelines': len(gpu), 'cpu_fits': len(cpu),
        'pretraining_checkpoints': sum(x['method'] != 'supervised_mlp' for x in gpu),
        'neural_fits': sum(len(x['label_fractions']) for x in gpu),
        'studies': dict(Counter(x['study'] for x in gpu)),
        'note': 'Single/three prototypes, softmax and energy reuse each fit; no test-based selection.'}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'configs/overnight_plan.json')
    args = parser.parse_args()
    plan = build()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2), encoding='utf-8')
    print(json.dumps(plan['accounting'], indent=2))
