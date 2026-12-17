"""Plot only the verified preliminary Recon results; no estimated missing seeds."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def build(evidence, output):
    record = json.loads(Path(evidence).read_text())
    fits = [f for f in record['fits'] if f['pipeline']['method'] != 'isolation_forest']
    assert len(fits) == 9
    assert {(f['pipeline']['holdout'], f['pipeline']['seed']) for f in fits} == {('Recon', 17)}
    methods = [('supervised_mlp', 'Supervised MLP', '#66768a'),
               ('independent_mask', 'Random masks', '#da9634'),
               ('grouped_mask', 'Traffic group masks', '#16887f')]
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 8.3), layout='constrained')
    for method, label, color in methods:
        group = sorted((f for f in fits if f['pipeline']['method'] == method), key=lambda f:f['label_fraction'])
        x = np.array([f['label_fraction']*100 for f in group])
        for axis, metric in [(axes[0, 0], 'unknown_auroc'),
                             (axes[0, 1], 'unknown_recall_at_benign_calibration_threshold')]:
            y = [f['detectors']['prototype_1'][metric] for f in group]
            axis.plot(x, y, marker='o', color=color, label=label)
    axes[0, 0].set(title='A. Overall novelty ranking improves', ylabel='AUROC: unknown vs all known traffic', ylim=(.45, 1))
    axes[0, 1].set(title='B. Strict-threshold recall remains low', ylabel='Unknown attacks rejected as unfamiliar', ylim=(0, .25))
    for axis in axes[0]:
        axis.set(xscale='log', xticks=[1, 10, 100], xticklabels=['1%', '10%', '100%'],
                 xlabel='Labeled share of the capped training pool')
        axis.grid(alpha=.2)
    axes[0, 0].legend(loc='lower left', frameon=False)
    detectors = ['prototype_1', 'prototype_3', 'softmax', 'energy']
    detector_labels = ['1 prototype', '3 prototypes', 'Softmax', 'Energy']
    x = np.arange(4)
    for j, (method, label, color) in enumerate(methods):
        fit = next(f for f in fits if f['pipeline']['method'] == method and f['label_fraction'] == .1)
        values = [fit['detectors'][d]['unknown_auroc'] for d in detectors]
        axes[1, 0].bar(x+(j-1)*.24, values, width=.23, color=color, label=label)
        for d, offset in [('benign_rejection_fpr', -.12), ('benign_total_alert_fpr', .12)]:
            value = fit['detectors']['prototype_1'][d]
            axes[1, 1].bar(j+offset, value, width=.23, color=color,
                          alpha=.45 if d == 'benign_rejection_fpr' else 1,
                          hatch='//' if d == 'benign_rejection_fpr' else None)
            axes[1, 1].text(j+offset, value+.006, f'{value:.1%}', ha='center', fontsize=8)
    axes[1, 0].set(title='C. Detector controls: 10% labels', ylabel='AUROC', ylim=(0, 1),
                   xticks=x, xticklabels=detector_labels)
    axes[1, 1].set(title='D. A calibrated rejector does not fix classifier alerts',
                   ylabel='Share of benign test records', ylim=(0, .32),
                   xticks=[0, 1, 2], xticklabels=['Supervised', 'Random masks', 'Group masks'])
    axes[1, 1].plot([], [], color='#777777', alpha=.45, lw=7, label='Novelty rejection (hatched)')
    axes[1, 1].plot([], [], color='#777777', lw=7, label='Any attack/unknown alert')
    axes[1, 1].legend(frameon=False, fontsize=8, loc='upper left')
    for axis in axes.flat:
        axis.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Preliminary real-data evidence: Recon held out, neural seed 17\n'
                 'Nine fits; one-prototype primary detector. No missing seeds estimated.', fontsize=14)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ('pdf', 'png'):
        fig.savefig(output/f'first_recon_analysis.{suffix}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=ROOT/'docs/evidence/first_recon.json')
    parser.add_argument('--output', type=Path, default=ROOT/'docs/evidence/figures')
    args = parser.parse_args()
    build(args.evidence, args.output)
