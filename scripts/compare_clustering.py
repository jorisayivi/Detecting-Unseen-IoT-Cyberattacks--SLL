"""Compare HDBSCAN with k-means, Gaussian mixture and Ward on the same alerts (CPU).

Run after cluster_alerts.py. Reuses its projected points and primary HDBSCAN
groups. Alternative groupings and the method-agreement matrix are computed and
saved before evaluation_truth.npz is opened. HDBSCAN remains the predeclared
primary method; the others are robustness comparisons.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from iotids.clustering_compare import (agreement_matrix, hdbscan_noise_destination, run_methods)
from iotids.discovery import NOISE, evaluate_grouping, review_order, simulate_review

PROTOCOL_FR = {'native': 'bruit natif', 'same_points': 'mêmes points que HDBSCAN',
               'full': 'tout assigné (pas de bruit)', 'matched_noise': 'même taux de bruit'}


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def run(export_dir, groups_dir, output, budgets=(5, 20, 50), seed=2027, plot=True):
    export_dir, groups_dir, output = Path(export_dir), Path(groups_dir), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((export_dir/'manifest.json').read_text(encoding='utf-8'))
    assignments = np.load(groups_dir/'assignments.npz')
    alerts = np.load(export_dir/'discovery_alerts.npz')
    if not np.array_equal(assignments['record_id'], alerts['record_id']):
        raise ValueError('Group assignments do not match the exported alerts')
    points, hdb = assignments['projected'].astype(np.float64), assignments['group']
    scores = alerts['novelty_score'].astype(np.float64)

    # ---- label-free --------------------------------------------------------------
    methods, info = run_methods(points, hdb, seed)
    names, matrix, pairs = agreement_matrix(methods)
    noise_destination = hdbscan_noise_destination(methods, hdb)
    np.savez_compressed(output/'method_assignments.npz', record_id=alerts['record_id'],
                        **{name: m['labels'] for name, m in methods.items()})
    dump(output/'agreement.json', dict(info=info, methods={n: dict(k=m['k'], noise_protocol=m['noise_protocol'],
                                                                   k_rule=m['k_rule'],
                                                                   noise_fraction=float(np.mean(m['labels'] == NOISE)))
                                                          for n, m in methods.items()},
                                        pairwise=pairs, hdbscan_noise_destination=noise_destination))

    # ---- evaluation (labels revealed last) -----------------------------------------
    truth = np.load(export_dir/'evaluation_truth.npz')
    family, subtype, heldout = truth['family'], truth['subtype'], truth['heldout'].astype(bool)
    rows = {}
    for name, m in methods.items():
        g = evaluate_grouping(m['labels'], family, subtype, heldout)
        order = review_order(m['labels'], points, scores, max(budgets))
        r = simulate_review(order, m['labels'], family, subtype, heldout, budgets)
        rows[name] = dict(k=m['k'], k_rule=m['k_rule'], noise_protocol=m['noise_protocol'],
                          noise_fraction=g.get('noise_fraction'), heldout_capture=g.get('heldout_capture'),
                          heldout_group_contamination=g.get('heldout_group_contamination'),
                          weighted_family_purity=g.get('weighted_family_purity'),
                          subtype_ari=g.get('subtype_ari'), family_nmi=g.get('family_nmi'),
                          review=r, agreement_with_hdbscan=pairs.get(f'hdbscan vs {name}'))
    dump(output/'comparison.json', dict(
        note='HDBSCAN is primary and predeclared; other methods are robustness comparisons.',
        synthetic=bool(manifest.get('SYNTHETIC')), holdout=manifest['holdout'], methods=rows))
    write_markdown(output, rows, names, matrix, noise_destination, info, bool(manifest.get('SYNTHETIC')), budgets)
    if plot:
        make_plots(output, rows, names, matrix, bool(manifest.get('SYNTHETIC')))
    return rows


def _pct(v):
    return '—' if v is None else f'{v:.0%}'


def _num(v):
    return '—' if v is None else f'{v:.2f}'


def write_markdown(output, rows, names, matrix, noise_destination, info, synthetic, budgets):
    b = str(sorted(budgets)[1] if len(budgets) > 1 else budgets[0])
    lines = ['# Comparaison des méthodes de clustering' + (' — DÉMO SYNTHÉTIQUE' if synthetic else ''), '']
    if synthetic:
        lines += ['> Données fabriquées : les chiffres montrent le format, pas des résultats.', '']
    lines += [f"HDBSCAN trouve **k = {info['k_hdbscan']}** groupes et laisse **{info['hdbscan_noise_fraction']:.0%}** des alertes en bruit. "
              'HDBSCAN reste la méthode principale ; les autres servent de comparaison.', '',
              '## 1. Accord avec HDBSCAN (sans labels)', '',
              '| Méthode | k | Choix de k | Bruit | ARI vs HDBSCAN | Alertes comparées |',
              '|---|---:|---|---|---:|---:|']
    for name, r in rows.items():
        a = r['agreement_with_hdbscan'] or {}
        ari = '1.00 (référence)' if name == 'hdbscan' else _num(a.get('ari'))
        shared = '—' if name == 'hdbscan' else _pct(a.get('shared_alerts'))
        lines.append(f"| {name} | {r['k']} | {r['k_rule']} | {PROTOCOL_FR[r['noise_protocol']]} | {ari} | {shared} |")
    if noise_destination:
        lines += ['', '## 2. Où vont les alertes que HDBSCAN laisse en bruit ?', '',
                  '| Méthode (tout assigné) | Groupes qui reçoivent du bruit | Part du bruit dans le groupe le plus « pollué » |',
                  '|---|---:|---:|']
        for name, d in noise_destination.items():
            lines.append(f"| {name} | {d['groups_receiving_noise']} | {d['largest_share_of_noise']:.0%} |")
    lines += ['', f'## 3. Résultats après révélation des labels (relecture : budget {b})', '',
              '| Méthode | Bruit | Recon capturé | Contamination | Pureté famille | ARI sous-type | Recon expliqué @' + b + ' |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name, r in rows.items():
        rv = r['review'][b]
        lines.append(f"| {name} | {_pct(r['noise_fraction'])} | {_pct(r['heldout_capture'])} | {_pct(r['heldout_group_contamination'])} | "
                     f"{_pct(r['weighted_family_purity'])} | {_num(r['subtype_ari'])} | {_pct(rv['heldout_alerts_explained'])} |")
    lines += ['', '## Figures', '', '- `agreement_matrix.png` : accord (ARI) entre chaque paire de méthodes, sans labels.',
              '- `method_metrics.png` : métriques par méthode, après révélation des labels.']
    (output/'COMPARISON.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def make_plots(output, rows, names, matrix, synthetic):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    prefix = 'SYNTHETIC DEMO - ' if synthetic else ''
    fig, ax = plt.subplots(figsize=(9, 7.5))
    image = ax.imshow(np.nan_to_num(matrix, nan=0), vmin=0, vmax=1, cmap='viridis')
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8); ax.set_yticklabels(names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center', fontsize=7,
                        color='white' if matrix[i, j] < .6 else 'black')
    fig.colorbar(image, ax=ax, label='ARI on alerts grouped by both methods')
    ax.set_title(f'{prefix}Agreement between clustering methods\n(ARI, no labels used)', pad=12)
    fig.tight_layout(); fig.savefig(output/'agreement_matrix.png', dpi=160); plt.close(fig)

    metrics = [('heldout_capture', 'Held-out captured'), ('weighted_family_purity', 'Family purity'),
               ('subtype_ari', 'Subtype ARI'), ('noise_fraction', 'Noise fraction')]
    fig, ax = plt.subplots(figsize=(12, 5))
    width = .8 / len(metrics)
    x = np.arange(len(rows))
    for i, (key, label) in enumerate(metrics):
        values = [rows[n][key] if rows[n][key] is not None else 0 for n in rows]
        ax.bar(x + i * width - .4 + width / 2, values, width, label=label)
    ax.set_xticks(x); ax.set_xticklabels(list(rows), rotation=35, ha='right', fontsize=8)
    ax.set_ylim(0, 1.05); ax.legend(fontsize=8, ncol=4, loc='lower center', bbox_to_anchor=(.5, 1.0), frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title(f'{prefix}Clustering methods after labels are revealed', pad=28)
    fig.tight_layout(); fig.savefig(output/'method_metrics.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--export', type=Path, required=True)
    parser.add_argument('--groups', type=Path, required=True, help='output directory of cluster_alerts.py')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()
    run(args.export, args.groups, args.output, plot=not args.no_plot)
    print((args.output/'COMPARISON.md').read_text(encoding='utf-8'))
