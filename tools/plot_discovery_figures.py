"""Report/presentation figures for one alert-discovery run (optional component).

Reads the outputs of export_discovery.py, cluster_alerts.py and compare_clustering.py
for one fit and writes static PNG + PDF figures. Labels are used here only for
evaluation figures, after grouping was done label-blind. Nothing is re-tuned.

  python tools/plot_discovery_figures.py --run-dir artifacts/.../Recon_grouped_mask_s17_m30_b010

Figures (in <run-dir>/figures/):
  1_funnel          held-out records from test set to analyst-confirmed groups
  2_review_curve    share of held-out alerts identified vs number of reviewed alerts
  3_group_composition  true family mix of the largest groups and of the noise
  4_subtype_mixing  where each held-out subtype lands (row-normalized)
  5_novelty_scores  novelty-score distributions: why "most novel first" fails
  6_method_tradeoff capture vs contamination for every clustering method
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iotids.discovery import NOISE, simulate_review  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

# Validated default categorical slots (fixed order) and text/neutral inks.
SLOTS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
TEXT, TEXT2, GRID, NOISE_GREY = '#191919', '#666666', '#e6e6e6', '#bdbdbd'
FAMILY_ORDER = ['DDoS', 'DoS', 'Mirai', 'Benign', 'Spoofing', 'Web', 'BruteForce', 'Recon']

plt.rcParams.update({
    'font.size': 10, 'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2,
    'ytick.color': TEXT2, 'text.color': TEXT, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': False, 'grid.color': GRID, 'grid.linewidth': .8, 'legend.frameon': False,
    'savefig.dpi': 200, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans'})


def family_colors(holdout, families):
    """Held-out family always slot 1 (blue); false-alarm families follow in fixed order."""
    colors, others = {holdout: SLOTS[0]}, [f for f in FAMILY_ORDER if f != holdout]
    others += sorted(set(families) - set(others) - {holdout})
    for i, f in enumerate(others):
        colors[f] = SLOTS[1 + i] if 1 + i < len(SLOTS) else TEXT2
    return colors


def save(fig, out, name):
    for ext in ('png', 'pdf'):
        fig.savefig(out/f'{name}.{ext}')
    plt.close(fig)


def load(run_dir):
    run_dir = Path(run_dir)
    d = dict(
        manifest=json.loads((run_dir/'export/manifest.json').read_text()),
        alerts=np.load(run_dir/'export/discovery_alerts.npz'),
        truth=np.load(run_dir/'export/evaluation_truth.npz'),
        assign=np.load(run_dir/'groups/assignments.npz'),
        evaluation=json.loads((run_dir/'groups/evaluation.json').read_text()),
        review=json.loads((run_dir/'groups/review_list.json').read_text()),
        comparison=json.loads((run_dir/'comparison/comparison.json').read_text()))
    cards = json.loads((run_dir/'groups/groups.json').read_text())['cards']
    d['names'] = {c['group']: c['name'].replace('pattern_', 'P') for c in cards}
    assert np.array_equal(d['truth']['record_id'], d['alerts']['record_id'])
    assert np.array_equal(d['assign']['record_id'], d['alerts']['record_id'])
    return d


def review_curves(d, max_budget=50, seed=2027):
    """Recompute the three review policies exactly as cluster_alerts.py, at every budget."""
    ids, labels = d['alerts']['record_id'], d['assign']['group']
    t = d['truth']
    position = {int(r): i for i, r in enumerate(ids)}
    grouped = np.array([position[r] for r in d['review']['record_ids']])
    scores = d['alerts']['novelty_score'].astype(np.float64)
    rng = np.random.default_rng(seed)
    orders = dict(grouped=(grouped, labels),
                  random=(rng.permutation(len(labels))[:max_budget], np.full(len(labels), NOISE)),
                  top_novelty=(np.argsort(-scores, kind='stable')[:max_budget], np.full(len(labels), NOISE)))
    budgets = list(range(0, max_budget + 1))
    curves = {}
    for name, (order, lab) in orders.items():
        rows = simulate_review(order, lab, t['family'], t['subtype'], t['heldout'].astype(bool), budgets[1:])
        curves[name] = [0.] + [rows[str(b)]['heldout_alerts_explained'] for b in budgets[1:]]
        # Consistency with the saved evaluation (budgets 5/20/50).
        for b, saved in d['evaluation']['review'][name].items():
            if int(b) <= max_budget:
                assert abs(rows[b]['heldout_alerts_explained'] - saved['heldout_alerts_explained']) < 1e-12
    return budgets, curves


def fig_funnel(d, out, holdout):
    m, g = d['manifest'], d['evaluation']['grouping']
    explained20 = d['evaluation']['review']['grouped']['20']['heldout_alerts_explained']
    sample_h = g['heldout_alerts']
    steps = [
        (f'{holdout} records in the discovery half of the test set', m['counts']['test_unknown']['discovery_records']),
        ('raised an "unknown" alert', m['counts']['test_unknown']['discovery_alerts']),
        (f'in the uniform sample of {m["exported_alerts"]:,} alerts', sample_h),
        (f'placed in a {holdout}-majority group', round(g['heldout_capture'] * sample_h)),
        ('identified after the analyst reviews 20 alerts', round(explained20 * sample_h)),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 3.1))
    y = np.arange(len(steps))[::-1]
    base = steps[0][1]
    for yi, (label, n) in zip(y, steps):
        ax.barh(yi, n, height=.56, color=SLOTS[0] if yi < y[2] + 1 else '#9cc3ef', zorder=2)
        ax.text(n + base * .012, yi, f'{n:,}', va='center', fontsize=9.5, color=TEXT, fontweight='bold')
        ax.text(-base * .012, yi, label, va='center', ha='right', fontsize=9.5, color=TEXT)
    rel = [None, steps[1][1]/steps[0][1], None, steps[3][1]/steps[2][1], steps[4][1]/steps[2][1]]
    notes = [None, 'detector recall at its threshold', None, 'of sampled held-out alerts',
             'of sampled held-out alerts']
    for yi, r, note, (_, n) in zip(y, rel, notes, steps):
        if r is not None:
            ax.text(n + base * .012, yi - .3, f'{r:.0%} {note}', va='center', fontsize=8, color=TEXT2)
    ax.set_xlim(0, base * 1.32); ax.set_yticks([]); ax.set_xticks([])
    ax.spines[['left', 'bottom']].set_visible(False)
    ax.set_title(f'{holdout} withheld: from test records to analyst-identified groups', loc='left',
                 fontsize=11, pad=10)
    ax.text(0, -0.95, 'Light bars: before sampling. Dark bars: the 20,000-alert sample that is grouped.',
            fontsize=8, color=TEXT2)
    save(fig, out, '1_funnel')


def fig_review_curve(d, out, holdout):
    budgets, curves = review_curves(d)
    names = dict(grouped='Review guided by groups', random='Random review',
                 top_novelty='Most novel alerts first')
    colors = dict(grouped=SLOTS[0], random=SLOTS[1], top_novelty=SLOTS[2])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ends = {k: curves[k][-1] * 100 for k in curves}
    top = max(60, ends['grouped'] + 8)
    label_y = dict(grouped=ends['grouped'], random=max(ends['random'], top * .085),
                   top_novelty=min(ends['top_novelty'], top * .02))
    if abs(label_y['random'] - label_y['top_novelty']) < top * .06:
        label_y['random'] = label_y['top_novelty'] + top * .065
    for k in ['grouped', 'random', 'top_novelty']:
        ax.step(budgets, np.array(curves[k]) * 100, where='post', color=colors[k], lw=2, zorder=3)
        ax.text(budgets[-1] + 1, label_y[k], f'{names[k]}  {ends[k]:.1f}%', va='center', fontsize=9,
                color=TEXT)
    for b in (5, 20, 50):
        v = curves['grouped'][b] * 100
        ax.plot([b], [v], 'o', ms=8, color=SLOTS[0], mec='white', mew=2, zorder=4)
        if b < 50:
            ax.annotate(f'{v:.0f}%', (b, v), xytext=(-4, 9), textcoords='offset points', fontsize=9,
                        ha='right', color=TEXT)
    ax.set_xlim(0, 50); ax.set_ylim(0, top)
    ax.set_xlabel('Alerts reviewed by the analyst (simulated with true labels)')
    ax.set_ylabel(f'{holdout} alerts identified (%)')
    ax.grid(axis='y'); ax.set_axisbelow(True)
    ax.set_title(f'Grouping turns a few reviews into many identified {holdout} alerts', loc='left',
                 fontsize=11, pad=10)
    save(fig, out, '2_review_curve')


def fig_group_composition(d, out, holdout, top=20):
    labels, fam = d['assign']['group'], d['truth']['family']
    colors = family_colors(holdout, set(fam.tolist()))
    groups = [g for g in np.unique(labels) if g != NOISE]
    groups = sorted(groups, key=lambda g: -np.sum(labels == g))[:top]
    rows = [('Noise (no group)', labels == NOISE)] + [(d['names'][int(g)], labels == g) for g in groups]
    order = [holdout] + [f for f in colors if f != holdout and f in set(fam.tolist())]
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    for i, (name, mask) in enumerate(rows):
        n, left, yi = mask.sum(), 0., len(rows) - 1 - i
        for f in order:
            share = np.mean(fam[mask] == f)
            if share > 0:
                ax.barh(yi, share - .004 if share > .01 else share, left=left, height=.7,
                        color=colors[f], zorder=2)
                left += share
        ax.text(1.015, yi, f'n = {n:,}', va='center', fontsize=8.5, color=TEXT2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8.5)
    ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_xlabel('True family share inside the group (revealed after grouping)')
    handles = [matplotlib.patches.Patch(color=colors[f], label=(f'{f} (withheld)' if f == holdout else f))
               for f in order]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.09), ncol=4, fontsize=8.5)
    ax.set_title(f'Most of the {top} largest groups hold a single family; the noise mixes them all',
                 loc='left', fontsize=11, pad=10)
    save(fig, out, '3_group_composition')


def fig_subtype_mixing(d, out, holdout, top=10, min_alerts=50):
    labels, t = d['assign']['group'], d['truth']
    held = t['heldout'].astype(bool)
    sub, fam = t['subtype'], t['family']
    subtypes = [s for s in sorted(set(sub[held].tolist())) if np.sum(sub[held] == s) >= min_alerts
                and not s.startswith('__')]
    groups = [g for g in np.unique(labels) if g != NOISE]
    majority = {g: (np.mean(held[labels == g]) > .5) for g in groups}
    held_groups = sorted([g for g in groups if majority[g]], key=lambda g: -np.sum((labels == g) & held))
    cols = [(d['names'][int(g)], labels == g) for g in held_groups[:top]]
    rest = np.isin(labels, held_groups[top:])
    cols += [(f'other\n{holdout}\n({len(held_groups) - top})', rest),
             ('false-\nalarm\ngroups', np.isin(labels, [g for g in groups if not majority[g]])),
             ('noise', labels == NOISE)]
    matrix = np.array([[np.mean(c[sub == s]) for _, c in cols] for s in subtypes])
    fig, ax = plt.subplots(figsize=(10.5, 2.3 + .45 * len(subtypes)))
    im = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=max(.5, matrix.max()), aspect='auto')
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            if v >= .03:
                ax.text(j, i, f'{v:.0%}', ha='center', va='center', fontsize=8.5,
                        color='white' if v > .3 else TEXT)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[0] for c in cols], fontsize=8)
    ax.set_yticks(range(len(subtypes)))
    ax.set_yticklabels([f'{s}  (n={np.sum(sub == s):,})' for s in subtypes], fontsize=9)
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    for j in (len(cols) - 3.5,):
        ax.axvline(j, color='white', lw=3)
    cb = fig.colorbar(im, ax=ax, fraction=.025, pad=.01, format=matplotlib.ticker.PercentFormatter(1))
    cb.outline.set_visible(False)
    ax.set_title(f'{holdout} subtypes share the same groups, and a large part of each stays in noise'
                 ' (rows sum to 100%)',
                 loc='left', fontsize=11, pad=10)
    save(fig, out, '4_subtype_mixing')


def fig_novelty_scores(d, out, holdout, threshold):
    s = d['alerts']['novelty_score'].astype(np.float64)
    fam, held = d['truth']['family'], d['truth']['heldout'].astype(bool)
    colors = family_colors(holdout, set(fam.tolist()))
    bins = np.linspace(threshold, s.max() * 1.02, 70)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.hist(s[held], bins=bins, histtype='step', lw=2, color=colors[holdout], label=f'{holdout} (withheld)')
    ax.hist(s[~held], bins=bins, histtype='step', lw=2, color=SLOTS[1], label='False alarms (all families)')
    cut = np.sort(s)[::-1][49]
    ax.axvspan(cut, s.max() * 1.02, color=GRID, zorder=0)
    ax.text((cut + s.max()) / 2, ax.get_ylim()[1] * .9,
            f'50 most novel alerts:\n{int(np.sum(held[np.argsort(-s)[:50]]))} are {holdout}',
            ha='center', va='top', fontsize=8.5, color=TEXT)
    ax.set_xlim(threshold, s.max() * 1.02)
    ax.set_xlabel('Novelty score (distance to nearest known prototype; left edge = alert threshold)')
    ax.set_ylabel('Alerts'); ax.legend(loc='upper left', fontsize=9)
    ax.grid(axis='y'); ax.set_axisbelow(True)
    ax.set_title('The most "novel" alerts are false alarms, not the new attack', loc='left',
                 fontsize=11, pad=10)
    save(fig, out, '5_novelty_scores')


LABEL_OFFSETS = {  # points; keeps nearby labels apart (layout only)
    'hdbscan': (0, -16, 'center'), 'kmeans_khdb_same_points': (0, 16, 'center'),
    'kmeans_silhouette_matched_noise': (-8, -26, 'right'), 'ward_khdb_matched_noise': (0, 30, 'center'),
    'kmeans_khdb_matched_noise': (12, 52, 'left'), 'gmm_bic_matched_noise': (10, -26, 'left'),
    'gmm_bic_full': (-10, 0, 'right'), 'kmeans_silhouette_full': (0, 18, 'center'),
    'kmeans_khdb_full': (-10, 0, 'right'), 'ward_khdb_full': (-10, 0, 'right')}


def fig_method_tradeoff(d, out, holdout):
    methods = d['comparison']['methods']
    protocol_style = {'native': (SLOTS[0], 'o', 'HDBSCAN (native noise)'),
                      'same_points': (SLOTS[0], 's', 'k-means on HDBSCAN points'),
                      'full': (SLOTS[1], 'D', 'every alert assigned'),
                      'matched_noise': (SLOTS[2], '^', 'same noise rate as HDBSCAN')}
    short = {'hdbscan': 'HDBSCAN', 'kmeans_khdb_same_points': 'k-means', 'kmeans_khdb_full': 'k-means',
             'kmeans_khdb_matched_noise': 'k-means', 'ward_khdb_full': 'Ward', 'ward_khdb_matched_noise': 'Ward',
             'kmeans_silhouette_full': 'k-means (silh.)', 'kmeans_silhouette_matched_noise': 'k-means (silh.)',
             'gmm_bic_full': 'GMM (BIC)', 'gmm_bic_matched_noise': 'GMM (BIC)'}
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    seen = set()
    for name, r in methods.items():
        proto = r['noise_protocol'] if name != 'kmeans_khdb_same_points' else 'same_points'
        color, marker, legend = protocol_style.get(proto, (TEXT2, 'o', proto))
        x, y = r['heldout_capture'] * 100, r['heldout_group_contamination'] * 100
        ax.plot(x, y, marker, ms=9, color=color, mec='white', mew=2, zorder=3,
                label=legend if legend not in seen else None)
        seen.add(legend)
        dx, dy, ha = LABEL_OFFSETS.get(name, (6, 4, 'left'))
        ax.annotate(f"{short.get(name, name)} (k={r['k']})", (x, y), xytext=(dx, dy), textcoords='offset points',
                    fontsize=7.8, color=TEXT, ha=ha, va='center',
                    arrowprops=dict(arrowstyle='-', color=TEXT2, lw=.6) if abs(dy) > 10 else None)
    ax.set_xlabel(f'{holdout} alerts placed in a {holdout}-majority group (%)')
    ax.set_ylabel(f'False alarms inside {holdout} groups (%)')
    ax.set_xlim(40, 100); ax.set_ylim(-.6, max(r['heldout_group_contamination'] for r in methods.values()) * 100 + 1)
    ax.grid(True); ax.set_axisbelow(True)
    ax.legend(loc='upper left', fontsize=8.5, borderaxespad=0)
    ax.set_title('Assigning the noise raises coverage at a small purity cost', loc='left', fontsize=11, pad=10)
    fig.text(.01, -.02, 'Comparison only: HDBSCAN was fixed in advance; the others were judged after seeing labels.',
             fontsize=7.8, color=TEXT2)
    save(fig, out, '6_method_tradeoff')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    d = load(args.run_dir)
    out = args.output or args.run_dir/'figures'
    out.mkdir(parents=True, exist_ok=True)
    holdout, threshold = d['manifest']['holdout'], d['manifest']['threshold']
    fig_funnel(d, out, holdout)
    fig_review_curve(d, out, holdout)
    fig_group_composition(d, out, holdout)
    fig_subtype_mixing(d, out, holdout)
    fig_novelty_scores(d, out, holdout, threshold)
    fig_method_tradeoff(d, out, holdout)
    print('figures:', out)


if __name__ == '__main__':
    main()
