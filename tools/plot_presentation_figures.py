"""Presentation figures for the alert-discovery part of the video (optional component).

Restyles finished discovery runs in the team deck's palette (grey / mauve / red, plum
accents, Aptos when Microsoft PowerPoint's fonts are installed). Reads the same run
directories as plot_discovery_figures.py; labels are used only for evaluation figures,
after grouping was done label-blind. Nothing is re-tuned.

  python tools/plot_presentation_figures.py \
      --recon-run <discovery>/Recon_grouped_mask_s17_m30_b010 \
      --mirai-run <discovery>/Mirai_grouped_mask_s17_m30_b010 \
      --output artifacts/presentation/figures

Writes:
  recon_groups_map.png           t-SNE of the Recon alerts: groups as seen, then true families
  review_curves_recon_mirai.png  share of the withheld family identified vs alerts reviewed
  <family>_review_curve.png      per-family curve: grouped, random and most-novel-first review
  recon_group_composition.png    family mix of the largest Recon groups and of the noise
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import plot_discovery_figures as P  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

RED, MAUVE, GREY, PLUM, INK, SUB = '#B51127', '#A581AD', '#9596A3', '#63003C', '#22212A', '#686978'
LIGHT_MAUVE, MID_MAUVE, NOISE_COL, GRID = '#C9BACD', '#9D6A9D', '#E4E4EA', '#E9E9EE'
KNOWN = ['DDoS', 'DoS', 'Mirai', 'Spoofing', 'Web', 'BruteForce']
SEED = 2027  # same sample and seed as cluster_alerts.py


def setup_style():
    fonts = Path('/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts')
    for f in fonts.glob('Aptos*.ttf'):
        font_manager.fontManager.addfont(str(f))
    have_aptos = any(f.name == 'Aptos' for f in font_manager.fontManager.ttflist)
    plt.rcParams.update({
        'font.family': 'Aptos' if have_aptos else 'DejaVu Sans', 'font.size': 12,
        'axes.edgecolor': SUB, 'axes.labelcolor': INK, 'xtick.color': SUB, 'ytick.color': SUB,
        'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
        'legend.frameon': False, 'savefig.dpi': 220, 'savefig.bbox': 'tight'})


def groups_map(d, family, out):
    from sklearn.manifold import TSNE
    labels, t = d['assign']['group'], d['truth']
    held, fam = t['heldout'].astype(bool), t['family']
    pts = d['assign']['projected'].astype(np.float64)
    take = np.random.default_rng(SEED).permutation(len(pts))[:5000]
    xy = TSNE(2, init='pca', random_state=SEED, perplexity=30).fit_transform(pts[take])
    g, h, fa = labels[take], held[take], fam[take]
    cycle = [PLUM, RED, MAUVE, MID_MAUVE, SUB, '#D46A78', '#7A3B6E', '#5E5F6E', '#C2457A', LIGHT_MAUVE]
    n_groups = len(set(labels.tolist()) - {-1})

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.9))
    ax = axes[0]
    ax.scatter(xy[g == -1, 0], xy[g == -1, 1], s=6, c=NOISE_COL, lw=0)
    for i, grp in enumerate(sorted(set(g.tolist()) - {-1})):
        m = g == grp
        ax.scatter(xy[m, 0], xy[m, 1], s=8, color=cycle[i % len(cycle)], lw=0)
    ax.set_title(f'What the analyst sees: {n_groups} groups, found without labels',
                 fontsize=19, color=PLUM, fontweight='bold', loc='left')
    ax.text(0, -.09, 'Light grey: noise (no group)', transform=ax.transAxes, fontsize=16, color=SUB)
    ax = axes[1]
    known = np.isin(fa, KNOWN) & ~h
    for mask, col, lab, size in [(known, GREY, 'Known attacks (false alarm)', 8),
                                 (h, RED, f'{family}, the withheld attack', 8),
                                 (fa == 'Benign', MID_MAUVE, 'Benign traffic (false alarm)', 13)]:
        ax.scatter(xy[mask, 0], xy[mask, 1], s=size, color=col, lw=0, label=lab)
    ax.set_title('Revealed afterwards: true families', fontsize=19, color=PLUM, fontweight='bold', loc='left')
    ax.legend(loc='lower center', bbox_to_anchor=(.45, -.2), ncol=2, markerscale=4, fontsize=16,
              handletextpad=.3, columnspacing=1)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout(w_pad=2)
    fig.savefig(out); plt.close(fig)


def review_curve(d, family, out):
    budgets, curves = P.review_curves(d)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for k, col, lab in [('grouped', RED, 'Review guided by groups'), ('random', GREY, 'Random review'),
                        ('top_novelty', MAUVE, 'Most novel alerts first')]:
        ax.step(budgets, np.array(curves[k]) * 100, where='post', color=col, lw=2.6, label=lab)
    for b in (5, 20, 50):
        v = curves['grouped'][b] * 100
        ax.plot([b], [v], 'o', ms=9, color=RED, mec='white', mew=2, zorder=5)
        ax.annotate(f'{v:.0f}%', (b, v), xytext=(-6, 10), textcoords='offset points', ha='right',
                    fontsize=13, fontweight='bold', color=RED)
    top = max(curves['grouped']) * 100
    ax.set_xlim(0, 51); ax.set_ylim(0, max(10, top * 1.15))
    ax.set_xlabel('Alerts reviewed by the analyst'); ax.set_ylabel(f'{family} alerts identified (%)')
    ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    ax.legend(loc='lower right', fontsize=11)
    fig.savefig(out); plt.close(fig)


def combined_curves(runs, out):
    with plt.rc_context({'font.size': 13}):
        _combined_curves(runs, out)


def _combined_curves(runs, out):
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    colours = {'Mirai': PLUM, 'Recon': RED}
    top = 0
    for i, (fam, d) in enumerate(runs.items()):
        col = colours.get(fam, SUB)
        b, c = P.review_curves(d)
        ax.step(b, np.array(c['grouped']) * 100, where='post', color=col, lw=2.8,
                label=f'{fam}: review guided by our groups')
        rnd20 = c['random'][20] * 100
        ax.step(b, np.array(c['random']) * 100, where='post', color=GREY, lw=2.4, ls='--',
                label=f'Random review (both families, {rnd20:.1f}% at 20)' if i == len(runs) - 1 else None)
        v = c['grouped'][20] * 100
        top = max(top, max(c['grouped']) * 100)
        ax.plot([20], [v], 'o', ms=9, color=col, mec='white', mew=2, zorder=5)
        ax.annotate(f'{v:.0f}%', (20, v), xytext=(-8, 9), textcoords='offset points', ha='right',
                    fontsize=15, fontweight='bold', color=col)
    ax.axvline(20, color='#D9D9E0', lw=1, zorder=0)
    ax.set_xlim(0, 51); ax.set_ylim(0, max(10, 8 * np.ceil(top * 1.1 / 8)))  # 72 for the seed-17 runs
    ax.set_xlabel('Alerts reviewed by the analyst'); ax.set_ylabel('Alerts of the new attack identified (%)')
    ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    ax.legend(loc='lower right', fontsize=11.5, bbox_to_anchor=(1, .08))
    fig.savefig(out); plt.close(fig)


def group_composition(d, family, out, n_largest=12):
    labels, t = d['assign']['group'], d['truth']
    held, fam = t['heldout'].astype(bool), t['family']
    gs = sorted([x for x in np.unique(labels) if x != -1], key=lambda x: -np.sum(labels == x))[:n_largest]
    rows = [('Noise', labels == -1)] + [(d['names'][int(x)], labels == x) for x in gs]
    rows.sort(key=lambda r: -np.mean(held[r[1]]))
    known_all = np.isin(fam, KNOWN)
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for i, (_, m) in enumerate(rows):
        y = len(rows) - 1 - i
        shares = [np.mean(held[m]), np.mean(known_all[m] & ~held[m]), np.mean(fam[m] == 'Benign')]
        left = 0
        for s_, col in zip(shares, [RED, GREY, MAUVE]):
            if s_ > 0:
                ax.barh(y, s_ * 100, left=left, color=col, height=.72, edgecolor='white', linewidth=1)
            left += s_ * 100
        ax.text(101.5, y, f'{m.sum():,}', va='center', fontsize=10, color=SUB)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=11)
    ax.set_xlim(0, 100); ax.set_xlabel('Share of the group (%)')
    ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
    ax.legend(handles=[Patch(color=RED, label=family), Patch(color=GREY, label='Known attacks'),
                       Patch(color=MAUVE, label='Benign')],
              loc='lower center', bbox_to_anchor=(.45, -.27), ncol=3, fontsize=11)
    ax.text(101.5, len(rows) - .35, 'alerts', fontsize=10, color=SUB)
    fig.savefig(out); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--recon-run', type=Path, required=True)
    ap.add_argument('--mirai-run', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    setup_style()
    runs = {'Recon': P.load(args.recon_run), 'Mirai': P.load(args.mirai_run)}
    groups_map(runs['Recon'], 'Recon', args.output / 'recon_groups_map.png')
    group_composition(runs['Recon'], 'Recon', args.output / 'recon_group_composition.png')
    for fam, d in runs.items():
        review_curve(d, fam, args.output / f'{fam.lower()}_review_curve.png')
    combined_curves({'Mirai': runs['Mirai'], 'Recon': runs['Recon']}, args.output / 'review_curves_recon_mirai.png')
    print('saved', sorted(p.name for p in args.output.iterdir()))


if __name__ == '__main__':
    main()
