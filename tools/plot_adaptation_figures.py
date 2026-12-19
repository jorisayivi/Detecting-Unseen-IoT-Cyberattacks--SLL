"""Report figures and LaTeX result table for analyst-feedback adaptation.

  python tools/plot_adaptation_figures.py --recon runs/discovery_adaptation_recon/adaptation_results.json \
      --mirai runs/discovery_adaptation_mirai/adaptation_results.json --output runs/report_adaptation
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BURGUNDY, STILL_UNK, SLATE_KNOWN, INK, GRID = '#63003C', '#D0D3DA', '#9397A1', '#111111', '#ECECEC'

plt.rcParams.update({
    'font.family': 'DejaVu Serif', 'font.size': 8.5, 'axes.edgecolor': INK, 'axes.linewidth': 1.0,
    'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'text.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})


def _row(res, variant, budget):
    for r in res['variants'][variant]:
        if r['budget'] == budget:
            return r
    raise KeyError(f'Missing {variant} budget={budget}')


def plot_subtypes(recon, mirai, out_dir):
    """Write subtype outcome breakdown figure matching report calibration plots."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(3.40, 2.45), sharex=True, gridspec_kw={'height_ratios': [5, 3]}
    )
    panels = [
        (ax1, recon, [('Recon-HostDiscovery', 'Host discovery'), ('Recon-PortScan', 'Port scanning'),
                      ('Recon-OSScan', 'OS fingerprinting'), ('VulnerabilityScan', 'Vulnerability scanning'),
                      ('Recon-PingSweep', 'Ping sweep')], 'Recon subtypes (B=50)'),
        (ax2, mirai, [('Mirai-udpplain', 'UDP flood (plain)'), ('Mirai-greeth_flood', 'GRE Ethernet flood'),
                      ('Mirai-greip_flood', 'GRE IP flood')], 'Mirai subtypes (B=50)'),
    ]
    for ax, res, specs, title in panels:
        sub = _row(res, 'grouped__per_group', 50)['heldout_breakdown_by_subtype']
        labels = [lbl for _, lbl in specs][::-1]
        rec = np.array([100.0 * sub[k]['recognized'] for k, _ in specs][::-1])
        unk = np.array([100.0 * sub[k]['still_unknown'] for k, _ in specs][::-1])
        knw = np.array([100.0 * sub[k]['called_known'] for k, _ in specs][::-1])
        y = np.arange(len(labels))
        ax.barh(y, rec, color=BURGUNDY, height=0.60, label='Recognized')
        ax.barh(y, unk, left=rec, color=STILL_UNK, height=0.60, label='Unknown')
        ax.barh(y, knw, left=rec + unk, color=SLATE_KNOWN, height=0.60, label='Called known')
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(axis='x', labelsize=7.5)
        ax.xaxis.grid(True, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=8.5, pad=3)

    ax2.set_xlabel('Future records (%)', fontsize=7.8)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.55, 1.02),
               ncol=3, fontsize=7.4, columnspacing=0.9, handlelength=1.2, handletextpad=0.4)
    fig.subplots_adjust(left=0.40, right=0.98, top=0.84, bottom=0.14, hspace=0.45)
    fig_dir = out_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / 'adaptation.pdf')
    fig.savefig(fig_dir / 'adaptation.png', dpi=300)
    plt.close(fig)


def _fmt_row(label, r):
    b = r['budget']
    used = f"{r['reviewed_unfamiliar_records']}/{b}" if b > 0 else '0/0'
    df1 = 100.0 * r['old_known_macro_f1_change']
    df1_s = '0.0' if abs(df1) < 0.05 else f'{df1:+.1f}'
    return f"{label} & {b} & {used} & {100.0*r['new_family_recognition_recall']:.1f} & {100.0*r['heldout_still_unknown_after']:.1f} & {df1_s} & {100.0*r['benign_fpr_after']:.1f} \\\\"


def build_table_tex(recon, mirai):
    recon_rows = [_fmt_row(lbl, _row(recon, var, b)) for lbl, var, b in [
        ('No feedback', 'grouped__per_group', 0), ('Grouped (grp)', 'grouped__per_group', 5),
        ('Grouped (grp)', 'grouped__per_group', 20), ('Grouped (grp)', 'grouped__per_group', 50),
        ('Grouped (fam)', 'grouped__per_family', 20), ('Grouped (fam)', 'grouped__per_family', 50),
        ('Random (point)', 'random__per_group', 20), ('Random (point)', 'random__per_group', 50),
        ('Top novelty', 'top_novelty__per_group', 50),
    ]]
    mirai_rows = [_fmt_row(lbl, _row(mirai, var, b)) for lbl, var, b in [
        ('No feedback', 'grouped__per_group', 0), ('Grouped (grp)', 'grouped__per_group', 5),
        ('Grouped (grp)', 'grouped__per_group', 20), ('Grouped (grp)', 'grouped__per_group', 50),
        ('Grouped (fam)', 'grouped__per_family', 50), ('Random (point)', 'random__per_group', 50),
        ('Top novelty', 'top_novelty__per_group', 50),
    ]]
    return '\n'.join([
        r'\begin{table}[t]', r'\centering', r'\small', r'\setlength{\tabcolsep}{2.8pt}',
        r'\begin{tabular}{lrrrrrr}', r'\toprule',
        r'Policy & $B$ & Used & Rec. & Unk. & $\Delta$F1 & Ben. \\', r'\midrule',
        r'\multicolumn{7}{l}{\textit{Recon withheld (13,430 held-out future records)}} \\', *recon_rows,
        r'\midrule',
        r'\multicolumn{7}{l}{\textit{Mirai withheld (34,389 held-out future records)}} \\', *mirai_rows,
        r'\bottomrule', r'\end{tabular}',
        r'\caption{Few-shot post-feedback adaptation on 300,000 disjoint future-query records (seed 17 group-mask checkpoints at 10\% labels). Used gives held-out queries within total review budget $B$. Rec.\ and Unk.\ are held-out shares (\%) recognized as the new family or still flagged Unknown. $\Delta$F1 is the percentage-point change in old-class macro-F1 on familiar records; Ben.\ is the total benign alert rate (\%).}',
        r'\label{tab:adaptation}', r'\end{table}',
    ]) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recon', type=Path, default=ROOT / 'runs/discovery_adaptation_recon/adaptation_results.json')
    parser.add_argument('--mirai', type=Path, default=ROOT / 'runs/discovery_adaptation_mirai/adaptation_results.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/report_adaptation')
    args = parser.parse_args()

    recon = json.loads(args.recon.read_text(encoding='utf-8'))
    mirai = json.loads(args.mirai.read_text(encoding='utf-8'))
    plot_subtypes(recon, mirai, args.output)
    tables_dir = args.output / 'tables'
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / 'adaptation_results.tex').write_text(build_table_tex(recon, mirai), encoding='ascii')


if __name__ == '__main__':
    main()
