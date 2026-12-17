"""Build tables and vector plots from the verified complete study, without fitting."""
import argparse
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = [('supervised_mlp','Supervised MLP','#66768a'),
           ('independent_mask','Random masks','#da9634'),
           ('grouped_mask','Traffic group masks','#16887f')]
FAMILIES = ['Recon','Web','Mirai']
RECALL = 'unknown_recall_at_benign_calibration_threshold'


def build(evidence):
    evidence=Path(evidence)
    full=json.loads((evidence/'full_study.json').read_text())
    rows=json.loads((evidence/'full_study_aggregate.json').read_text())['rows']
    classic=json.loads((evidence/'full_study_classic_metrics.json').read_text())['fits']
    assert full['complete'] and full['completed_fits']==105 and full['pretraining_checkpoints']==33
    out=evidence/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    main=[r for r in rows if r['study']=='main' and r['detector']=='prototype_1']
    fig,axes=plt.subplots(2,3,figsize=(12,7.3),sharex='col',sharey='row')
    handles=[];labels=[]
    for j,family in enumerate(FAMILIES):
        baseline=next(r for r in rows if r['holdout']==family and r['detector']=='isolation_forest')
        for i,metric in enumerate([RECALL,'unknown_auroc']):
            axis=axes[i,j]
            for method,label,color in METHODS:
                group=sorted((r for r in main if r['holdout']==family and r['method']==method),key=lambda r:r['label_fraction'])
                assert len(group)==3 and all(set(r['seeds'])=={17,29,43} for r in group)
                x=[r['label_fraction']*100 for r in group]
                line=axis.errorbar(x,[r['metrics'][metric]['mean'] for r in group],
                    yerr=[r['metrics'][metric]['sample_std'] for r in group],
                    marker='o',capsize=3,label=label,color=color)
                if i==j==0:handles.append(line);labels.append(label)
            mean,sd=baseline['metrics'][metric]['mean'],baseline['metrics'][metric]['sample_std']
            line=axis.axhline(mean,color='#999999',linestyle='--',label='Isolation Forest')
            axis.axhspan(max(0,mean-sd),min(1,mean+sd),color='#999999',alpha=.1)
            if i==j==0:handles.append(line);labels.append('Isolation Forest')
            axis.set(xscale='log',xticks=[1,10,100],xticklabels=['1%','10%','100%'],ylim=(0,1.02))
            axis.grid(alpha=.16)
        axes[0,j].set_title(f'{family} excluded from all training')
        axes[1,j].set_xlabel('Fine-tuning label budget')
    axes[0,0].set_ylabel('Unknown recall at frozen threshold')
    axes[1,0].set_ylabel('AUROC: unknown versus all known')
    fig.suptitle('Complete core study: 105 evaluated fits, three seeds per comparison',y=.98,fontsize=15)
    fig.text(.5,.93,'Primary detector: one prototype per known family. Threshold targets 1% benign calibration rejection.',ha='center',fontsize=10)
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.91),ncol=4,frameon=False)
    fig.subplots_adjust(top=.82,bottom=.09,left=.08,right=.98,hspace=.25,wspace=.12)
    fig.text(.5,.015,'Error bars: sample standard deviation across seeds, not confidence intervals. Full-system benign alerts are higher.',ha='center',fontsize=9)
    for suffix in ['pdf','png']:fig.savefig(out/f'full_study_overview.{suffix}',dpi=180)
    plt.close(fig)

    selected=[r for r in rows if r['holdout']=='Recon' and r['label_fraction']==.1 and r['detector']=='prototype_1']
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.3))
    for axis,metric,title in zip(axes,[RECALL,'unknown_auroc'],['Primary operating-point recall','Overall novelty ranking']):
        for method,label,color in METHODS[1:]:
            group=sorted((r for r in selected if r['method']==method),key=lambda r:r['mask_fraction'])
            axis.errorbar([r['mask_fraction'] for r in group],[r['metrics'][metric]['mean'] for r in group],
                yerr=[r['metrics'][metric]['sample_std'] for r in group],color=color,marker='o',capsize=3,label=label)
        shuffled=next(r for r in selected if r['method']=='shuffled_groups')
        axis.errorbar([.3],[shuffled['metrics'][metric]['mean']],yerr=[shuffled['metrics'][metric]['sample_std']],
            marker='D',color='#9469aa',capsize=4,label='Shuffled groups')
        axis.set(title=title,xlabel='Expected masked fraction',xticks=[.15,.3,.5],ylim=(0,.3) if metric==RECALL else (0,1))
        axis.grid(alpha=.16)
    axes[0].set_ylabel('Unknown recall');axes[1].set_ylabel('AUROC')
    axes[1].legend(frameon=False,loc='lower left')
    fig.suptitle('Declared ablations: Recon held out, 10% labels, three seeds',fontsize=13)
    fig.tight_layout()
    for suffix in ['pdf','png']:fig.savefig(out/f'full_study_ablations.{suffix}',dpi=180)
    plt.close(fig)

    def row(family,method,budget=.1):
        return next(r for r in main if r['holdout']==family and r['method']==method and r['label_fraction']==budget)
    def value(r,metric,percent=True):
        m=r['metrics'][metric];factor=100 if percent else 1
        return f"{m['mean']*factor:.1f} +/- {m['sample_std']*factor:.1f}" if percent else f"{m['mean']:.3f} +/- {m['sample_std']:.3f}"
    text=['# Complete core-study results','',
        f"Verified: {full['verified_utc']}. **105/105 fits, 33/33 SSL pretraining checkpoints; zero missing fits.** All five training jobs are COMPLETE. Checkpoints, metrics, successful stages, original training source/configuration and evaluation populations were checked. Training source is `{full['source_pin']}`.",
        '', 'The proposal prioritizes unknown recall at the frozen benign calibration threshold. AUROC is supporting evidence. Comparison tables show means and sample standard deviations across seeds 17/29/43; the conventional-metric table shows seed means. No best-test seed or method was selected.',
        '', '## Primary result at the fixed 10% label budget','',
        '| Unseen family | Supervised MLP recall (%) | Random-mask SSL recall (%) | Group-mask SSL recall (%) |',
        '|---|---:|---:|---:|']
    for family in FAMILIES:
        text.append('| '+family+' | '+' | '.join(value(row(family,m),RECALL) for m,_,_ in METHODS)+' |')
    text+=['','Group masking improves recall over random masks on Web and Mirai here, with little difference on Recon. It beats supervised recall on Web, but not Recon or Mirai. Mirai supervised results have very large seed variability. This does not establish universal superiority of the proposed approach.',
        '', '## Limited-label ranking: 1% labels, primary detector','',
        '| Unseen family | Supervised AUROC | Random-mask AUROC | Group-mask AUROC |','|---|---:|---:|---:|']
    for family in FAMILIES:
        text.append('| '+family+' | '+' | '.join(value(row(family,m,.01),'unknown_auroc',False) for m,_,_ in METHODS)+' |')
    text+=['','The Recon/Web ranking advantage repeats across seeds. Mirai favors other methods. Better ranking alone has not solved recall at the chosen benign threshold.',
        '', '## Conventional metrics: group masks, 10% labels','',
        '| Family | Known classifier accuracy (%) | Unknown precision (%) | Unknown recall (%) | Unknown F1 (%) | Total benign alerts (%) |',
        '|---|---:|---:|---:|---:|---:|']
    for family in FAMILIES:
        group=[r for r in classic if r['study']=='main' and r['holdout']==family and r['method']=='grouped_mask' and r['label_fraction']==.1]
        assert len(group)==3
        values=[statistics.mean(r['known_classification_before_rejection']['accuracy'] for r in group),
            *[statistics.mean(r['unknown_detection'][k] for r in group) for k in ['precision','recall','f1']],
            statistics.mean(r['benign_total_alert_fpr'] for r in group)]
        text.append('| '+family+' | '+' | '.join(f'{100*v:.1f}' for v in values)+' |')
    text+=['','Classifier accuracy uses known test records before novelty rejection. Unknown precision treats every familiar family, including familiar attacks, as negative. It is not malicious-alert precision. Novelty benign rejection is about 1%; total benign alerts of roughly 21-26% for these group models are much higher because classifier errors also count. Current operational quality is weak.',
        '', '## What the ablations say','',
        '| Policy | Masked fraction | Recall (%) | AUROC |','|---|---:|---:|---:|']
    for r in selected:
        if r['method']=='supervised_mlp':continue
        text.append(f"| {r['method']} | {r['mask_fraction']:.2f} | {value(r,RECALL)} | {value(r,'unknown_auroc',False)} |")
    text+=['','Semantic groups have no convincing demonstrated advantage over arbitrary groups. At 30% masking, shuffled groups have higher mean recall than semantic groups; at 50%, where marginal exposure is matched in expectation, AUROCs are nearly equal. Three seeds and these differences do not justify a statistical superiority claim. This is a useful negative finding, not a reason to hide the controls.',
        '', '## Is there enough project material?','',
        '**Yes.** The core includes an audited 14.83-million-record prepared population, three unseen families, three label budgets, three neural approaches, an independent baseline, three seeds, masking controls and four neural novelty scores. It supports a substantial five-page report and results video. The main conclusion should explain where representation gains occur and why they do not guarantee effective operating-point detection.',
        '', 'Start the report now. Prioritize final alert calibration and the separate analyst-feedback adaptation component for a practical extension; further architecture sweeps are lower priority. These extensions are not yet implemented or evaluated and must not be claimed as completed contributions.',
        '', '## Provenance detail','',
        'The Mirai CPU and neural caches use exactly the same selected-index hashes and other population metadata. Mean/median/scale values differ by at most 4.45e-16, giving different exact fingerprints. Both fingerprints and every original identity remain unchanged. The aggregation audit explicitly accepts only <=1e-14 absolute normalization differences, with all other transform and population fields exact. Training/resume guards are unchanged. See `normalization_roundoff_audit` in [full_study.json](full_study.json).',
        '', '## Artifacts','',
        '- [Main overview PDF](figures/full_study_overview.pdf) and [ablation PDF](figures/full_study_ablations.pdf).',
        '- [All source-linked metrics](full_study.json), [three-seed aggregates](full_study_aggregate.json), [conventional metrics](full_study_classic_metrics.json).',
        '- [Metric definitions and proposed next method](METRICS_AND_NEXT_METHOD.md).',
        '- [Figure/table builder](../../tools/build_results_overview.py).','']
    (evidence/'FULL_RESULTS.md').write_text('\n'.join(text),encoding='utf-8')
    print('Built complete-study tables and two PDF/PNG figures from verified metrics.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,default=ROOT/'docs/evidence')
    build(parser.parse_args().evidence)
