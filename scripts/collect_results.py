"""Collect completed fits, disclose missing runs and plot predeclared comparisons."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve
from make_overnight_plan import build


def collect(runs, output):
    runs, output = Path(runs), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plan, rows, missing = build(), [], []
    for kind in ['gpu','cpu']:
        for pipeline in plan[kind]:
            budgets = pipeline['label_fractions'] if kind=='gpu' else [None]
            for budget in budgets:
                directory = runs/pipeline['id']
                if budget is not None:
                    directory /= f'b{round(budget*100):03}'
                if not (directory/'_SUCCESS').exists():
                    missing.append(str(directory))
                    continue
                metrics = json.loads((directory/'metrics.json').read_text())
                for detector, values in metrics['detectors'].items():
                    row = dict(pipeline=pipeline['id'], study=pipeline['study'], holdout=pipeline['holdout'],
                        method=pipeline['method'], seed=pipeline['seed'], mask_fraction=pipeline.get('mask_fraction'),
                        label_fraction=budget, detector=detector, seconds=metrics['seconds'],
                        labeled_records=metrics['labeled_records'])
                    row.update({k:v for k,v in values.items() if isinstance(v,(int,float))})
                    row.update({k:v for k,v in metrics.get('cost',{}).items() if isinstance(v,(int,float))})
                    rows.append(row)
    summary = dict(expected_fits=105, completed_fits=105-len(missing), missing_fits=len(missing),
                   metric_rows=len(rows), missing=missing,
                   scope='Main and predeclared ablations; synthetic tests and pilot excluded.')
    (output/'completion.json').write_text(json.dumps(summary,indent=2))
    if not rows:
        (output/'READ_ME.txt').write_text('No completed study fits yet. Review pilot/cache/array logs.\n')
        print(json.dumps(summary,indent=2))
        return summary
    frame = pd.DataFrame(rows)
    frame.to_csv(output/'all_runs.csv',index=False)
    keys = ['study','holdout','method','mask_fraction','label_fraction','detector']
    numeric = [c for c in frame.select_dtypes(include='number') if c not in keys+['seed']]
    aggregate = frame.groupby(keys,dropna=False)[numeric].agg(['mean','std','count'])
    aggregate.to_csv(output/'aggregate_mean_std.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
    names = dict(supervised_mlp='Supervised MLP',independent_mask='Random feature masks',grouped_mask='Traffic group masks',shuffled_groups='Shuffled groups')
    palette = dict(supervised_mlp='#627282',independent_mask='#df9633',grouped_mask='#16887f',shuffled_groups='#9469aa')
    main = frame[(frame.study=='main') & (frame.detector=='prototype_1')]
    for metric, title in [('unknown_auroc','Unknown-family AUROC'),('known_macro_f1_before_rejection','Known-family macro-F1'),('unknown_recall_at_benign_calibration_threshold','Unknown recall at benign calibration threshold'),('benign_total_alert_fpr','Total benign alert rate')]:
        if metric not in main:
            continue
        fig,axes=plt.subplots(1,3,figsize=(12,3.6),sharey=True)
        for axis,holdout in zip(axes,['Recon','Web','Mirai']):
            for method in names:
                group = main[(main.holdout==holdout)&(main.method==method)]
                if group.empty:
                    continue
                stats=group.groupby('label_fraction')[metric].agg(['mean','std'])
                axis.errorbar(stats.index*100,stats['mean'],yerr=stats['std'].fillna(0), marker='o',capsize=3,color=palette[method],label=names[method])
            axis.set(xscale='log',xticks=[1,10,100],xticklabels=['1%','10%','100%'],xlabel='Labeled fraction of fixed training pool',title=f'Withhold {holdout}',ylim=(0,1.02))
            axis.grid(alpha=.18)
        axes[0].set_ylabel(title)
        handles,labels=axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,1.07))
        fig.savefig(output/f'{metric}.pdf'); fig.savefig(output/f'{metric}.png',dpi=160); plt.close(fig)
    # Fixed ablation: Recon, 10% labels, same detector.
    ablation=frame[(frame.holdout=='Recon')&(frame.label_fraction==.1)&(frame.detector=='prototype_1')]
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    for method in ['independent_mask','grouped_mask']:
        group=ablation[ablation.method==method].groupby('mask_fraction').unknown_auroc.agg(['mean','std'])
        if not group.empty:
            axes[0].errorbar(group.index,group['mean'],yerr=group['std'].fillna(0),marker='o',capsize=3,label=names[method],color=palette[method])
    axes[0].set(xlabel='Expected masked fraction',ylabel='Unknown-family AUROC',title='Mask difficulty'); axes[0].legend()
    for i,method in enumerate(['independent_mask','grouped_mask','shuffled_groups']):
        values=ablation[(ablation.method==method)&(ablation.mask_fraction==.3)].unknown_auroc
        if len(values):
            axes[1].bar(i,values.mean(),yerr=values.std() if len(values)>1 else 0,color=palette[method],capsize=3)
    axes[1].set(xticks=[0,1,2],xticklabels=['Random features','Traffic groups','Shuffled groups'],ylabel='Unknown-family AUROC',title='Does group meaning matter?')
    fig.tight_layout(); fig.savefig(output/'ablations.pdf');fig.savefig(output/'ablations.png',dpi=160);plt.close(fig)
    # Fixed seed/holdout/budget for inspectable curves; never select the best test run.
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for method in ['supervised_mlp','independent_mask','grouped_mask']:
        pipeline=next(p for p in plan['gpu'] if p['study']=='main' and p['holdout']=='Recon' and p['seed']==17 and p['method']==method and .1 in p['label_fractions'])
        directory=runs/pipeline['id']/'b010'
        if not (directory/'_SUCCESS').exists():
            continue
        known=np.load(directory/'test_known.predictions.npz')['prototype_1']
        unknown=np.load(directory/'test_unknown.predictions.npz')['prototype_1']
        truth=np.r_[np.zeros(len(known)),np.ones(len(unknown))]; scores=np.r_[known,unknown]
        fpr,tpr,_=roc_curve(truth,scores)
        precision,recall,_=precision_recall_curve(truth,scores)
        def thin(a): return np.linspace(0,len(a)-1,min(3000,len(a))).astype(int)
        ii=thin(fpr); jj=thin(recall)
        axes[0].plot(fpr[ii],tpr[ii],label=names[method],color=palette[method])
        axes[1].plot(recall[jj],precision[jj],label=names[method],color=palette[method])
    axes[0].set(xlabel='Known-traffic rejection rate',ylabel='Unknown recall',title='ROC: Recon, 10% labels, seed 17')
    axes[1].set(xlabel='Unknown recall',ylabel='Unknown precision',title='Precision-recall (cache prevalence)')
    for axis in axes: axis.legend(); axis.grid(alpha=.18)
    fig.tight_layout();fig.savefig(output/'fixed_run_curves.pdf');plt.close(fig)
    (output/'READ_ME.txt').write_text(
        'Results use every eligible cache test row. Error bars are sample SD across completed seeds, not confidence intervals.\n'
        'Check completion.json before comparing means. No best-test-run selection is performed.\n'
        'Prototype 1 is the predeclared main detector; prototype 3, softmax and energy are controls.\n'
        'AUROC unknown positives are compared with all known traffic, not benign only.\n'
        'Threshold targets 1% benign calibration rejection, not guaranteed 1% total test alerts.\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='missing'},indent=2))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    collect(args.runs,args.output)
