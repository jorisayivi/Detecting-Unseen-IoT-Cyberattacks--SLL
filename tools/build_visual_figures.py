"""Draw explanatory vector figures. Schematic examples are never model results."""
from pathlib import Path
import os
import sys

REPO=Path(__file__).resolve().parents[1]
ROOT=REPO/'docs/visuals'
os.environ['MPLCONFIGDIR']=str(ROOT/'mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse
import numpy as np
sys.path.insert(0,str(REPO))
from iotids.model import MaskPolicy
import json

OUT=ROOT/'figures';OUT.mkdir(parents=True,exist_ok=True)
INK='#18344c';TEAL='#16887f';GOLD='#df9633';GRAY='#627282';RED='#b94f55';PALE='#eaf1f5'
plt.rcParams.update({'font.size':12,'font.family':'DejaVu Sans','axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,'savefig.bbox':'tight'})

def save(fig,name):
    fig.savefig(OUT/f'{name}.pdf',facecolor='white')
    plt.close(fig)

def box(ax,x,y,w,h,text,color=PALE):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=.025',facecolor=color,edgecolor='white'))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',color='white' if color in [TEAL,INK,RED,GRAY] else INK,fontsize=12)
def arrow(ax,a,b):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=18,color=GRAY,lw=1.8))

fig,ax=plt.subplots(figsize=(11,2.7));ax.set(xlim=(0,11),ylim=(0,3));ax.axis('off')
for i,(text,color) in enumerate([('Traffic\nstatistics',PALE),('Learn missing\nrelationships',TEAL),('Learn familiar\ntraffic families',INK),('Measure\nunfamiliarity',GOLD),('Benign / known\n/ investigate',PALE)]):
    box(ax,i*2.25,.8,1.95,1.35,text,color)
    if i<4:arrow(ax,(i*2.25+1.98,1.47),((i+1)*2.25-.04,1.47))
ax.text(5.5,.25,'The research question: does meaningful group masking improve the final rejection decision?',ha='center',color=INK)
save(fig,'journey')

spec=json.loads((REPO/'configs/dataset_spec.json').read_text())
groups=spec['feature_groups'];features=[n for g in groups.values() for n in g]
fig,ax=plt.subplots(figsize=(10.5,3.2))
labels=['Size statistics','Protocol indicators','TCP flags and counts','Traffic rate','IP header TTL']
counts=[len(g) for g in groups.values()]
ax.barh(labels[::-1],counts[::-1],color=[TEAL,GOLD,GRAY,RED,INK][::-1])
for i,v in enumerate(counts[::-1]):ax.text(v+.2,i,str(v),va='center',weight='bold')
ax.set(xlim=(0,18),xlabel='Retained feature columns (37 total)')
ax.grid(axis='x',alpha=.15)
save(fig,'features')

fig,ax=plt.subplots(figsize=(11,3))
for y,kind in [(1,'Known families'),(0,'Reserved family')]:
    cuts=[0,.6,.7,.8,1] if y else [0,.8,1]
    texts=['Train\n60%','Dev\n10%','Calibration\n10%','Test\n20%'] if y else ['Unused by models\n80%','Unknown test\n20%']
    colors=[TEAL,GOLD,GRAY,INK] if y else ['#dde3e7',RED]
    for l,r,text,color in zip(cuts[:-1],cuts[1:],texts,colors):
        ax.barh(y,r-l,left=l,height=.64,color=color,edgecolor='white',linewidth=3)
        ax.text((l+r)/2,y,text,ha='center',va='center',color=INK if color=='#dde3e7' else 'white',fontsize=11)
ax.set(yticks=[0,1],yticklabels=['Reserved family','Known families'],xticks=[],xlim=(0,1),ylim=(-.6,1.7))
for spine in ax.spines.values():spine.set_visible(False)
ax.set_title('Fixed hash partitions; no reserved-family row contributes to fitting',color=INK)
save(fig,'splits')

groupmask=np.zeros(37,dtype=int);groupmask[:8]=1;groupmask[-2:]=1
randommask=np.zeros(37,dtype=int);randommask[np.random.default_rng(17).choice(37,10,replace=False)]=1
shuffled=groupmask[np.random.default_rng(20261217).permutation(37)]
fig,ax=plt.subplots(figsize=(11,2.8))
ax.imshow(np.stack([groupmask,randommask,shuffled]),cmap=matplotlib.colors.ListedColormap([PALE,INK]),aspect='auto',vmin=0,vmax=1)
ax.set(yticks=[0,1,2],yticklabels=['Traffic groups','Random features','Shuffled groups'],xticks=[],xlabel='Each square is one feature. Dark = hidden. Exactly 10 hidden in this illustration.')
offset=0
for label,group in zip(labels,groups.values()):
    ax.axvline(offset-.5,color='white',lw=2)
    ax.text(offset+(len(group)-1)/2,-.72,label.replace(' ','\n'),ha='center',va='bottom',fontsize=9)
    offset+=len(group)
for spine in ax.spines.values():spine.set_visible(False)
save(fig,'masking')

fig,axes=plt.subplots(1,2,figsize=(11,3.1),sharey=True)
for ax,fraction in zip(axes,[.3,.5]):
    policy=MaskPolicy(features,groups,fraction,'grouped_mask',17)
    ax.bar(np.arange(37),policy.expected_column_fractions,color=TEAL,width=.9,label='Traffic groups')
    ax.axhline(fraction,color=GOLD,lw=2,label='Random features')
    ax.set(ylim=(0,.6),xlabel='Feature column',title=f'{int(fraction*100)}% expected masking')
    ax.grid(axis='y',alpha=.15)
axes[0].set_ylabel('Expected hiding probability')
axes[1].legend(loc='lower right')
save(fig,'mask_rates')

fig,ax=plt.subplots(figsize=(11,3.2));ax.set(xlim=(0,11),ylim=(0,3.6));ax.axis('off')
box(ax,0,1.2,2.0,1.1,'Values + category\nencoding + mask\n+ missingness')
box(ax,2.6,1.2,1.3,1.1,'MLP\n256 → 128',TEAL)
box(ax,4.6,1.2,1.4,1.1,'Embedding\n64 values',INK)
box(ax,7.0,2.1,3.6,1.0,'During pretraining:\ndecoder + typed reconstruction',PALE)
box(ax,7.0,.3,3.6,1.0,'After pretraining:\nknown classifier + prototypes',GOLD)
for a,b in [((2,1.75),(2.6,1.75)),((3.9,1.75),(4.6,1.75)),((6,1.95),(7,2.6)),((6,1.5),(7,.8))]:arrow(ax,a,b)
save(fig,'architecture')

rng=np.random.default_rng(29)
fig,ax=plt.subplots(figsize=(9.5,3.8))
for center,color,name in [((-2,0),TEAL,'Benign'),((.5,1.2),GOLD,'Known attack A'),((1,-1.3),GRAY,'Known attack B')]:
    xx=rng.normal(center,.35,size=(55,2))
    ax.scatter(xx[:,0],xx[:,1],s=15,c=color,alpha=.6,label=name)
    ax.scatter(*center,marker='X',s=140,c=color,edgecolor='white',zorder=5)
    ax.add_patch(Ellipse(center,1.8,1.8,fill=False,ls='--',edgecolor=color))
unknown=rng.normal((4,.2),.28,size=(22,2));ax.scatter(unknown[:,0],unknown[:,1],c=RED,marker='^',s=30,label='Unfamiliar pattern')
ax.annotate('Far from every\nknown prototype',xy=(3.7,.2),xytext=(2.8,1.7),arrowprops=dict(arrowstyle='->',color=INK),color=INK)
ax.set(xticks=[],yticks=[],xlabel='Illustrative embedding axis',ylabel='Illustrative embedding axis',title='Schematic only: these are not learned embeddings or benchmark results')
ax.legend(loc='lower left',ncol=2,fontsize=9)
save(fig,'embedding')

fig,ax=plt.subplots(figsize=(11,2.6))
for i,(fraction,text) in enumerate([(.01,'1%: about 20,000 labeled records'),(.1,'10%: about 200,000 labeled records'),(1,'100%: up to 2,000,000 labeled records')]):
    ax.barh(2-i,1,color=PALE,height=.5)
    ax.barh(2-i,fraction,color=TEAL,height=.5)
    ax.text(1.03,2-i,text,va='center',fontsize=11,color=INK)
ax.set(xlim=(0,2.5),yticks=[],xticks=[0,.5,1],xticklabels=['0','50%','100%'])
for spine in ax.spines.values():spine.set_visible(False)
ax.set_title('Nested subsets of the same capped pool; counts shown are maxima/examples')
save(fig,'budgets')

fig,ax=plt.subplots(figsize=(11,3.6));ax.set(xlim=(0,11),ylim=(0,4));ax.axis('off')
box(ax,0,1.5,1.8,1.1,'Verified\npreparation')
box(ax,2.35,1.5,1.8,1.1,'Known-only\nholdout caches',TEAL)
box(ax,4.8,2.5,1.7,1.0,'GPU pilot\n+ tests',GOLD)
box(ax,7.0,2.5,1.8,1.0,'60 GPU\npipelines',INK)
box(ax,4.8,.4,4.0,1.0,'9 CPU Isolation Forest fits',GRAY)
box(ax,9.3,1.5,1.65,1.1,'Collect\nresults',TEAL)
for a,b in [((1.8,2.05),(2.35,2.05)),((4.15,2.25),(4.8,3)),((4.15,1.8),(4.8,.9)),((6.5,3),(7,3)),((8.8,3),(9.3,2.3)),((8.8,.9),(9.3,1.8))]:arrow(ax,a,b)
ax.text(5.5,.03,'Kaggle: two workers per GPU chunk; separate CPU baselines. Planned pipelines are not completed fits.',ha='center',fontsize=11,color=INK)
save(fig,'jobs')
print(f'Created {len(list(OUT.glob("*.pdf")))} explanatory vector figures.')
