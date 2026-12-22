"""Offline figures. Read only released aggregate tables."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from seven import ALL, OUT, AVERAGE, COLUMNS
from stats import ARM_NAMES

mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,'axes.titleweight':'bold'})
INK='#162F44'
GRAY='#536678'
COLORS={'V':'#637587','F':'#CF5707','D':'#146AB0','S':'#008471'}
TASKS=(*ALL,AVERAGE)
LABELS=['Anomaly\ndetection','Defect\nclassification','Defect\nlocalization','Defect\ndescription',
        'Defect\nanalysis','Object\nclassification','Object\nanalysis','Seven-task\nmean']
SHORT=['Detection','Defect class','Location','Description','Defect analysis','Object class','Object analysis','Mean']
SOURCES=['MVTec-AD','MVTec-LOCO','VisA','GoodsAD','ALL']


def title(fig, headline, sub):
    fig.text(.03,.947,headline,fontsize=17,weight='bold',color=INK)
    fig.text(.03,.897,sub,fontsize=10.5,color=GRAY)


def save(fig,name,foot):
    dest=OUT/'figures'
    dest.mkdir(exist_ok=True)
    fig.text(.03,.035,foot,fontsize=9.5,color=GRAY)
    for ext in ('png','pdf'):
        fig.savefig(dest/(name+'.'+ext),dpi=185,facecolor='white')
    plt.close(fig)


def heat(ax,x,rows,cols,cmap,limits,signed=False):
    img=ax.imshow(x,cmap=cmap,vmin=limits[0],vmax=limits[1],aspect='auto')
    ax.set_xticks(range(len(cols)),cols,fontsize=9.5)
    ax.set_yticks(range(len(rows)),rows)
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (i,j),value in np.ndenumerate(x):
        r,g,b,_=img.cmap(img.norm(value))
        ax.text(j,i,format(value,'+.2f' if signed else '.2f'),ha='center',va='center',
                color='white' if .299*r+.587*g+.114*b<.54 else '#0E2131',
                weight='bold' if j==len(cols)-1 else 'normal')
    ax.axvline(len(cols)-1.5,color='white',lw=3)
    return img


def overview():
    t=pd.read_csv(OUT/'official_scores.csv')
    t=t[t.source=='ALL'].set_index('arm').loc[list(ARM_NAMES)]
    b=pd.read_csv(OUT/'main_results.csv').set_index('arm')
    fig,ax=plt.subplots(figsize=(13.4,7.8))
    fig.subplots_adjust(left=.15,bottom=.11,top=.79,right=.92)
    title(fig,'MMAD  ·  Seven tasks across eleven configurations',
          '39,670 questions per configuration   /   four sources weighted equally   /   accuracy (%)   /   darker is higher')
    labels=[f'{a}     {b.loc[a,"reference_tokens"]:3.0f} + {b.loc[a,"query_tokens"]:.0f}' for a in t.index]
    img=heat(ax,t[list(COLUMNS)].to_numpy(),labels,LABELS,'Blues',(20,95))
    for a,lab in zip(t.index,ax.get_yticklabels()):
        lab.set_color(COLORS[a[-1]])
        lab.set_fontfamily('DejaVu Sans Mono')
    for i in [1.5,4.5,7.5]:
        ax.axhline(i,color='white',lw=3)
    fig.colorbar(img,cax=fig.add_axes([.935,.11,.012,.68]))
    fig.text(.034,.809,'Arm    Ref + Query',weight='bold',color=INK)
    save(fig,'01_accuracy','V   Vanilla      F   Fourier      D   DivPrune      S   VisionSelector          |          Z   No reference      O   Full reference      C   Compressed reference')


def forest(ax, sets, n, ylabel, limit):
    ax.axvline(0,color='#637587',lw=1.1)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#DFE5EC',lw=.7)
    ax.set_yticks(range(n),ylabel if ylabel else ['']*n)
    ax.set_ylim(n-.58,-.58)
    ax.set_xlim(-limit,limit)
    ax.tick_params(axis='y',length=0,pad=8)
    ax.spines[['left','bottom']].set_visible(False)
    for i,(m,color,tab) in enumerate(sets):
        y=np.arange(n)+(i-(len(sets)-1)/2)*.19
        v,lo,hi=tab.T
        ax.errorbar(v,y,xerr=[v-lo,hi-v],fmt=m,ms=5.5,elinewidth=1.3,capsize=2,
                    color=color,mec='white',mew=.55)


def reference(pairs):
    sub=pairs[pairs.source=='ALL']
    fig,axes=plt.subplots(1,3,figsize=(14,8.6))
    fig.subplots_adjust(left=.18,bottom=.11,top=.78,right=.975,wspace=.1)
    title(fig,'Changing the normal reference  ·  Paired score differences',
          '39,670 matched questions   /   points and 95% image-bootstrap intervals   /   percentage points   /   positive favors the first setting')
    n=[f'{lab}   {v:,}' for lab,v in zip(SHORT,sub[sub.candidate.eq('O-V')].set_index('task').loc[list(TASKS),'n'])]
    marker=dict(zip('VFDS','osD^'))
    sel=sub[sub.comparison.isin(['O-Z','C-O','C-Z'])]
    limit=np.ceil(np.abs(sel[['ci95_low','ci95_high']].values).max()+.25)
    for i,(ax,key,label) in enumerate(zip(axes,['O-Z','C-O','C-Z'],
            ['O − Z   Full vs none','C − O   Compressed vs full','C − Z   Compressed vs none'])):
        sets=[]
        for m in ('VFDS' if i==0 else 'FDS'):
            g=sel[(sel.comparison==key)&sel.candidate.str.endswith(m)].set_index('task')
            sets.append((marker[m],COLORS[m],g.loc[list(TASKS),['estimate','ci95_low','ci95_high']].values))
        forest(ax,sets,8,n if i==0 else None,limit)
        ax.axhspan(6.5,7.5,color='#EBF1F5',zorder=-1)
        ax.set_title(label,pad=11)
    fig.legend([Line2D([],[],marker=marker[k],color=c,lw=1) for k,c in COLORS.items()],
               ['Vanilla','Fourier','DivPrune','VisionSelector'],ncol=4,loc='upper center',
               bbox_to_anchor=(.54,.89),frameon=False)
    save(fig,'02_reference','Detection balances normal and abnormal paths within each source. Intervals are pointwise. Shared references can couple query images.')


def sources(pairs):
    fig,axes=plt.subplots(2,1,figsize=(13,9.5))
    fig.subplots_adjust(left=.14,bottom=.095,top=.79,right=.91,hspace=.55)
    sub=pairs[pairs.candidate.str.endswith('F') & pairs.comparison.isin(['O-Z','C-O'])]
    limit=np.ceil(sub.estimate.abs().max())
    title(fig,'Fourier  ·  Reference effects by source',
          'Percentage points   /   orange favors the first setting, purple favors the second   /   bold column averages the seven tasks')
    for i,(ax,key,label) in enumerate(zip(axes,['O-Z','C-O'],['O − Z','C − O'])):
        g=sub[sub.comparison==key]
        x=g.pivot(index='source',columns='task',values='estimate').loc[SOURCES,list(TASKS)]
        n=g[g.task==AVERAGE].set_index('source').loc[SOURCES,'n']
        img=heat(ax,x.values,[f'{k}   {j:,}' for k,j in n.items()],LABELS,'PuOr_r',(-limit,limit),True)
        ax.text(-.125,1.08,label,transform=ax.transAxes,fontsize=13,weight='bold',color=INK)
        ax.axhline(3.5,lw=3,color='white')
    fig.colorbar(img,cax=fig.add_axes([.929,.095,.012,.695]))
    save(fig,'03_fourier_sources','Rows show question counts. ALL weights the four sources equally. Z uses 256 visual tokens, O uses 832 and C uses 512.')


def associations():
    a=pd.read_csv(OUT/'associations.csv')
    a=a[(a['subset']=='spatial')&(a.controls=='within')]
    fig,axes=plt.subplots(1,3,figsize=(14,6.7))
    fig.subplots_adjust(left=.18,bottom=.165,top=.735,right=.975,wspace=.13)
    title(fig,'Defect regions and correct answers  ·  Adjusted associations',
          'Abnormal queries only   /   change in accuracy (pp) per +0.10 in each predictor   /   descriptive slopes with HC1 intervals')
    labels=None
    for i,(ax,predictor,desc) in enumerate(zip(axes,['D','S','ratio'],
            ['DivPrune  ·  Cell coverage','VisionSelector  ·  Cell coverage','Fourier  ·  Residual ratio'])):
        sets=[]
        for setting,mark,col in zip('ZOC','osD',['#50616E','#006A84','#C34D04']):
            outcome=setting+'-'+('DSF'[i])
            t=a[(a.predictor==predictor)&(a.outcome==outcome)].set_index('task').loc[list(ALL[:5])]
            sets.append((mark,col,t[['slope_pp_per_0_1','hc1_low','hc1_high']].values))
            if i==0:
                labels=[f'{x}   {y:,}' for x,y in zip(SHORT,t.images)]
        limit=np.ceil(max(np.abs(s[2]).max() for s in sets)*1.08)
        forest(ax,sets,5,labels if i==0 else None,limit)
        ax.set_title(desc,pad=12)
    fig.legend([Line2D([],[],marker=k,color=c) for k,c,_ in sets],
               ['Z   No reference','O   Full','C   Compressed'],ncol=3,loc='upper center',
               bbox_to_anchor=(.55,.88),frameon=False)
    save(fig,'04_associations','Coverage is the fraction of mask-intersecting cells retained. Ratio compares mean feature RMS error inside vs outside those cells.\nControls include product × size strata, log area, log cell count and radial position. Panel scales differ. Associations do not establish causality.')


if __name__=='__main__':
    pairs=pd.read_csv(OUT/'paired_comparison.csv')
    pairs=pairs[pairs.parser=='fixed']
    overview()
    reference(pairs)
    sources(pairs)
    associations()
