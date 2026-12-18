"""P29c. Frontiers and the empirical retention of raw advantages under matched resampling."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from functools import lru_cache
import csv
import numpy as np
import plots6 as st
from plots6 import plt
from common6 import R,sha,hashfile,load,require
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

OUT=Path(__file__).resolve().parent/'results'
CERT=R/'extension/tri_frontier/summaries/accepted.json'
TEMP=R/'tmp/tf_chart'
DS=('VisA','MVTec','KSDD2')
PAL=(st.INDIGO,st.TEAL,st.GOLD)


@lru_cache(None)
def units(key):
    require(hashfile(CERT)=='f8d8d23c36cb79c5f08e9000543c92575ad34cdd3d7cfa45865c970f540f81e4','stats sources')
    files=load(CERT)['tables']
    result=[]
    for k,s in sorted(files.items()):
        if k==key+'.csv'or k.startswith(key+'/part-'):
            path=OUT/k
            require(hashfile(path)==s['sha256'],'csv identity')
            with path.open()as f:
                z=list(csv.DictReader(f))
                require(len(z)==s['rows'],'row count')
                result.extend(z)
    require(result,'empty data')
    return result


def axis(ax):
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,colors=st.MUTE)
    ax.grid(axis='x',color=st.GRIDLINE,lw=.65)


def title(fig,head,body):
    fig.text(.071,.917,head,color=st.INK,fontsize=18,fontweight='bold')
    fig.text(.071,.861,body,color=st.MUTE,fontsize=11)


def figure():
    rows=units('combined')
    refs=units('comparison')
    fig=plt.figure(figsize=(13.2,6.7))
    title(fig,'How often does the same policy retain its advantage?',
          '28,029 selected settings    /    2,000 paired draws per dataset    /    each draw recalibrates all methods')
    ax=fig.add_axes([.077,.23,.385,.495])
    axis(ax)
    for j,(key,name)in enumerate([('best24','24 controls'),('best21','21 controls'),('AP192','AP192 only')]):
        score=np.array([int(r['min_'+key])/20 for r in rows])
        v,y=np.unique(score,return_counts=True)
        n=np.cumsum(y[::-1])[::-1]/len(rows)
        ax.step(np.r_[0,v,100],np.r_[1,n,0],where='pre',color=PAL[j],label=name,lw=2)
    ax.axvline(50,ls='--',color=st.MUTE,lw=.85)
    ax.set_xlim(0,100)
    ax.set_ylim(-.02,1.04)
    ax.set_xlabel('Minimum retention required on each dataset (%)',labelpad=10)
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_title('Share of settings reaching the threshold',loc='left',fontsize=12,fontweight='bold',pad=15)
    ax.legend(loc='lower left',bbox_to_anchor=(0,-.39),ncol=3,frameon=False,fontsize=9,handlelength=1.5)
    a=fig.add_axes([.655,.23,.273,.495])
    axis(a)
    a.set_title('Best minimum against all 24 (%)',loc='left',fontsize=12,fontweight='bold',pad=15)
    order=[('all','All policies'),('own_three_drop','Own 3 actions, slack'),('two','2 actions'),
           ('control','Includes a control'),('four','Beats 4 reductions'),('single_factor','One component')]
    for i,(group,_)in enumerate(order):
        pair=[next(r for r in refs if r['group']==group and r['kind']==k and r['opponent']=='best24')for k in ('alarm','joint')]
        q=[int(r['minimum_best'])/20 for r in pair]
        for j,x in enumerate(q):
            yy=i+(j-.5)*.30
            a.hlines(yy,0,x,lw=2.4,color=PAL[j],alpha=.48)
            a.scatter(x,yy,s=30,c=PAL[j],label=('4 objectives','7 objectives')[j]if i==0 else None)
            a.text(x+1.1,yy,'%.2f'%x,ha='left',va='center',fontsize=8.4,color=PAL[j])
    a.set_yticks(range(len(order)),[r[1]for r in order])
    a.set_ylim(len(order)-.5,-.5)
    a.set_xlim(0,58)
    a.set_xticks(range(0,51,10))
    a.legend(loc='lower center',bbox_to_anchor=(.5,-.39),ncol=2,frameon=False,fontsize=9)
    return fig


def controls():
    main=max(units('combined'),key=lambda r:int(r['min_best24']))
    fig=plt.figure(figsize=(13.2,8.5))
    title(fig,'TF08071 clears individual comparisons more often than all 24 together',
          'Each mark shows the fraction of matched draws beating one comparator. The last row requires every comparator in that draw.')
    for j,d in enumerate(DS):
        a=fig.add_axes([.182+j*.274,.141,.237,.628])
        axis(a)
        z=next(r for r in units('paired/'+d)if r['arm']==main[d+'_arm'])
        kv=[(k[6:],int(v)/20)for k,v in z.items()if k.startswith('beats_')]
        names,values=zip(*kv)
        a.set_title(d,loc='left',pad=11,fontsize=12,fontweight='bold',color=PAL[j])
        a.set_ylim(25.8,-1.1)
        a.set_xlim(38,103)
        a.set_xticks([40,60,80,100])
        a.set_yticks(list(range(24))+[25],list(names)+['All 24']if j==0 else ['']*25,fontsize=8.1)
        for i,(name,v)in enumerate(kv):
            a.hlines(i,40,v,color=st.GRIDLINE,lw=.7)
            a.scatter(v,i,c=PAL[j],s=17)
            if v==min(values):
                a.text(v-1.8,i,'%.2f%%'%v,ha='right',va='center',fontsize=8,color=PAL[j])
        a.axhline(24,color=st.GRIDLINE)
        v=int(z['best24'])/20
        a.scatter(v,25,c=st.INK,s=32,marker='D')
        a.text(v+2.2,25,'%.2f%%'%v,fontweight='bold',va='center',fontsize=10,color=st.INK)
    fig.text(.071,.042,'VisA and MVTec require more micro detections, no more false alarms and no lower macro AUROC. KSDD2 requires higher AP.',color=st.MUTE,fontsize=10)
    return fig


def save(preview,verify):
    st.configure()
    for name,fn in [('frontiers',figure),('controls',controls)]:
        fig=fn()
        buf=BytesIO()
        fig.savefig(buf,format='svg',metadata={'Date':None,'Creator':'VTC Research / E006','Title':'P29c | '+name})
        raw=buf.getvalue()
        dest=(TEMP if preview else OUT)/(name+'.svg')
        if preview:
            TEMP.mkdir(exist_ok=True,parents=True)
            fig.savefig(TEMP/(name+'.png'),dpi=115)
            dest.write_bytes(raw)
        elif verify or dest.exists():
            require(dest.read_bytes()==raw,'plot drift')
        else:
            with dest.open('xb')as f:
                f.write(raw)
        print(dest,sha(raw),flush=True)
        plt.close(fig)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--preview',action='store_true')
    ap.add_argument('--verify',action='store_true')
    a=ap.parse_args()
    save(a.preview,a.verify)
