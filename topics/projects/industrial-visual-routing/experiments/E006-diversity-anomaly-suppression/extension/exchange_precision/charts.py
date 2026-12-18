"""P21g. Per-edit AP and its distribution conditional on the failing low-side margin."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import csv
import numpy as np
from common6 import R,hashfile,sha,require
import plots6 as st
from plots6 import plt

OUT=Path(__file__).resolve().parent/'results'
PRE=R/'tmp/ep_chart'
LEVELS=('1','2','4','8','exact')
COHORTS=('all','without_557','without_958','without_557_958')


def draw(preview,verify):
    st.configure()
    require(hashfile(OUT/'tables.json')=='782b2ed706d85ee80adccde6a4008d186398e61325f2a273eed38063ce665ccc','receipt')
    src=OUT/'attribution_low_ap_lost/scale.csv'
    import json
    with (OUT/'tables.json').open()as f:
        entries=json.load(f)['csv']
    require(entries[str(src.relative_to(OUT))]['sha256']==hashfile(src),'source')
    with src.open()as f:
        rows={(r['cohort'],r['matching'],r['precision'],r['weighting']):r for r in csv.DictReader(f)
               if r['truth']=='other' and r['quantity']=='low_L-U'}
    fig=plt.figure(figsize=(12.8,6.5))
    fig.text(.088,.917,'Two repeated images change the low-risk AP decomposition',fontsize=17,color=st.INK,fontweight='bold')
    fig.text(.088,.854,'KSDD2    /    21 weight policies    /    exchanges of non-micro defects where the low-risk AP advantage disappears',
             fontsize=10.5,color=st.MUTE)
    left=fig.add_axes([.088,.244,.36,.47])
    right=fig.add_axes([.591,.244,.36,.47])
    for ax in (left,right):
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=st.GRIDLINE,lw=.75)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=st.MUTE,pad=6)
    x=np.arange(5)
    for weight,color,desc in [('pair_equal',st.INDIGO,'Equal per pair'),('low_equal',st.TEAL,'Equal per low-risk image')]:
        for precision,ls in [('original','-'),('rounded','--')]:
            y=[float(rows['all',k,precision,weight]['rate_abs_retained_gt_abs_direct'])*100 for k in LEVELS]
            left.plot(x,y,ls,color=color,marker='o',ms=5,lw=1.55,label=desc if ls=='-' else None)
    left.set_title('Larger absolute effect from other defects (%)',color=st.INK,fontweight='bold',loc='left',fontsize=11.5,pad=15)
    left.set_xticks(x,['1 bin','2 bins','4 bins','8 bins','Exact tie'])
    left.set_ylim(20,73)
    left.set_yticks([20,30,40,50,60,70])
    left.axhline(50,color=st.MUTE,lw=.85)
    left.legend(frameon=False,bbox_to_anchor=(.5,-.146),loc='upper center',fontsize=9,ncol=2,columnspacing=1.2)
    names=['All pairs','Drop 557','Drop 958','Drop both']
    y0=np.arange(4)
    q=[rows[c,'exact','original','pair_equal']for c in COHORTS]
    for j,(name,color,label)in enumerate([('mean_direct',st.INDIGO,'Exchanged defects'),('mean_retained',st.GOLD,'Other defects')]):
        z=np.array([float(r[name])*100 for r in q])
        right.bar(y0+(j-.5)*.31,z,width=.292,color=color,label=label)
    right.set_title('Mean change in the AP gap on exact ties (pp)',color=st.INK,fontweight='bold',loc='left',fontsize=11.5,pad=15)
    right.set_xticks(y0,[k+'\nn = '+v['condition_comparisons'] for k,v in zip(names,q)])
    right.set_ylim(-.62,0)
    right.legend(loc='upper center',frameon=False,bbox_to_anchor=(.5,-.19),ncol=2,fontsize=9)
    fig.text(.088,.036,'Solid lines and bars use the original scores. Dashed lines use scores rounded to 1/8. Bars weight pairs equally. Counts include repeated policies.',color=st.MUTE,fontsize=9.3)
    buf=BytesIO()
    fig.savefig(buf,format='svg',metadata={'Date':None,'Title':'P21g | Low-side AP','Creator':'VTC Research / E006'})
    raw=buf.getvalue()
    dest=(PRE if preview else OUT)/'ap_changes.svg'
    if preview:
        PRE.mkdir(exist_ok=True,parents=True)
        fig.savefig(PRE/'ap_changes.png',dpi=120)
        dest.write_bytes(raw)
    elif verify or dest.exists():
        require(dest.read_bytes()==raw,'SVG')
    else:
        with dest.open('xb')as f:
            f.write(raw)
    plt.close(fig)
    print(dest,sha(raw))


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--verify',action='store_true')
    arg=cli.parse_args()
    draw(arg.preview,arg.verify)
