"""Matched third-cell scans, using the verified P62 panels and width records."""
from argparse import ArgumentParser
from io import BytesIO
import csv
from pathlib import Path
import numpy as np
import plots6 as s
from plots6 import plt
from common6 import R,load,hashfile,sha,digest,require

OUT=Path(__file__).parent/'results'


def rows(collection,folder,pattern):
    receipt=load(R/'extension/third_peak'/(collection+'.json'))
    rep=receipt['report']
    require(receipt['stamp']==digest(rep),'P62 receipt')
    for f in sorted((OUT/folder).glob(pattern+'.csv')):
        require(hashfile(f)==rep['tables'][f.stem]['sha256'],f.name)
        with f.open()as stream:yield from csv.DictReader(stream)


def chart():
    panels=[r for r in rows('common_summary','comparison','panels') if r['family']=='b']
    pairs=list(rows('common_summary','comparison','same_mask_effects'))
    windows={(r['risk'],r['line']):int(r['minimum'])for r in rows('breadth','breadth','windows*')
             if r['panel']=='public'and r['rule']=='minimum_width'and float(r['threshold'])==.04 and r['found']=='1'}
    require(len(panels)==15 and len(pairs)==675,'P62 list')
    bins=[r['value']for r in panels]
    x=np.arange(len(bins))
    fig,(a,b)=plt.subplots(2,1,figsize=(13.6,8),gridspec_kw={'height_ratios':[2.3,1]})
    fig.subplots_adjust(left=.095,right=.967,top=.765,bottom=.245,hspace=.32)
    s.heading(fig,'第三格能否在次高格占优时继续带来提升？','E006     /     P62     ·     225 个风险函数     ·     每档 45 个可比背景')
    for ax in (a,b):
        ax.set_xlim(-.5,len(bins)-.5)
        ax.grid(axis='y')
        ax.axvspan(6.55,7.45,color=s.SEA,zorder=-1)
    a.set_xticks([])
    a.set_ylabel('三库最低胜率（%）')
    a.axhline(50,color=s.MUTE,ls='--',lw=1)
    for k,c,label in [('primary_peak',s.INDIGO,'原 24 项'),('public_peak',s.TEAL,'加六项'),('wide',s.ORANGE,'加六项，三门且宽度至少 0.04')]:
        v=[]
        for p in panels:
            z=max([windows.get((r['risk'],r['line']),0)for r in pairs if r['b']==p['value']]) if k=='wide' else p[k]
            v.append(float(z)/20 if z else np.nan)
        a.plot(x,v,marker='o',color=c,lw=2,label=label)
        top=int(np.nanargmax(v))
        a.annotate(f'{v[top]:.2f}',(top,v[top]),xytext=(0,8 if k!='wide' else -16),
                   textcoords='offset points',ha='center',color=c,weight='bold')
    a.set_ylim(40,67)
    a.legend(ncol=3,loc='lower left',bbox_to_anchor=(.0,1.01),frameon=False)
    for j,key in enumerate(bins):
        match=[r for r in pairs if r['b']==key and r['new_public_peak'] and r['parent_public_peak']]
        n=sum(int(r['new_public_peak'])>int(r['parent_public_peak']) for r in match)
        b.bar(j,len(match),color=s.GRIDLINE,width=.58)
        b.bar(j,n,color=s.TEAL,width=.58)
        if match:b.text(j,n+1,str(n),ha='center',va='bottom',color=s.INK)
    b.set_ylabel('背景数')
    b.set_yticks([0,15,30,45])
    b.set_xticks(x,[f'{float(s):g}' for s in bins],rotation=20)
    fig.text(.06,.112,'横轴为 b，各档等距。上图每档分别取峰，缺口表示没有合格点。浅绿带是 复现 P57 的 b = 0。',color=s.INK,fontsize=10.5)
    fig.text(.06,.056,'下图固定 a、g 和高侧动作。灰色为两侧都有完整点的背景数，深绿为加六项后峰值超过 b = 0 的背景数。',color=s.MUTE,fontsize=10.)
    return fig


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('--preview',action='store_true')
    a.add_argument('--verify',action='store_true')
    arg=a.parse_args()
    s.configure()
    fig=chart()
    dest=R/'tmp/p62-comparison' if arg.preview else OUT
    dest.mkdir(parents=True,exist_ok=True)
    buf=BytesIO()
    fig.savefig(buf,format='svg',metadata={'Date':None,'Creator':'VTC Research / E006'})
    f=dest/'comparison.svg'
    raw=buf.getvalue()
    if arg.verify or f.exists():require(f.read_bytes()==raw,'P62 identical chart')
    else:
        with f.open('xb')as fp:fp.write(raw)
    if arg.preview:fig.savefig(f.with_suffix('.png'),dpi=110)
    print('P62',sha(raw))
    plt.close(fig)
