"""P60 paired diagnostic. Show all 14 rules in the same order and all eight contexts."""
from argparse import ArgumentParser
from io import BytesIO
import csv
from pathlib import Path
import numpy as np
import plots6 as s
from plots6 import plt
from common6 import R,load,hashfile,sha,digest,require

OUT=Path(__file__).parent/'results'
names=['96 ≥ 2','96 ≥ 3','96 ≥ 4','96 < 2','96 = 2','96 = 3','96 = 4','96 ∈ [2,3]',
       '180 ≥ 4','41 < 1','170 ≥ 3','15 ≥ 1','154 ≥ 4','密度差']


def read():
    stamp=load(R/'extension/matched_exchange/summary.json')
    rep=stamp['report']
    require(stamp['stamp']==digest(rep),'signed P60')
    rows=[]
    for k,v in sorted(rep['tables'].items()):
        if not k.startswith('matched'):continue
        f=OUT/(k+'.csv')
        require(hashfile(f)==v['sha256'],'matches recorded table')
        with f.open()as fp:rows.extend(csv.DictReader(fp))
    require(len(rows)==rep['sizes']['matched'],'all 8 x 14 x 3 x 2 x 2 x 4')
    used=[r for r in rows if r['panel']=='public'and r['kind']=='strata'and r['group']=='floor']
    keys=list(dict.fromkeys(v['rule']for v in used))
    mat=np.full((3,14,8),np.nan)
    for v in used:
        slot=('joint','cal','test').index(v['mode']),keys.index(v['rule']),int(v['context'])
        require(np.isnan(mat[slot]),'one context')
        mat[slot]=int(v['real'])-int(v['median'])
    require(np.isfinite(mat).all()and keys==['96ge2','96ge3','96ge4','96lt2','96eq2','96eq3','96eq4',
            '96in23','180ge4','41lt1','170ge3','15ge1','154ge4','density'],'rule order')
    return mat


def chart():
    q=read()
    fig,(a,b)=plt.subplots(1,2,figsize=(14,8.8),gridspec_kw={'width_ratios':(1.25,1)})
    fig.subplots_adjust(left=.115,right=.965,top=.81,bottom=.19,wspace=.14)
    s.heading(fig,'换相同数量的图，实际换到哪些图有多重要？','E006     /     P60     ·     保持产品、分区和两种风险分层内的切换数量')
    a.set_title('真实规则减去 127 次同频重排的中位数     ·     同时换校准和测试',loc='left',pad=14,fontsize=10.8)
    lim=np.max(np.abs(q[0]))
    a.imshow(q[0],cmap='BrBG',vmin=-lim,vmax=lim,aspect='auto')
    a.set_xticks(range(8),[f'{i}'for i in range(8)])
    a.set_yticks(range(14),names)
    a.set_xlabel('背景编号（见方案）',labelpad=9)
    for (i,j),v in np.ndenumerate(q[0]):
        a.text(j,i,f'{v:+.0f}',ha='center',va='center',fontsize=9,color=s.INK if abs(v)<lim*.56 else 'white')
    b.set_title('八个背景的差值中位数     ·     同一规则分三种切法',loc='left',fontsize=10.8,pad=14)
    for i,(tag,c) in enumerate(zip(('两侧','仅校准','仅测试'),(s.BLUE,s.ORANGE,s.TEAL))):
        y=np.arange(14)+(i-1)*.19
        x=np.median(q[i],axis=1)
        b.hlines(y,0,x,lw=1.45,color=c)
        b.scatter(x,y,color=c,edgecolor='white',s=41,label=tag,zorder=3)
    b.set_ylim(13.5,-.5)
    b.set_yticks([])
    b.axvline(0,color=s.INK,lw=.9)
    b.grid(axis='x')
    b.set_xlabel('三库最低胜次之差（每库 2,000 抽）',labelpad=9)
    b.legend(loc='upper center',ncol=3,bbox_to_anchor=(.5,-.112),frameon=False)
    fig.text(.086,.043,'均在原 24 项外加六个固定对照。正数表示真实规则更高。单侧换路只作机制诊断，八个背景共享图像。',fontsize=10,color=s.MUTE)
    return fig


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('--preview',action='store_true')
    a.add_argument('--verify',action='store_true')
    arg=a.parse_args()
    s.configure()
    fig=chart()
    dest=R/'tmp/p60-comparison' if arg.preview else OUT
    dest.mkdir(parents=True,exist_ok=True)
    buf=BytesIO()
    fig.savefig(buf,format='svg',metadata={'Date':None,'Creator':'VTC Research / E006'})
    f=dest/'comparison.svg'
    raw=buf.getvalue()
    if arg.verify or f.exists():require(f.read_bytes()==raw,'P60 identical chart')
    else:
        with f.open('xb')as fp:fp.write(raw)
    if arg.preview:fig.savefig(f.with_suffix('.png'),dpi=110)
    print('P60',sha(raw))
    plt.close(fig)
