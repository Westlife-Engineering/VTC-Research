"""P46. Show all six-control subsets and the two observed CP31 levels."""
from argparse import ArgumentParser
import csv
from io import BytesIO
from pathlib import Path
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import plots6 as s
from plots6 import plt
from common6 import load,require,R,digest,hashfile,sha

FOLDER=Path(__file__).resolve().parent/'results'


def read(key):
    rec=load(R/'extension/fixed_static/explain.json')
    f=FOLDER/(key+'.csv')
    require(rec['stamp']==digest(rec['report'])and hashfile(f)==rec['report']['tables'][key]['sha256'],'P46 evidence')
    with f.open()as fp:return list(csv.DictReader(fp))


def subsets():
    fig,(a,b)=plt.subplots(1,2,figsize=(14.,7.3))
    fig.subplots_adjust(left=.104,right=.975,top=.77,bottom=.205,wspace=.22)
    s.heading(fig,'相同的额外对照，怎样改变三库最低保持率？','E006     /     P46      ·      64 个附加条件')
    for k,(key,ax,name)in enumerate([('P35',a,'早期双门'),('P43',b,'混合风险')]):
        q={int(x['mask']):int(x['min_high'])/20 for x in read(key+'_subsets')if x['sample']=='all'}
        z=np.array([[q[i+8*j]for i in range(8)] for j in range(8)])
        ax.imshow(z,cmap='BrBG',norm=TwoSlopeNorm(vcenter=50,vmin=48.5,vmax=57),aspect='auto')
        ax.set_title(key+'  '+name+'     /     分组峰值（%）',loc='left',pad=14,fontsize=11)
        ax.set_xticks(range(8),['无','LR','FO','两者','FR','LR+FR','FO+FR','全选'],fontsize=9)
        ax.set_yticks(range(8),['无','原','3','原+3','5','原+5','3+5','全选'],fontsize=9)
        ax.set_xlabel('低档 LR、低档 FO、集中 FR',labelpad=9)
        if k==0:ax.set_ylabel('集中原覆盖、分散窗 3 与 5',labelpad=9)
        for (i,j),v in np.ndenumerate(z):
            ax.text(j,i,f'{v:.2f}',fontsize=8.9,ha='center',va='center',
                    color='white'if v<49.1 or v>54.2 else s.INK)
    fig.text(.05,.079,'每个格子在原 24 项上加入行与列选定的固定动作。左上为原对照，右下为六个动作全加。低档 LR 是 X_RO_2_LR，集中原覆盖是 X_OO_8_FO。',fontsize=9.2,color=s.MUTE)
    fig.text(.05,.039,'每格均允许独立选点。固定对照只在同库同次重抽内做交集，保留 2,000 次中的最低库比例。',fontsize=9.2,color=s.MUTE)
    return fig


def span():
    rows=[r for r in read('witnesses')if r['risk']=='TM0711']
    fig,(a,b)=plt.subplots(1,2,figsize=(13.75,6.15))
    fig.subplots_adjust(left=.074,right=.97,top=.735,bottom=.27,wspace=.23)
    s.heading(fig,'逐点过半的 35 处，合起来能否同时过半？','E006     /     P46      ·      TM0711 仅在两个 CP31 切点出现')
    colors=[s.BLUE,s.TEAL,s.ORANGE]
    for ax,cp in zip((a,b),sorted(set(r['cp']for r in rows))):
        a1=sorted((r for r in rows if r['cp']==cp),key=lambda x:int(x['state']))
        edges=[float(a1[0]['t_open'])]+[float(r['t_closed'])for r in a1]
        for j,d in enumerate(('VisA','MVTec')):
            y=[float(r[d+'_30'])/20 for r in a1]
            ax.stairs(y,edges,baseline=None,lw=2,color=colors[j],label=d)
        inter=next(r for r in read('intervals')if r['kind']=='run'and r['cp_low']==cp and r['risk']=='TM0711')
        ax.axhline(float(inter['intersection'])/20,c=colors[2],ls='--',lw=1.5,label='整段同抽的三库最低值')
        ax.axhline(50,ls=':',c=s.INK,lw=1)
        ax.grid(axis='y')
        ax.set_title(f'CP31 ≥ {float(cp):.7g}    ·    {len(a1)} 个状态',loc='left',pad=14,fontsize=11.4)
        ax.set_xticks([1.2,1.202,1.204,1.206,1.208,1.210])
        ax.tick_params(axis='x',labelsize=9)
        ax.set_xlim(1.1989,1.2104)
        ax.set_ylim(48.95,51)
        ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=1))
        ax.set_xlabel('风险阈值 t',labelpad=8)
    fig.legend(*a.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.089),frameon=False,ncol=3,fontsize=9.5)
    fig.text(.057,.053,'只画逐点过半位置。KSDD2 始终超过图中纵轴范围，整段交集仍达 60.85%。右侧全段的 MVTec 交集为 49.75%，两段一起要求时降至 49.25%。',fontsize=9.1,color=s.MUTE)
    return fig


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--preview',action='store_true')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    out=R/'tmp/p46-charts' if a.preview else FOLDER
    out.mkdir(parents=True,exist_ok=True)
    s.configure()
    for key,fn in (('subsets',subsets),('intervals',span)):
        fig=fn()
        f=out/(key+'.svg')
        buf=BytesIO()
        fig.savefig(buf,format='svg',metadata={'Date':None,'Creator':'VTC Research / E006'})
        raw=buf.getvalue()
        if a.verify or f.exists():require(f.read_bytes()==raw,'P46 plot changed')
        else:
            with f.open('xb')as fp:fp.write(raw)
        if a.preview:fig.savefig(f.with_suffix('.png'),dpi=116)
        print(key,sha(raw),flush=True)
        plt.close(fig)
