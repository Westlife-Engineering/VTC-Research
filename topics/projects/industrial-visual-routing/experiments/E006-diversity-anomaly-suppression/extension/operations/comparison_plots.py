"""Crossed actions. Compare the primary objective with a common static panel."""
from argparse import ArgumentParser
from pathlib import Path
from io import BytesIO
import csv
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import plots6 as s
from plots6 import plt
from common6 import load,require,R,digest,hashfile,sha

STUDIES={'P47':('dual_scale','两种视觉集中度'),'P48':('suppression_mixture','抑制与分布风险'),
         'P49':('low_crossing','低风险动作'),'P50':('tail_width','异常尾部宽度')}


def read(stage):
    name=STUDIES[stage][0]
    root=R/'extension'/name
    public=Path(__file__).resolve().parents[1]/name/'results'
    mark=load(root/'common_summary.json')
    f=public/'comparison'/'panels.csv'
    require(mark['stamp']==digest(mark['report'])and mark['report']['stage']==stage and
            hashfile(f)==mark['report']['tables']['panels']['sha256'],'comparison source')
    with f.open()as fp:rows=[r for r in csv.DictReader(fp)if r['scope']=='deployable']
    return public,rows


def peaks(ax,rows,labels,headline,rt=0):
    ax.set_title(headline,loc='left',pad=15,fontsize=11.5)
    xs=np.arange(len(labels))
    ax.axhline(50,ls=':',lw=1.1,color=s.ORANGE)
    ax.grid(axis='y')
    for field,color,key in [('primary_peak',s.BLUE,'24 项'),('public_peak',s.TEAL,'24 项与六个固定动作')]:
        ys=np.array([float(r[field])/20 if r[field]else np.nan for r in rows])
        ax.plot(xs,ys,lw=1.6,color=color,label=key,marker='o',ms=4)
        if np.isfinite(ys).any():
            i=np.nanargmax(ys)
            ax.text(i,ys[i]+1.35,'%.2f'%ys[i],ha='center',fontsize=9,color=color)
    ax.set_ylim(max(0,ax.get_ylim()[0]-2.5),ax.get_ylim()[1]+2.5)
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_xticks(xs,labels,fontsize=8.3,rotation=rt,ha='right'if rt else 'center')


def axis(stage,rows):
    def get(k):return [r for r in rows if r['family']==k]
    fig,(a,b)=plt.subplots(1,2,figsize=(14.,6.45),gridspec_kw=dict(width_ratios=[1.35,1]))
    fig.subplots_adjust(left=.068,right=.973,top=.745,bottom=.295,wspace=.24)
    s.heading(fig,'加入相同的六个动作后，哪些设置仍能过半？','E006     /     '+stage+'      ·      '+STUDIES[stage][1])
    if stage!='P50':
        rs=get('risk')
        peaks(a,rs,[r['value']for r in rs],'各风险轴的三库最低保持率峰值',45)
    else:
        rs=sorted(get('k'),key=lambda r:float(r['value']))
        peaks(a,rs,[r['value']for r in rs],'各尾部宽度 k 的三库最低保持率峰值，0 为未混合端点',30)
    if stage=='P47':
        peaks(b,get('line'),['LR·FR·3','LR·FR·5','LR·FO·3','LR·FO·5','FO·FR·3','FO·FR·5','FO·FO·3','FO·FO·5'],
              '分三支读动作，低风险、集中、分散',37)
    elif stage=='P48':
        rs=get('B')
        peaks(b,rs,[r['value'].replace('A5_side_','A5·') for r in rs],'分散高风险动作 B',40)
    elif stage=='P49':
        rs=get('mask')
        peaks(b,rs,['0','.35','.4','.42','.425','.43','.435','.4357','.44','.445','.45','.46','.475','.5','1'],'CP31 门的实测阈值',42)
    else:
        rs=sorted(get('alpha'),key=lambda r:float(r['value']))
        peaks(b,rs,[r['value']for r in rs],'混合权重 α 的实测档位',40)
    h,l=a.get_legend_handles_labels()
    fig.legend(h,l,loc='lower left',bbox_to_anchor=(.055,.085),ncol=2,fontsize=9.3,frameon=False)
    fig.text(.067,.052,'同库同次胜过整组才计一次，按每库 2,000 次中的最低比例取峰。两条线分别取最优位置。空位表示无原样完整结果。只含三库共用的可执行条件。',fontsize=9.1,color=s.MUTE)
    return fig


def bands(rows):
    m=[r for r in rows if r['family']=='mask'][16:]
    require([int(r['value'])for r in m]==list(range(16,112)),'P47 band order')
    fig,(a,b)=plt.subplots(1,2,figsize=(14.4,7.4))
    fig.subplots_adjust(left=.151,right=.97,top=.78,bottom=.20,wspace=.13)
    s.heading(fig,'用 CP30 细分 CP31 边界时，增益集中在哪些带宽？','E006     /     P47      ·      两个尺度的交叉')
    for k,(ax,key,label) in enumerate([(a,'primary_peak','对照 24 项'),(b,'public_peak','再加入共同的六个固定动作')]):
        z=np.array([int(r[key])/20 if r[key]else np.nan for r in m]).reshape(6,8,2).transpose(0,2,1).reshape(12,8)
        ax.imshow(z,cmap='BrBG',norm=TwoSlopeNorm(vmin=38,vcenter=50,vmax=57),aspect='auto')
        ax.set_title(label,loc='left',fontsize=11.5,pad=13)
        ax.set_xticks(range(8),['.25','.30','.325','.35','.36','.37','.40','.45'],fontsize=9)
        ax.set_xlabel('CP30 阈值',labelpad=8)
        ax.set_yticks(range(12),[n+'    '+c if k==0 else c for n in
                ('.435 – .44','.435 – .4357','.4357 – .44','.43 – .445','.425 – .45','.40 – .47')for c in ('≥','<')],fontsize=9.5)
        for j in range(1,11,2):ax.axhline(j+.5,color='white',lw=2)
        for (i,j),v in np.ndenumerate(z):
            ax.text(j,i,'—'if np.isnan(v)else f'{v:.2f}',fontsize=8.4,ha='center',va='center',
                    color='white'if v>54.1 or v<41.6 else s.INK)
    fig.text(.062,.072,'格内为三库最低保持率峰值（%）。每两行对应一段 CP31 范围，带内按行首比较符号决定是否走集中动作，带外保持固定。',fontsize=9.2,color=s.MUTE)
    fig.text(.062,.035,'区间左闭右开，.4357 为 .435696935861624 的简写。每格在相同的 13 个风险信号和 8 组动作上取最优值。',fontsize=9.2,color=s.MUTE)
    return fig


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=STUDIES)
    p.add_argument('--preview',action='store_true')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    folder,rows=read(a.stage)
    out=R/'tmp'/(a.stage.lower()+'-comparison') if a.preview else folder
    out.mkdir(parents=True,exist_ok=True)
    s.configure()
    figures=[('comparison',axis(a.stage,rows))]
    if a.stage=='P47':figures.append(('bands',bands(rows)))
    for key,fig in figures:
        f=out/(key+'.svg')
        buf=BytesIO()
        fig.savefig(buf,format='svg',metadata={'Date':None,'Creator':'VTC Research / E006'})
        raw=buf.getvalue()
        if a.verify or f.exists():require(f.read_bytes()==raw,'comparison plot changed')
        else:
            with f.open('xb')as fp:fp.write(raw)
        if a.preview:fig.savefig(f.with_suffix('.png'),dpi=116)
        print(key,sha(raw),flush=True)
        plt.close(fig)
