"""KSDD2 average precision, paired effect of answer-score resolution."""
import argparse
from pathlib import Path
import plots6 as ft
from plots6 import plt,np,csv_rows,Patch,Line2D,require,R

OUT=Path(__file__).resolve().parent/'results'


def resolution():
    rec={r['arm']:r for f in sorted(OUT.glob('decomposition_*.csv')) for r in csv_rows(f)}
    require(len(rec)==11186,'directional rows')
    x=[r for r in rec.values() if r['family']=='grid' and float(r['delta'])>0]
    require(len(x)==4003,'all nonzero grid pairs')
    fig,ax=plt.subplots(1,2,figsize=(13.2,6.6),gridspec_kw={'width_ratios':[1.,.96]})
    fig.subplots_adjust(top=.731,bottom=.185,left=.075,right=.956,wspace=.338)
    ft.heading(fig,'被拆开的同分组能影响“扣除均值后”的结论','E006    /    P21b      KSDD2    ·    AP 变化（百分点）')
    p=ax[0]
    kinds=['W_minus_L','R_minus_L','R_tie_only','rounded_R_minus_L']
    tags=['实际 W − L','扣均值 R − L','仅重排 W 同分组后减 L','归并后 R − L']
    for k,n,c,ls in zip(kinds,tags,[ft.INDIGO,ft.ORANGE,ft.TEAL,ft.MUTE],['-','-','--',':'],strict=True):
        z=np.array([50*(float(r[k])+float(rec[r['reverse']][k])) for r in x])
        p.plot(np.arange(1,len(z)+1)*100./len(z),np.sort(z),color=c,lw=2.,label=n,ls=ls)
    p.axhline(0,lw=.9,c='#94a9b7')
    p.set_title('4,003 个非零差正反组的双向平均',fontsize=12,pad=12)
    p.set_xlabel('按该指标排序后的百分位')
    p.set_xlim(0,100)
    p.grid(axis='y')
    p.legend(frameon=False,ncol=2,fontsize=9.2,loc='upper center',bbox_to_anchor=(.5,1.255))
    q=ax[1]
    data={r['group']:r for r in csv_rows(OUT/'groups.csv')if r['side']=='positive'}
    keys=['P4.grid','P4.D','P4.A','P4.lambda','P4.beta','P4.C','P4.activation','P8.risk','P8.spread']
    tags=['五项网格','只改 D','只改 A','只改 λ','只改 β','只改 C','启用或关闭','单轴 · 风险','单轴 · 离散度']
    y=np.arange(len(tags))
    base=np.zeros(len(keys))
    for k,n,c in [('equal','精确同分',ft.INDIGO),('near','同格微差',ft.TEAL),('far','跨格变化',ft.ORANGE)]:
        w=np.array([100.*float(data[v][k]) for v in keys])
        require(w.min()>-1.e-12,'absolute lengths')
        q.barh(y,w,left=base,height=.63,color=c,label=n)
        base+=w
    for j,z in enumerate(base):
        q.text(z+.054,j,f'{z:.2f}',va='center',fontsize=9,color=ft.MUTE)
    q.set_yticks(y,tags)
    q.set_ylim(len(y)-.43,-.6)
    q.set_xlim(0,4.68)
    q.set_xlabel('各项分解之和（百分点）')
    q.grid(axis='x')
    q.set_title('正常均值差为正时的位置贡献',fontsize=12,pad=12)
    q.legend(frameon=False,fontsize=9.4,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.23))
    fig.text(.032,.043,'原读出归并到最近的 0.125 格点仅供诊断。左图各曲线独立排序。右图对正例精确率的三类计数改变按六种次序平均。',color=ft.MUTE)
    return fig


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    ft.configure()
    ft.FIGS=OUT/'figures'
    print(ft.display(resolution(),'resolution','E006 P21b resolution',a.verify,R/'tmp/tie_resolution' if a.preview else None))
