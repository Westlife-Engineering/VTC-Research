"""Within- and cross-risk contributions across all three datasets."""
from pathlib import Path
import argparse
import plots6 as style
from plots6 import Line2D, np, plt, csv_rows, require, R

OUT=Path(__file__).resolve().parent/'results'


def plot():
    data=[r for r in csv_rows(OUT/'cells.csv') if r['group']=='cdf']
    fig,axs=plt.subplots(1,3,figsize=(14.,5.8))
    fig.subplots_adjust(left=.132,right=.97,top=.717,bottom=.22,wspace=.25)
    style.heading(fig,'低风险图多留关键格，组内和跨组的排序变化在三库不同',
        'E006     /     P15b     /     cdf 约束，最大共同剂量     /     对全库宏 AUROC 的贡献，百分点')
    groups=[('高档多留 − 少留',style.BLUE,'high'),('低档多留 − 少留',style.ORANGE,'low')]
    fig.legend(handles=[Line2D([],[],c=c,lw=6,label=z) for z,c,_ in groups],
               bbox_to_anchor=(.5,.795),loc='center',frameon=False,ncol=2)
    for j,(ax,ds) in enumerate(zip(axs,['VisA','MVTec','KSDD2'],strict=True)):
        rows=[r for r in data if r['dataset']==ds and r['kind']=='actual']
        def avg(a,b,k):
            values=[float(r[k]) for r in rows if (a is None or (int(r['positive_high']),int(r['negative_high']))==(a,b))]
            return 100*sum(values)/(len(rows)/4)
        y=np.arange(4,-1,-1)
        for i,(_,c,key) in enumerate(groups):
            vals=[avg(a,b,key+'_effect') for a,b in ((0,0),(0,1),(1,0),(1,1),(None,None))]
            yy=y+(.16 if i==0 else -.16)
            ax.barh(yy,vals,color=c,height=.27)
        ax.set_yticks(y,['低异常 × 低正常','低异常 × 高正常','高异常 × 低正常','高异常 × 高正常','合计'] if j==0 else ['']*5)
        ax.set_ylim(-.53,4.53)
        ax.set_title(ds,fontsize=12)
        ax.set_xlim([(-.012,.057),(-.072,.166),(-.239,.52)][j])
        ax.axvline(0,c=style.MUTE,lw=.85)
        ax.axhline(.51,c=style.GRIDLINE,lw=.9)
        ax.grid(axis='x')
    fig.text(.032,.104,'正负图各自按 P3 风险 2 分档。每次只改变一档的保留方向，另一档保持均匀选择。每个图对的期望变化以该产品的全部正负图对为分母，再按产品等权平均。',fontsize=10,color=style.MUTE)
    fig.text(.032,.043,'面板的横轴量程不同。KSDD2 的低档合计为 −0.190，其中低低配对为 −0.091，高异常与低正常的配对为 −0.100。',fontsize=10,color=style.MUTE)
    return fig


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--verify',action='store_true')
    a.add_argument('--preview',action='store_true')
    q=a.parse_args()
    style.configure()
    style.FIGS=OUT/'figures'
    print(style.display(plot(),'effects','E006 P15b',q.verify,R/'tmp/risk_pairs' if q.preview else None))
