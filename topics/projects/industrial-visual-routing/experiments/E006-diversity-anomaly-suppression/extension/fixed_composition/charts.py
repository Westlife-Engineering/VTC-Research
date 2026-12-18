"""AUROC gap and exact conditional means of the high-frequency matched controls."""
from pathlib import Path
import argparse
import plots6 as style
from plots6 import Line2D, np, plt, csv_rows, require, R

OUT=Path(__file__).resolve().parent/'results'


def plot():
    data=[r for r in csv_rows(OUT/'components.csv') if r['category']=='ALL' and r['kind']=='actual']
    fig,axs=plt.subplots(1,3,figsize=(14.,5.8))
    fig.subplots_adjust(left=.068,right=.974,top=.70,bottom=.215,wspace=.245)
    style.heading(fig,'控制高风险档内的异常图数量，会改变对关键格保留收益的判断',
        'E006     /     P15c     /     正向减反向的宏 AUROC，百分点     /     最大共同剂量')
    paths=[('原分档',style.INK,'observed','o'),('仅固定高档总数',style.ORANGE,'random','s'),
           ('另固定正负图数',style.BLUE,'binary','D'),('再固定微小图数',style.TEAL,'three','x')]
    fig.legend(handles=[Line2D([],[],c=c,lw=0,marker=m,ms=7,label=label) for label,c,_,m in paths],
               bbox_to_anchor=(.5,.794),loc='center',frameon=False,ncol=4)
    for j,(ax,ds) in enumerate(zip(axs,['VisA','MVTec','KSDD2'],strict=True)):
        rows={r['group']:r for r in data if r['dataset']==ds}
        levels=['count','mean','moments','cdf']
        require(len(rows)==4,'group count')
        for i,(_,color,key,mark) in enumerate(paths):
            ax.scatter(np.arange(4)+(i-1.5)*.126,[100*float(rows[k][key]) for k in levels],
                       color=color,marker=mark,s=37)
        ax.set_xticks(range(4),['数量','均值','二阶','CDF'])
        ax.set_title(ds,fontsize=12,pad=9)
        ax.set_xlim(-.49,3.49)
        ax.margins(y=.11)
        ax.axhline(0,color=style.MUTE,lw=.8)
        ax.grid(axis='y')
    fig.text(.032,.102,'原分档使用 P3 风险 2。其他标记为相同图像上固定计数后的理论期望，用于检查标记组成对全库排序的影响。各面板纵轴不同。',fontsize=10,color=style.MUTE)
    fig.text(.032,.044,'横轴表示端点选择概率的四档约束，均固定期望换格数。正向在高风险图多留、低风险图少留三层前六格。反向将这两个方向交换。',fontsize=10,color=style.MUTE)
    return fig


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--verify',action='store_true')
    a.add_argument('--preview',action='store_true')
    q=a.parse_args()
    style.configure()
    style.FIGS=OUT/'figures'
    print(style.display(plot(),'composition','E006 P15c',q.verify,R/'tmp/fixed_composition' if q.preview else None))
