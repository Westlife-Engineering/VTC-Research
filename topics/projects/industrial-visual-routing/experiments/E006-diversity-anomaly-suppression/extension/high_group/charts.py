"""All five samples, with and without conditioning the randomization on labels."""
from pathlib import Path
import argparse
import plots6 as style
from plots6 import Line2D, np, plt, csv_rows, require, R

OUT=Path(__file__).resolve().parent/'results'


def plot():
    data=[r for r in csv_rows(OUT/'permutations.csv')
          if r['precision']=='fp64' and r['contrast']=='response_zero']
    fig,axs=plt.subplots(1,3,figsize=(14.,5.9))
    fig.subplots_adjust(left=.079,right=.968,top=.704,bottom=.211,wspace=.29)
    style.heading(fig,'替换同一批高风险图，组内排序改善与全库排序下降同时出现',
        'E006     /     P14f     /     KSDD2     /     SETS_VLM 减 V     /     变化量，百分点')
    fig.legend(handles=[Line2D([],[],c=c,marker=m,lw=0 if i==2 else 2,markersize=6,label=z)
                    for i,(c,m,z) in enumerate([(style.BLUE,'o','全组置换'),(style.ORANGE,'o','同类内置换'),
                                                 (style.INK,'D','原来对应')])],
               bbox_to_anchor=(.5,.792),loc='center',frameon=False,ncol=3)
    for panel,(ax,metric,title) in enumerate(zip(axs,('auroc_inside','auroc','ap'),
                       ('组内 AUROC','全库 AUROC','全库 AP'),strict=True)):
        for j,(scheme,col) in enumerate([('all',style.BLUE),('within_label',style.ORANGE)]):
            points=[v for v in data if v['metric']==metric and v['scheme']==scheme]
            require(len(points)==5,'wrong records')
            lo,avg,hi,actual=[[100*float(v[k]) for v in points] for k in ('q025','mean','q975','observed')]
            y=np.arange(4,-1,-1)
            yy=y+(.135 if j==0 else -.135)
            ax.hlines(yy,lo,hi,lw=1.9,color=col)
            ax.scatter(avg,yy,color=col,s=23)
        ax.scatter(actual,y,s=33,marker='D',color=style.INK,zorder=3)
        ax.set_yticks(y,(['全部','去掉 1','去掉 2','去掉 3','去掉 4'] if panel==0 else ['']*5))
        ax.set_ylim(-.43,4.43)
        ax.set_title(title,fontsize=11.5)
        ax.axvline(0,c=style.MUTE,lw=.9)
        ax.grid(axis='x')
    fig.text(.032,.10,'每组 4,095 次重排 S 与 V 的同图分数差，水平线和圆点是 2.5% 至 97.5% 分位和均值。每行删除一张组内正常图后重算，首行保留全部 39 张图。',fontsize=10,color=style.MUTE)
    fig.text(.032,.042,'所有面板使用原精度且不加偏移。水平线描述固定图像上的置换分布。各面板横轴不同。',fontsize=10,color=style.MUTE)
    return fig


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--verify',action='store_true')
    a.add_argument('--preview',action='store_true')
    q=a.parse_args()
    style.configure()
    style.FIGS=OUT/'figures'
    print(style.display(plot(),'permutations','E006 P14f',q.verify,R/'tmp/high_group' if q.preview else None))
