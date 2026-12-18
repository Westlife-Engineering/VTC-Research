"""Actual score, fraction-preserving expectation, and the identified remainder on the same axes."""
from pathlib import Path
import argparse
import plots6 as style
from plots6 import Line2D, plt, np, R, csv_rows, require

OUT=Path(__file__).resolve().parent/'results'
SERIES=(('actual','原分配差',style.INK),('random','同频随机差',style.ORANGE),('routing','路由增量之差',style.TEAL))


def crossover():
    rows=csv_rows(OUT/'crossover.csv')
    data=[r for r in rows if r['kind']=='actual' and r['window']=='center']
    fig,axs=plt.subplots(1,4,figsize=(14.3,6.85),sharey=True)
    fig.subplots_adjust(left=.155,right=.982,top=.71,bottom=.185,wspace=.12)
    style.heading(fig,'更换高低端点后，保留相同比例的随机分配能解释多少变化',
                  'E006     /     P14b     /     异图胜率 G 减正常均值 U     /     每产品 120 个触发条件等权')
    for j,(ax,m,s) in enumerate(zip(axs,('micro_tp','fp','tp','auroc'),
                         ('微小检出（张）','正常误报（张）','全部检出（张）','AUROC（百分点）'),strict=True)):
        v=[r for r in data if r['metric']==m]
        require(len(v)==9,'missing products')
        y=np.arange(9)
        ax.set_title(s,loc='left',fontsize=10.8)
        ax.axhspan(-.48,1.48,color=style.SEA,zorder=-4)
        ax.axvline(0,c=style.MUTE,lw=.9,zorder=-2)
        ax.grid(axis='x')
        for i,(key,_,c) in enumerate(SERIES):
            z=np.array([float(r['diff_'+key]) for r in v])*(100 if m=='auroc' else 1)
            ax.scatter(z,y+.18*(i-1),s=32,c=c,marker=('D','o','s')[i],zorder=4)
        ax.set_ylim(8.6,-.5)
        ax.set_yticks(y,[r['category'] for r in v])
        ax.set_xlim(*(a*1.18 for a in ax.get_xlim()))
        ax.xaxis.set_major_locator(style.ticker.MaxNLocator(nbins=5))
    fig.legend(handles=[Line2D([],[],ls='none',marker=('D','o','s')[i],color=c,label=s)
                        for i,(_,s,c) in enumerate(SERIES)],loc='center',ncol=3,frameon=False,bbox_to_anchor=(.5,.79))
    fig.text(.035,.083,'原分配差 = 同频随机差 + 路由增量之差。正常校准与测试分别重排，高低端的使用次数保持不变。每次重算正常阈值。',fontsize=10,color=style.MUTE)
    fig.text(.035,.038,'浅绿色为 VisA，其余为 MVTec AD。仅列出端点不同的 9 个产品。不同产品的样本量不同，误报差为负更好。',fontsize=10,color=style.MUTE)
    return fig


def curves():
    rows=csv_rows(OUT/'thresholds.csv')
    fig,axs=plt.subplots(2,2,figsize=(13.4,8.),sharex=True)
    fig.subplots_adjust(left=.095,right=.976,top=.767,wspace=.175,hspace=.28,bottom=.166)
    style.heading(fig,'macaroni2 的高端排序占优，按风险切换后发生反转',
                  'E006     /     P14b     /     VisA     /     G 减 U     /     每个阈值对 8 个异常信号取平均')
    for j,cat in enumerate(('macaroni2','pcb2')):
        for i,m in enumerate(('micro_tp','auroc')):
            v=[r for r in rows if r['metric']==m and r['category']==cat]
            require(len(v)==33,'missing grid')
            ax=axs[i,j]
            ax.axvspan(10.75,25.25,color=style.SEA,zorder=-3)
            ax.axhline(0,lw=1,color=style.MUTE)
            ax.grid(axis='y')
            ax.set_title(cat,loc='left',fontsize=11)
            for key,_,color in SERIES:
                ax.plot(range(len(v)),[float(r[key])*(100 if i else 1.) for r in v],lw=1.65,c=color)
            ax.set_xlim(-.45,32.45)
            ns=[0,4,7,11,15,19,23,25,28,32]
            ax.set_xticks(ns,[f"{float(v[t]['t']):g}" for t in ns])
            if j==0:
                ax.set_ylabel('AUROC 差（百分点）' if i else '微小检出差（张）')
    fig.legend(handles=[Line2D([],[],lw=1.9,c=c,label=s) for _,s,c in SERIES],
               loc='center',ncol=3,frameon=False,bbox_to_anchor=(.5,.833))
    fig.text(.035,.064,'横轴为 33 个预设阈值 t，按档位等距绘制。绿色区域为 1 ≤ t ≤ 3。图像风险达到 t 时启用高端，否则启用低端。',fontsize=10,color=style.MUTE)
    return fig


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--preview',action='store_true')
    q=ap.parse_args()
    style.configure()
    style.FIGS=OUT/'figures'
    for name,fn in [('crossover',crossover),('curves',curves)]:
        print(name,style.display(fn(),name,'E006 P14b '+name,q.verify,
                                 R/'tmp/paired_binary' if q.preview else None))
