"""Ordinal choices and the ranking of the single returned answer."""
from pathlib import Path
import argparse

import plots6 as st
from plots6 import R,plt,Line2D,csv_rows,require,np

OUT=Path(__file__).resolve().parent/'results'
DATA=('VisA','MVTec','KSDD2')
LINES=(('MS0924','MS0924 单信号',st.BLUE),('mean','四信号均值',st.TEAL),
       ('maximum','四信号最大值',st.ORANGE),('merge2','合并 2、3 票',st.PURPLE))


def plot():
    rows=csv_rows(OUT/'curves.csv')
    fig,axs=plt.subplots(2,3,figsize=(14.8,8.65))
    fig.subplots_adjust(left=.062,right=.977,top=.78,bottom=.16,wspace=.227,hspace=.39)
    st.heading(fig,'从异常信号分档到实际回答，三库排序的变化方向不同',
              'E006   /   P18d     ·     每产品同一张 Min4 端点表     ·     33 个阈值按档位等距显示')
    fig.legend(handles=[Line2D([],[],color=c,marker='o',label=l) for _,l,c in LINES],
        ncol=4,frameon=False,loc='center',bbox_to_anchor=(.5,.841))
    for j,d in enumerate(DATA):
        for i,k in enumerate(('score_auc','auroc')):
            ax=axs[i,j]
            ax.grid(axis='y')
            for s,_,c in LINES:
                path=[a for a in rows if a['dataset']==d and a['mode']=='Min4' and a['signal']==s]
                levels=[float(r['threshold']) for r in path]
                require(len(levels)==33 and sorted(levels)==levels,'P18d grid')
                x=np.arange(len(levels))
                ax.plot(x,[100*float(r[k]) for r in path],color=c,marker='o',markersize=3.1,lw=1.4)
            marks=[0,3,7,11,15,19,23,27,30,32]
            ax.set_xticks(marks,[f'{levels[t]:g}' for t in marks],rotation=33,fontsize=8.5)
            ax.set_title(d+'   /   '+('档位排序' if not i else '实际回答'),pad=9,fontsize=11.5)
            if not j:
                ax.set_ylabel('宏 AUROC，%')
            if i:
                ax.set_xlabel('阈值 t')
            ax.axvspan(levels.index(1),levels.index(3),color=st.LIGHT,zorder=-1)
    fig.text(.062,.035,'底色覆盖 t = 1 至 3。上排只按档号排序，同一档内并列。下排读出对应 192 行的 Yes 与 No 分差。各面板的纵轴范围独立。',c=st.MUTE)
    return fig


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    p.add_argument('--preview',action='store_true')
    args=p.parse_args()
    st.configure()
    st.FIGS=OUT/'figures'
    print(st.display(plot(),'ordinal','E006 P18d ordinal and response ordering',
                     args.verify,R/'tmp/consensus' if args.preview else None))
