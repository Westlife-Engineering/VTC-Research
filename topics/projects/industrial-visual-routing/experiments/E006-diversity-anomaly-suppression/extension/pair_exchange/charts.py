"""Dose profiles, matched differences, and the limits of comparable risk."""
import argparse
from pathlib import Path
import plots6 as style
from plots6 import Line2D, np, plt, csv_rows, require, R

OUT=Path(__file__).resolve().parent/'results'
KINDS=('actual','removed','only','restore')
NAMES=('真实回答','去均值偏移','仅用偏移','恢复原偏移')
COLORS=(style.INDIGO,style.TEAL,style.ORANGE,style.PURPLE)


def series(table,field,scale=100,**query):
    rows=[r for r in table if all(r[k]==v for k,v in query.items())]
    x=np.array([int(r['k']) for r in rows])
    y=scale*np.array([float(r[field]) for r in rows])
    require(len(x)>0 and np.array_equal(x,np.arange(1,len(x)+1)),'dose order')
    return x,y


def plot():
    def read(key):
        return [r for r in csv_rows(OUT/(key+'.csv')) if r['dataset']=='KSDD2']
    curve=read('curve')
    diff=read('contrast')
    match=read('match')
    fig,axes=plt.subplots(2,2,figsize=(13.3,8.7))
    fig.subplots_adjust(left=.072,right=.96,top=.792,bottom=.142,wspace=.18,hspace=.39)
    style.heading(fig,'交换全部 39 张 V 图可改善 AP，但大剂量缺少风险相近的对照',
        'E006     /     P14d     /     KSDD2     /     各点为同一测试集 511 次分配的均值')
    fig.legend(handles=[Line2D([],[],lw=2.2,c=c,label=z) for c,z in zip(COLORS,NAMES)],
               loc='center',ncol=4,frameon=False,bbox_to_anchor=(.5,.855))
    for a,title in zip(axes.flat,('A    随机交换 V 和 S','B    随机交换的 V 效应减 X 效应',
                          'C    风险匹配后的 V 效应减 X 效应','D    最优配对后仍剩多少风险差')):
        a.set_title(title,loc='left',fontsize=11.7)
        a.grid(axis='y')
        a.axhline(0,color=style.MUTE,lw=.7)
        a.set_xticks([1,4,8,16,24,32]+([39] if a is axes[0,0] else []))
        a.set_xlim(.7,39.4 if a is axes[0,0] else 32.4)
        a.set_ylabel('AP 变化（百分点）' if a is not axes[1,1] else '风险分数绝对差')
    for kind,color in zip(KINDS,COLORS):
        for panel in range(3):
            a=axes.flat[panel]
            src=curve if panel==0 else diff
            query=dict(design='matched' if panel==2 else 'random',kind=kind,
                       direction='both',metric='ap')
            if not panel:
                query['target']='V'
            x,y=series(src,'delta',**query)
            a.plot(x,y,lw=2,c=color)
    a=axes[1,1]
    for stat,col,ls,label in [('worst',style.MUTE,'--','配对中最大差'),('mismatch',style.INK,'-','平均差')]:
        x,y=series(match,stat,1,design='matched')
        a.plot(x,y,color=col,lw=1.9,ls=ls,label=label)
    a.legend(loc='upper left',frameon=False)
    for ax in axes[1]:
        ax.axvspan(.7,4.3,color=style.SEA,zorder=-4)
        ax.set_xlabel('交换对数 k')
    fig.text(.035,.061,'V 为多样性端点，S 为 SETS_VLM，X 为同一均值档其余端点。B、C 的两种交换共享同一批 S 图，正值表示换 V 收益更大。',fontsize=10,color=style.MUTE)
    fig.text(.035,.028,'绿色区域内，最小总差匹配得到的每对 V、X 风险差均 ≤ 1。分组使用全批次原始选路，只用于诊断。',fontsize=10,color=style.MUTE)
    return fig


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--verify',action='store_true')
    a.add_argument('--preview',action='store_true')
    q=a.parse_args()
    style.configure()
    style.FIGS=OUT/'figures'
    print(style.display(plot(),'dose','E006 P14d exchange',q.verify,R/'tmp/pair_exchange' if q.preview else None))
