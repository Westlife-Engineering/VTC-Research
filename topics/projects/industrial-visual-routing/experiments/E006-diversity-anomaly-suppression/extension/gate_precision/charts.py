"""P23b. Retention among original solutions, distinct from numbers of new solutions."""
import argparse
from pathlib import Path
import plots6 as ft
from plots6 import Patch,R,csv_rows,np,plt,require

OUT=Path(__file__).resolve().parent/'results'
SIG=('P4','MS0740','MS0165','MS0924','mean4')


def changes():
    fig=plt.figure(figsize=(13.4,7.2))
    ft.heading(fig,'共同优势对报警规则更敏感','E006    /    P23b      原有 81,279 个通过状态    ·    对照和候选同时处理')
    ax=fig.add_axes([.155,.235,.36,.55])
    data={int(r['index']):r for r in csv_rows(OUT/'sensitivity.csv')
        if r['panel']=='expanded' and r['signal']=='all' and r['family']=='all'}
    names=['原评分','只归并 KSDD2 排序','只归并两库 AUROC','归并三库排序','归并后严格超过','归并后包含并列','十二种组合均过']
    kept=[int(data[k]['retained'])for k in [0,1,2,3,7,11]]+[sum(int(v['states'])for v in csv_rows(OUT/'robust.csv'))]
    ax.barh(np.arange(7),kept,color=[ft.INDIGO,ft.BLUE,ft.BLUE,ft.BLUE,ft.ORANGE,ft.ORANGE,ft.TEAL],height=.6)
    for i,n in enumerate(kept):
        ax.text(n+1100,i,f'{n:,}',va='center',fontsize=9,color=ft.MUTE)
    ax.set_xlim(0,100000)
    ax.set_xticks(np.arange(0,81_000,20_000),[f'{x:,}'for x in range(0,81_000,20_000)])
    ax.grid(axis='x')
    ax.set_yticks(np.arange(7),names)
    ax.set_ylim(6.58,-.65)
    ax.set_xlabel('原有状态中仍然通过的数量',labelpad=9)
    ax.set_title('保留原先胜负的状态',pad=17,fontsize=12)
    panel=fig.add_axes([.633,.235,.336,.55])
    routes=[('MS0165','CT4060'),('MS0165','CT4062'),('MS0165','CT4019'),('MS0165','CT8620'),
            ('MS0740','CT4197'),('MS0740','CT8676'),('mean4','CT4152')]
    table={v:csv_rows(OUT/'intervals'/(v+'.csv')) for v in SIG}
    for i,(name,k) in enumerate(routes):
        for code,color in [('official','#b9c7d9'),('all',ft.TEAL)]:
            for r in table[name]:
                if r['arm']==k and r['rule']==code:
                    panel.broken_barh([(float(r['left']),float(r['width']))],(i-.206,.412),facecolors=color)
    panel.set_yticks(np.arange(7),[n+' · '+k for n,k in routes],fontsize=9)
    panel.set_ylim(6.58,-.65)
    panel.set_xlabel('同一条线路内的视觉门限',labelpad=9)
    panel.grid(axis='x')
    panel.set_xlim(.25,7.1)
    panel.set_title('原区间内的共同通过段',pad=17,fontsize=12)
    fig.legend(handles=[Patch(fc='#b9c7d9',label='原评分通过'),Patch(fc=ft.TEAL,label='十二种处理组合都通过')],
               ncol=2,loc='upper right',frameon=False,bbox_to_anchor=(.972,.891))
    fig.text(.032,.061,'仅用于读出分辨率诊断。右图每行保留该方向的全部原始区间，实数门限左开右闭。信号量纲与断点密度不同，状态不独立。',color=ft.MUTE)
    return fig


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    ft.configure()
    ft.FIGS=OUT/'figures'
    print(ft.display(changes(),'changes','E006 P23b sensitivity',a.verify,R/'tmp/gate_precision' if a.preview else None))
