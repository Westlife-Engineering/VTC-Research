"""P21c. Whole-sample and within-gate ranking can move in opposite directions."""
import argparse
from pathlib import Path
import plots6 as ft
from plots6 import Patch,R,csv_rows,np,plt,require

OUT=Path(__file__).resolve().parent/'results'


def ranks():
    fig=plt.figure(figsize=(13.4,7.3))
    ft.heading(fig,'全库 AP 上升时，高风险档内也可能退步','E006    /    P21c      KSDD2    ·    固定门限    ·    三库共同超过 AP192 的 712 条切换')
    ax=fig.add_axes([.084,.229,.406,.55])
    controls=[v for i in range(3)for v in csv_rows(OUT/f'directions_{i}.csv') if v['AP192']=='1']
    require(len(controls)==712,'panel')
    for x in (1,0):
        rows=[v for v in controls if int(v['robust_high'])==x]
        ax.scatter(*[[float(v[k])*100 for v in rows]for k in ('original_full','original_ap')],
          color=ft.TEAL if x else '#859bb6',s=12,alpha=.65,linewidth=0)
    ax.axhline(0,color=ft.MUTE,lw=.85)
    ax.axvline(0,color=ft.MUTE,lw=.85)
    ax.set_xlabel('全库 AP 变化（点）',labelpad=9)
    ax.set_ylabel('高档内 AP 变化（点）',labelpad=7)
    ax.set_title('切换相对固定低端的原始读出',pad=16,fontsize=12)
    ax.grid()
    fig.legend(handles=[Patch(fc=ft.TEAL,label='档内两指标通过归并及逐图删除检查'),Patch(fc='#859bb6',label='其余方向')],
               ncol=2,loc='upper left',frameon=False,bbox_to_anchor=(.071,.878),fontsize=9)
    p=fig.add_axes([.635,.229,.328,.55])
    rows=[v for v in csv_rows(OUT/'random_original.csv') if v['split']=='high_first']
    idx={(v['group'],v['origin']):v for v in rows}
    seq=[('all.risk','AP192'),('tiny.positive','L'),('raw.AP192','L'),('raw.AP192','W'),('all.spread','AP192')]
    base=np.array([float(idx[k]['expected'])*100 for k in seq])
    obs=np.array([float(idx[k]['observed'])*100 for k in seq])
    p.barh(range(5),base,color=ft.ORANGE,height=.5)
    p.barh(range(5),obs-base,color=ft.INDIGO,left=base,height=.5)
    p.set_yticks(range(5),['风险 · AP192','微小正差 · L','712 条 · L','712 条 · W','分散度 · AP192'],fontsize=9)
    p.set_xlim(0,4.78)
    p.set_ylim(4.62,-.68)
    p.grid(axis='x')
    for i,q in enumerate(obs):
        p.text(q+.08,i,f'{q:.2f}',fontsize=9,va='center',color=ft.MUTE)
    p.set_xlabel('原始同分组内将高档排前的 AP 增量（点）',labelpad=9)
    p.set_title('同分组中的实际增量与条件随机期望',pad=16,fontsize=12)
    fig.legend(handles=[Patch(fc=ft.ORANGE,label='随机期望'),Patch(fc=ft.INDIGO,label='超过期望的部分')],
        loc='lower center',bbox_to_anchor=(.8,.822),frameon=False,ncol=2,fontsize=9)
    fig.text(.032,.064,'左图为实际回答。右图只在同分组内重排，固定每组图数、正例数和高档名额。多条方向共享图像和端点，点数不代表独立重复。',color=ft.MUTE)
    return fig


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    ft.configure()
    ft.FIGS=OUT/'figures'
    print(ft.display(ranks(),'ranks','E006 P21c ranks',a.verify,R/'tmp/high_side' if a.preview else None))
