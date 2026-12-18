"""P21d. Conditional preference across five different matching levels."""
from argparse import ArgumentParser
from pathlib import Path
import plots6 as ft
from plots6 import np,plt,R,csv_rows,require

OUT=Path(__file__).resolve().parent/'results'


def chart():
    fig=plt.figure(figsize=(13.2,7.2))
    ft.heading(fig,'把原始回答位置纳入匹配，双向互补的证据变弱',
            'E006     /     P21d       KSDD2    ·    41 条三库胜 AP192 且通过双侧删图的方向')
    p=fig.add_axes([.085,.24,.36,.525])
    s=fig.add_axes([.59,.24,.367,.525])
    cols=[r for r in csv_rows(OUT/'levels.csv') if r['group']=='passed.AP192']
    labels=['仅真值','2 档','4 档','8 档','原分相同']
    xs=np.arange(len(cols))
    for name,key,color in (('高档','high',ft.BLUE),('低档','low',ft.ORANGE),('两档同时','all',ft.TEAL)):
        y=[int(v[key+'_above_mean']) for v in cols]
        p.plot(xs,y,marker='o',color=color,label=name,lw=2.25)
        if key=='all':
            for j,v in enumerate(y):
                p.text(j,v-2.35,str(v),va='top',ha='center',color=color)
    p.set_ylim(-2.2,46)
    p.set_ylabel('两指标和两种分辨率都高于置换均值的方向数')
    p.set_title('保持各组高低档数量并重新分配',fontsize=12,pad=17)
    focus=[q for q in csv_rows(OUT/'focus.csv')if q['arm']=='CT4055' and q['mode']=='original']
    require(len(focus)==len(xs)==5,'anchor')
    for k,label,color in [('high_ap','高档 AP',ft.BLUE),('high_auroc','高档 AUROC',ft.INDIGO),
                       ('low_ap','低档 AP',ft.TEAL),('low_auroc','低档 AUROC',ft.ORANGE)]:
        y=[float(u[k+'_excess'])*100 for u in focus]
        s.plot(xs,y,color=color,marker='o',lw=2,label=label)
    s.set_ylim(-1.25,2.65)
    s.axhline(0,lw=.9,color=ft.MUTE)
    s.set_ylabel('实测偏好减去置换均值（点）')
    s.set_title('CT4055，固定 D1 和原始异常项，λ 从 2 到 4',fontsize=12,pad=17)
    for ax in (p,s):
        ax.set_xticks(xs,labels,fontsize=9)
        ax.set_xlim(-.33,4.37)
        ax.set_xlabel('在真值类别内按 AP192 回答中秩匹配',labelpad=9.5)
        ax.grid(axis='y')
        ax.legend(ncol=3 if ax is p else 4,loc='lower center',bbox_to_anchor=(.5,1.144),
                frameon=False,fontsize=8.6,columnspacing=1.2,handlelength=1.6)
    fig.text(.034,.087,'高档比较 U 减 L，低档比较 L 减 U。右图为原分。精确同分匹配与 8 档匹配并非同一批可交换样本。',color=ft.MUTE)
    fig.text(.034,.043,'每组 4,095 次分配共享样本，曲线反映对照变化。标签只用于事后诊断，未进入视觉路由。',color=ft.MUTE)
    return fig


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--verify',action='store_true')
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    ft.configure()
    ft.FIGS=OUT/'figures'
    print(ft.display(chart(),'matching','E006 P21d matching',a.verify,R/'tmp/two_sides' if a.preview else None))
