"""P21e. Shared allocation distributions contrasted with the actual count."""
from argparse import ArgumentParser
from pathlib import Path
import plots6 as ft
from plots6 import np,plt,R,Patch,csv_rows,require
from matplotlib.lines import Line2D
OUT=Path(__file__).resolve().parent/'results'
MOVES=('normal','positive','both')
COLORS=(ft.TEAL,ft.ORANGE,ft.INDIGO)
LABELS=('只动正常图','只动异常图','两侧一起动')


def curves():
    fig=plt.figure(figsize=(13.5,8.55))
    ft.heading(fig,'扩展尺度组的两档互补，对异常图的分配更敏感',
       'E006     /     P21e       KSDD2    ·    同时满足两档偏好与全库 AP 超过两端的方向数')
    for j,(key,label) in enumerate((('grid','五项网格   /   180 个方向'),('scale','扩展尺度   /   150 个方向'))):
        block=csv_rows(OUT/'draws'/(key+'.csv'))
        for i,l in enumerate(('1','8')):
            ax=fig.add_axes([.077+.488*j,.526-.343*i,.383,.246])
            for m,name in enumerate(MOVES):
                sample=np.array([int(r['joint'])for r in block if r['move']==name and r['level']==l])
                require(len(sample)==4096,'full random series')
                hist=np.bincount(sample[1:],minlength=52)/40.95
                axis=np.arange(len(hist))
                ax.fill_between(axis,hist,facecolor=COLORS[m],alpha=.095)
                ax.plot(axis,hist,c=COLORS[m],lw=1.45)
            y=ax.get_ylim()[1]
            ax.axvline(sample[0],color=ft.INK,lw=1.25,ls='--')
            ax.text(sample[0]+.7,.87*y,'原样 '+str(sample[0]),fontsize=9.5,color=ft.INK)
            ax.set_ylim(0,y*1.03)
            ax.set_xlim(-.4,30 if not j else 52)
            ax.grid(axis='y')
            if i:
                ax.set_xlabel('同一次分配下符合条件的方向数',labelpad=8)
            ax.set_ylabel('分配占比（%）',labelpad=5)
            if i==0:
                ax.set_title(label,pad=14,fontsize=12)
            ax.text(.98,.96,('真值内'if not i else '真值内再分 8 档'),transform=ax.transAxes,va='top',
                      ha='right',fontsize=9.5,color=ft.MUTE)
    fig.legend(handles=[Line2D([],[],color=c,label=k)for c,k in zip(COLORS,LABELS,strict=True)],
        loc='upper center',bbox_to_anchor=(.5,.893),ncol=3,frameon=False,fontsize=9.8)
    fig.text(.032,.052,'每条曲线含 4,095 次共享分配。真值分层始终保持每类的高档人数。8 档内按 AP192 回答的同分中秩进一步匹配，8 张微小图全部固定。',color=ft.MUTE)
    return fig


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--preview',action='store_true')
    a=ap.parse_args()
    ft.configure()
    ft.FIGS=OUT/'figures'
    print(ft.display(curves(),'shared','E006 P21e shared counts',a.verify,R/'tmp/stratum_swap' if a.preview else None))
