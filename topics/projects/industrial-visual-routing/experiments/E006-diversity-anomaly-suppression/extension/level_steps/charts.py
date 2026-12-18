"""P20e. Change in AP and alarm metrics for individual steps and their combinations."""
from pathlib import Path
import argparse
import plots6 as st
from plots6 import R,plt,csv_rows,require,np,Line2D

OUT=Path(__file__).resolve().parent/'results'
SETS=('VisA','MVTec','KSDD2')
LINES=(('1','只调 1→0',st.MUTE),('2','只调 2→0',st.PURPLE),
       ('4','只调 2→1',st.TEAL),('7','全部下调',st.ORANGE))
KT=('pi_1','pi_5','pi_10','pi_20','pi_50','pi_100','pi_110','pi_200','pi_250','pi_500','pi_750','pi_900')
LABELS=('0.1','0.5','1','2','5','10','11','20','25','50','75','90')


def draw(rows):
    fig,axs=plt.subplots(3,3,figsize=(15,10.9))
    fig.subplots_adjust(left=.086,right=.977,top=.832,bottom=.098,wspace=.22,hspace=.47)
    st.heading(fig,'下调哪一档，能让异常排到正常图前面',
        'E006     /     P20e       ·       均值风险，U4       ·       15 个门限等权平均，相对各自不改档')
    fig.legend(handles=[Line2D([],[],marker='o',color=c,lw=1.6,ms=4,label=n) for _,n,c in LINES],
         ncol=4,frameon=False,loc='center',bbox_to_anchor=(.5,.889))
    for j,d in enumerate(SETS):
        z={(v['variant'],v['mask']):v for v in rows if v['signal']=='mean' and v['mode']=='U4' and v['dataset']==d}
        require(len(z)==24,'missing steps')
        for i,title in enumerate(('固定正例比例下的 AP 差  /  点','原比例下的 AP 差  /  点','原答的平均报警数差  /  张')):
            ax=axs[i,j]
            ax.axhline(0,c=st.MUTE,lw=.8)
            ax.yaxis.grid()
            ax.set_axisbelow(True)
            ax.set_title((d+'    ·    ' if not i else '')+title,fontsize=11.5,loc='left',pad=9)
            if not i:
                for m,label,c in LINES:
                    ax.plot(range(len(KT)),[float(z['raw',m][k])*100 for k in KT],marker='o',ms=3.8,c=c,lw=1.5)
                ax.set_xticks(range(len(KT)),LABELS,fontsize=8.5)
                ax.set_xlabel('每产品假设正例比例  /  %',fontsize=9.5)
            else:
                x=np.arange(1,8)
                if i==1:
                    bars=[('raw','ap','原答',st.TEAL),('ONLY_','ap','只加偏移',st.INDIGO),('REM_','ap','去偏移',st.GOLD)]
                else:
                    bars=[('raw','micro_tp','微小检出',st.TEAL),('raw','fp','误报',st.ORANGE)]
                w=.75/len(bars)
                for h,(v,key,text,c) in enumerate(bars):
                    ax.bar(x+w*(h-(len(bars)-1)/2),
                           [float(z[v,str(m)][key])*(1 if i==2 else 100) for m in x],width=w,color=c,label=text)
                ax.set_xticks(x,['1','2','1+2','4','1+4','2+4','全部'],fontsize=9)
                ax.legend(frameon=False,loc='upper center',ncol=len(bars),fontsize=9,handlelength=1.1,columnspacing=1.2)
                lo,hi=ax.get_ylim()
                ax.set_ylim(lo,hi+(hi-lo)*.27)
    fig.text(.045,.033,'下两排横轴为掩码组合。1 允许 1→0，2 允许 2→0，4 允许 2→1。首排各假设比例等距排列。单次原答用于正式比较，偏移仅用于诊断。',color=st.MUTE)
    return fig


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--preview',action='store_true')
    args=ap.parse_args()
    st.configure()
    st.FIGS=OUT/'figures'
    print(st.display(draw(csv_rows(OUT/'central.csv')),'steps','E006 P20e steps and prevalence',
         args.verify,R/'tmp/level_steps' if args.preview else None))
