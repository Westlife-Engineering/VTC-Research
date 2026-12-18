"""Matching on original scores. Show change in the residual beside overlap."""
from pathlib import Path
import argparse
from plots6 import plt,np,R,Line2D,require,csv_rows
import plots6 as st

OUT=Path(__file__).resolve().parent/'results'
LEVELS=['1','2','4','8','exact']


def figure():
    delta={(v['dataset'], v['level'], v['kind'], v['side']):float(v['gap'])*100.
           for v in csv_rows(OUT/'summary.csv') if v['category']=='ALL'}
    support={(v['dataset'],v['level'],v['part']):v
             for v in csv_rows(OUT/'counts.csv') if v['category']=='ALL'}
    require(len(delta)==180,'macro comparison coverage')
    fig,axs=plt.subplots(2,3,figsize=(14.4,7.7))
    fig.subplots_adjust(left=.073,right=.971,top=.775,bottom=.18,hspace=.27,wspace=.25)
    st.heading(fig,'KSDD2 按 AP192 原分分成两档后，正反差的残差已明显缩小',
          'E006     /     P15e     /     去偏后的正反差减重排均值     /     分产品、分真值类匹配')
    track=[('异常侧','anomaly',st.ORANGE,'s'),('正常侧','normal',st.BLUE,'^'),
           ('两侧同时','both',st.TEAL,'o')]
    fig.legend(handles=[Line2D([],[],c=c,marker=m,label=v) for v,k,c,m in track],
               ncol=3,frameon=False,bbox_to_anchor=(.5,.84),loc='center')
    for j,d in enumerate(['KSDD2','VisA','MVTec']):
        up,low=axs[:,j]
        for i,(v,k,c,m) in enumerate(track):
            arr=[delta[d,t,'removed',k] for t in LEVELS]
            up.plot(np.arange(5),arr,marker=m,c=c,lw=1.6,ms=5)
            if k!='both':
                q=[support[d,t,k] for t in LEVELS]
                low.bar(np.arange(5)+(i-.5)*.34,[100*int(r['exchangeable'])/int(r['rows']) for r in q],
                        width=.33,color=c)
        up.set_title(d+'    /    宏 AP 残差，百分点',fontsize=11,pad=8)
        up.axhline(0,c=st.MUTE,lw=.75)
        up.margins(y=.15)
        low.set_ylim(0,105)
        low.set_title('所在匹配档含两种风险的可交换图，%',fontsize=10,pad=6)
        for ax in (up,low):
            ax.set_xticks(range(5),['1 档','2 档','4 档','8 档','同分'])
            ax.set_xlim(-.53,4.53)
            ax.grid(axis='y')
    fig.text(.033,.083,'一档只固定每种标签的高风险图数。二至八档进一步固定 AP192 原答的分位。末列只在回答分数完全相等的图之间交换。',color=st.MUTE,fontsize=10)
    fig.text(.033,.036,'上排各库纵轴独立。下排分母为库内该类全部图像。可交换行数减少时，即使观察到零残差，也可能缺少有效对照。',color=st.MUTE,fontsize=10)
    return fig


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--preview',action='store_true')
    a.add_argument('--verify',action='store_true')
    q=a.parse_args()
    st.configure()
    st.FIGS=OUT/'figures'
    print(st.display(figure(),'ranks','E006 P15e',q.verify,R/'tmp/rank_match' if q.preview else None))
