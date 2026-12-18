"""Draw paired comparisons before and after integrating over individual routes."""
from pathlib import Path
import argparse
import plots6 as st
from plots6 import Line2D, np, plt, csv_rows, require, R

OUT=Path(__file__).resolve().parent/'results'


def plot():
    data=csv_rows(OUT/'exact.csv')
    sample=csv_rows(OUT/'seeds.csv')
    fig,axs=plt.subplots(1,3,figsize=(14.,5.65))
    fig.subplots_adjust(left=.065,right=.971,top=.70,bottom=.216,wspace=.245)
    st.heading(fig,'对逐图选路取期望，KSDD2 的正向优势缩小，去偏后仍在',
        'E006     /     P15d     /     宏 AP 差，百分点     /     分产品固定二类或三类图数')
    bars=[('原回答','actual',st.TEAL),('去偏','removed',st.BLUE),('仅偏移','only',st.ORANGE)]
    fig.legend(handles=[Line2D([],[],c=c,marker='o',ms=6,label=label) for label,k,c in bars],
               bbox_to_anchor=(.5,.793),loc='center',frameon=False,ncol=3)
    for ax,ds in zip(axs,['VisA','MVTec','KSDD2'],strict=True):
        def table(source,n):
            return {(v['kind'],v['strata']):v for v in source if v['dataset']==ds and
               v['category']=='ALL' and v['side']=='forward_reverse' and v['trials']==n and
               v.get('omit','none')=='none'}
        seed,expected=table(sample,'511'),table(data,'4095')
        require(len(seed)==len(expected)==6,'rows')
        for i,(_,k,c) in enumerate(bars):
            y=[float(v[k,'3']['actual']) for v in (seed,expected)]
            y.extend(float(expected[k,m]['gap']) for m in ('2','3'))
            ax.plot(np.arange(4)+(i-1)*.026,np.array(y)*100,c=c,marker='o',ms=5,lw=1.45)
        ax.set_title(ds,fontsize=12,pad=10)
        ax.set_xticks(range(4),['五种子差','积分差','二类残差','三类残差'])
        ax.axhline(0,color=st.MUTE,lw=.84)
        ax.margins(y=.12,x=.115)
        ax.grid(axis='y')
    fig.text(.032,.104,'前两点是正向与反向之差。后两点从积分差中扣除保持档内真值数量时 4,095 次重排的平均差。各面板使用独立纵轴。',fontsize=10,color=st.MUTE)
    fig.text(.032,.046,'正向在高风险图多留、低风险图少留三层前六格。去偏扣除各端点正常均值差。仅偏移用回答偏移对照。',fontsize=10,color=st.MUTE)
    return fig


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--verify',action='store_true')
    a.add_argument('--preview',action='store_true')
    q=a.parse_args()
    st.configure()
    st.FIGS=OUT/'figures'
    print(st.display(plot(),'integral','E006 P15d',q.verify,R/'tmp/ap_expectation' if q.preview else None))
