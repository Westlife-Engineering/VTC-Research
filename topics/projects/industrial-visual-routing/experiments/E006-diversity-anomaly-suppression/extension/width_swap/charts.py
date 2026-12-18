"""P20c. Cross high-side response baselines and plot measured contributions to AP."""
import argparse
from pathlib import Path
import plots6 as st
from plots6 import R,plt,csv_rows,require,np,Line2D
from common6 import DS

OUT=Path(__file__).resolve().parent/'results'
W=('0','2⁻²⁰','1/16','1/4','1','2','4','8','16','32','128','4096','2²⁴','平')
MODES=(('W','原回答随宽度一起变化',st.BLUE,'o'),('R','仅换去均值后的分数',st.ORANGE,'s'),
       ('B','仅换正常均值',st.TEAL,'^'))


def draw(rows,single):
    fig,axs=plt.subplots(3,3,figsize=(15.5,10.9))
    fig.subplots_adjust(left=.069,right=.976,top=.825,bottom=.099,wspace=.24,hspace=.36)
    st.heading(fig,'高侧宽度改变后，档内和跨档排序怎样变化',
        'E006     /     P20c       ·       相对相同低宽、高侧硬切换       ·       '+
        ('四信号均值，门限 1.25，c = 0.5，低宽固定为 1' if single else '全部 12 个背景与 14 个低宽等权平均'))
    fig.legend(handles=[Line2D([],[],color=c,lw=2,label=n,marker=m,ms=4) for _,n,c,m in MODES],
        ncol=3,frameon=False,loc='center',bbox_to_anchor=(.5,.88))
    for i,(k,label) in enumerate([('within','高档内部'),('across','高档跨档'),('ap','全部正图 AP')]):
        for j,d in enumerate(DS):
            ax=axs[i,j]
            ax.grid(axis='y')
            ax.axhline(0,color=st.MUTE,lw=.8)
            ax.axvspan(5.84,6.16,color='#e7ecef',zorder=-2)
            for m,_,c,mark in MODES:
                if single:
                    v=[float(r[k+'_'+m])-float(r[k+'_H']) for r in rows[d]
                       if r['context']=='10' and float(r['low'] if r['low']!='flat' else '-1')==1.]
                else:
                    v=[float(r['mean']) for r in rows[d] if r['component']==k and
                       r['mode']==m and r['low']=='all']
                require(len(v)==13,'positions')
                ax.plot(range(14),100*np.array([0.,*v]),color=c,marker=mark,ms=3.3,lw=1.75)
            if not i:
                ax.set_title(d,fontsize=12,pad=8)
            if not j:
                ax.set_ylabel(label+'  /  百分点')
            ax.set_xticks(range(14),W,rotation=42,fontsize=8)
            ax.set_xlim(-.35,13.35)
            ax.margins(y=.13)
    fig.text(.069,.024,'横轴为高侧宽度，按实测档位等距显示。灰底为宽 4，平表示固定中点。总 AP 还包含低档正图的变化。纵轴独立。',color=st.MUTE)
    return fig


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--preview',action='store_true')
    a=parser.parse_args()
    st.configure()
    st.FIGS=OUT/'figures'
    for name,one in [('effects',False),('mean_four',True)]:
        data={d:csv_rows(OUT/d/('credit.csv' if one else 'widths.csv')) for d in DS}
        print(name,st.display(draw(data,one),name,'E006 P20c '+name,a.verify,
                              R/'tmp/width_swap' if a.preview else None),flush=True)
