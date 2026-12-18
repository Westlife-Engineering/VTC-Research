"""Plot per-product ordering and shift error on the two independent normal splits."""
import argparse
from pathlib import Path
import plots6 as st
from plots6 import R,plt,np,csv_rows,Line2D,require

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'


def transfer():
    records=csv_rows(OUT/'transfer/product_transfer.csv')
    data={(r['dataset'],r['category'],r['target']):r for r in records}
    items=[(d,k) for d,k,t in data if t=='test_normal']
    require(len(items)==28 and len(data)==56,'products')
    fig,axes=plt.subplots(1,3,figsize=(13.2,9.8),gridspec_kw={'width_ratios':[1.,1.,.8]})
    fig.subplots_adjust(left=.181,right=.968,top=.834,bottom=.10,wspace=.092)
    st.heading(fig,'正常库对各端点的均值排序更可靠',
       'E006    /    P16        ·        28 个产品        ·        以 AP192 为参照        ·        正常图整图留一')
    artists=[Line2D([],[],ls='',marker=mark,color=color,label=label,markersize=6)
          for mark,color,label in [('o',st.TEAL,'平均分差'),('D',st.ORANGE,'95% 分位差')]]
    fig.legend(handles=artists,ncol=2,loc='upper right',bbox_to_anchor=(.978,.949),frameon=False)
    for j,(ax,split,metric,title) in enumerate(zip(axes,
            ('cal_normal','test_normal','test_normal'),('spearman','spearman','mae'),
            ('校准正常图 · 秩相关','测试正常图 · 秩相关','测试正常图 · 平均绝对误差'),strict=True)):
        y=np.arange(len(items))
        for lo,hi in ((-.5,11.5),(26.5,27.5)):
            ax.axhspan(lo,hi,facecolor=st.LIGHT,zorder=-2)
        ax.set_ylim(27.5,-.5)
        ax.set_yticks(y,[k if not j else '' for d,k in items],fontsize=9.6)
        if not j:
            for tag,y0 in [('VisA',5.5),('MVTec',19),('KSDD2',27)]:
                ax.text(-.46,y0,tag,transform=ax.get_yaxis_transform(),color=st.INDIGO,
                    fontsize=10,va='center',ha='left',weight='bold')
        ax.set_title(title,fontsize=11,color=st.INK,pad=12)
        if j<2:
            ax.set_xlim(-.306,1.045)
            ax.set_xticks([-.25,0,.25,.5,.75,1])
            ax.axvline(0,lw=1.1,c=st.MUTE,zorder=0)
        else:
            ax.set_xlim(0,.52)
        x=np.array([[float(data[d,k,split][field+'_'+metric]) for field in
             ('paired_mean','q95_offset')] for d,k in items])
        require(np.isfinite(x).all(),'non-finite diagnostics')
        if j==2:
            ax.set_xlim(0,max(.44,x.max()*1.07))
        for y0,(a,b) in enumerate(x):
            ax.plot([a,b],[y0,y0],color='#9fb0bf',lw=1.5,zorder=1)
        for i,(marker,color) in enumerate([('o',st.TEAL),('D',st.ORANGE)]):
            ax.scatter(x[:,i],y,s=30,c=color,marker=marker,zorder=3,linewidth=.45,edgecolors='white')
        ax.grid(axis='x',color=st.GRIDLINE,lw=.65,zorder=-1)
        ax.tick_params(length=0,pad=5)
        for v in ax.spines.values():v.set_visible(False)
    fig.text(.032,.032,'每一行比较同产品的候选端点。除去 AP192 后每产品 224 项，toothbrush 的 I_12 缺失，比较 223 项。右图误差越低越好。',color=st.MUTE)
    return fig


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--preview',action='store_true')
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    st.configure()
    st.FIGS=OUT/'figures'
    print(st.display(transfer(),'transfer','E006 P16 normal transfer',args.verify,R/'tmp/expanded_normal' if args.preview else None))
