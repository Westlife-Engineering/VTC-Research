"""Matched P18c grid and independent visual scores. Exact extrema are in envelope.csv."""
import argparse
from pathlib import Path

import plots6 as st
from plots6 import plt,np,Line2D,require,csv_rows,R

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
SIGNAL='MS0924'


def gap():
    fig,axes=plt.subplots(2,3,figsize=(14.5,8.3))
    fig.subplots_adjust(left=.056,right=.981,top=.778,bottom=.14,wspace=.182,hspace=.38)
    st.heading(fig,'改变高风险图的分数，固定选格也能明显改善排序',
               'E006     /     P18c     /     MS0924 分档     /     诊断分数')
    handles=[Line2D([],[],c=st.TEAL,marker='o',label='固定 SETS_VLM'),
             Line2D([],[],c='#adcbd0',lw=4,label='20 个高端的极差'),
             Line2D([],[],c=st.INDIGO,ls='--',label='MS0924 直接评分'),
             Line2D([],[],c=st.ORANGE,ls=':',label='AnomalyDINO672')]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.857),frameon=False,ncol=4)
    grid=csv_rows(OUT/'grid.csv')
    raw=csv_rows(ROOT.parent/'map_shape/results/comparison.csv')
    expert=csv_rows(ROOT.parents[1]/'results/quality.csv')
    ts=[0,.125,.25,.5,1,2,4,8]
    x=np.arange(len(ts))
    for j,d in enumerate(('VisA','MVTec','KSDD2')):
        paths=[r for r in grid if r['dataset']==d and r['signal']==SIGNAL]
        arms=sorted(set(r['high_arm'] for r in paths))
        require(len(arms)==20 and len(paths)==380,'incomplete shifts')
        rows={(r['high_arm'],float(r['t'])):r for r in paths}
        r=next(v for v in raw if v['dataset']==d and v['category']=='ALL' and v['arm']==SIGNAL)
        e=next(v for v in expert if v['dataset']==d and v['arm']=='AnomalyDINO672')
        for i,k in enumerate(('auroc','ap')):
            ax=axes[i,j]
            values=np.array([[float(rows[a,t][k]) for t in ts] for a in arms])*100
            ax.set_title(d+'    '+k.upper()+' (%)',loc='left',fontsize=11,weight='bold',pad=10)
            ax.axhline(float(e[k])*100,color=st.ORANGE,lw=1.7,ls=':')
            ax.axhline(float(r[k])*100,color=st.INDIGO,lw=1.4,ls='--')
            ax.vlines(x,values.min(0),values.max(0),color='#adcbd0',lw=5,zorder=2)
            ax.plot(x,values[arms.index('SETS_VLM')],color=st.TEAL,lw=1.5,ms=5,marker='o',zorder=3)
            ax.set_xticks(x,[f'{t:g}' for t in ts])
            ax.tick_params(labelsize=9)
            ax.margins(x=.06,y=.09)
            ax.grid(axis='y')
    fig.text(.033,.066,'横轴为高档相对低档的正常平均分差 t，按所列档位等距显示。每一档都同步变换校准和测试分数。',color=st.MUTE)
    fig.text(.033,.027,'绿点只改变同一端点的分数。灰线显示更换高档公式后的范围。实数全轴、临界点与开区间见原始曲线，折线只连接展示档。',color=st.MUTE)
    return fig


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    p.add_argument('--preview',action='store_true')
    opts=p.parse_args()
    st.configure()
    st.FIGS=OUT/'figures'
    print(st.display(gap(),'matched','E006 P18c',opts.verify,R/'tmp/matched_offset' if opts.preview else None))
