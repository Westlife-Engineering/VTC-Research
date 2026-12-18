"""P18. Continuous strength labels use the actual grid, not inferred optimal intervals."""
from pathlib import Path
import argparse
from statistics import mean

import plots6 as st
from plots6 import Line2D,np,plt,csv_rows,require,R

OUT=Path(__file__).resolve().parent/'results'
DSETS=('VisA','MVTec','KSDD2')
TAILS=(.125,.25,.5)
MODE=('G','shrink','quarter','half','cross','weak','mix','balanced','within')
LABELS=('G','1/16','1/4','1/2','C','1/16','1/4','1','4')
HUES=(st.BLUE,st.TEAL,st.ORANGE)


def dose():
    rows=csv_rows(OUT/'curves.csv')
    fig,axs=plt.subplots(2,3,figsize=(14.4,7.85))
    fig.subplots_adjust(left=.068,right=.971,top=.765,bottom=.174,wspace=.256,hspace=.38)
    st.heading(fig,'按正常库高低分档挑选端点，三库表现取决于档内样本和目标权重',
          'E006     /     P18     /     四个风险信号与 8 个常用阈值等权     /     不同面板纵轴独立')
    fig.legend(handles=[Line2D([],[],c=c,marker='o',label='高档占 '+t) for t,c in
                        zip(['1/8','1/4','1/2'],HUES,strict=True)],
               ncol=3,loc='center',bbox_to_anchor=(.5,.831),frameon=False)
    for j,d in enumerate(DSETS):
        primary='ap' if j==2 else 'micro_tp'
        for i,k in enumerate((primary,'stability')):
            ax=axs[i,j]
            ax.grid(axis='y')
            ax.axvline(4,c=st.MUTE,lw=.8,ls='--')
            for q,c in zip(TAILS,HUES,strict=True):
                y=[]
                for m in MODE:
                    pack=[float(r[k]) for r in rows if r['dataset']==d and r['mode']==m
                          and float(r['tail'])==(0. if m=='G' else q)]
                    require(len(pack)==4,'mode count')
                    y.append(mean(pack)*(1 if k=='micro_tp' else 100))
                ax.plot(range(9),y,c=c,lw=1.65,marker='o',ms=4)
            ax.set_xticks(range(9),LABELS)
            ax.margins(y=.14,x=.038)
            t='删一行后两端不变，%' if i else ('AP，%' if j==2 else '微小缺陷检出数')
            ax.set_title(d+'    /    '+t,pad=7,fontsize=11.)
    fig.text(.033,.076,'从 G 到 C 逐步增加有条件的跨档胜率权重 ρ。虚线右侧固定 ρ=1，增加档内排序项的系数 η。G 使用无条件胜率。',fontsize=10,color=st.MUTE)
    fig.text(.033,.032,'下排逐产品删去一张留一参考的回答，统计端点对保持率后等权平均。视觉特征不重算。横轴按已试档位等距排列。',fontsize=10,color=st.MUTE)
    return fig


def grid():
    rows=csv_rows(OUT/'threshold_scan.csv')
    fig,axs=plt.subplots(1,3,figsize=(14.6,5.85))
    fig.subplots_adjust(left=.056,right=.974,top=.705,bottom=.25,wspace=.22)
    st.heading(fig,'固定选路阈值，比较同一批策略的回答、偏移与去偏对照',
               'E006     /     P18     /     全部 2,584 个网格点，各阈值 152 个策略等权')
    names=[('一次回答','',st.TEAL),('仅偏移','ONLY_',st.ORANGE),('去偏','REM_',st.INDIGO)]
    fig.legend(handles=[Line2D([],[],c=c,marker='o',label=s) for s,_,c in names],
               ncol=3,loc='center',bbox_to_anchor=(.5,.795),frameon=False)
    for j,(ax,d) in enumerate(zip(axs,DSETS,strict=True)):
        group=[v for v in rows if v['dataset']==d and v['subset']=='all']
        require(len(group)==17 and all(int(v['n'])==152 for v in group),'t grid')
        for s,p,c in names:
            y=[float(v[p+('ap_mean' if j==2 else 'micro_tp_mean')])*(100 if j==2 else 1) for v in group]
            ax.plot(range(17),y,c=c,lw=1.65,marker='o',ms=4)
        ax.set_title(d+'   /   '+('AP，%' if j==2 else '微小缺陷检出数'),pad=10,fontsize=11)
        ax.set_xticks(range(17),[f"{float(v['threshold']):g}" for v in group],rotation=58,fontsize=8.5)
        ax.grid(axis='y')
        ax.margins(x=.03,y=.09)
    fig.text(.03,.103,'横轴是正常参考标准化后的阈值 t，按实测档位等距排列。两端保留近乎全进高档与全进低档的情形。',fontsize=10,color=st.MUTE)
    fig.text(.03,.047,'三条曲线均按同一图、同一端点选择构建，各自从正常校准图重算报警阈值。对照只用于诊断。',fontsize=10,color=st.MUTE)
    return fig


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--preview',action='store_true')
    a=cli.parse_args()
    st.configure()
    st.FIGS=OUT/'figures'
    for name,fn in (('dose',dose),('threshold',grid)):
        print(st.display(fn(),name,'E006 P18 '+name,a.verify,R/'tmp/risk_proxy' if a.preview else None))
