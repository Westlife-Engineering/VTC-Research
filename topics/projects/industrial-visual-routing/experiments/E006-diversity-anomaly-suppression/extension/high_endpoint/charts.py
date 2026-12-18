"""Show matched high-endpoint comparisons and the effect of moving only the score origin."""
import argparse
from pathlib import Path
import plots6 as st
from plots6 import np,plt,R,Line2D,csv_rows,require

OUT=Path(__file__).resolve().parent/'results'


def panel():
    signals=['MS1339','MS0025','MS0924','MS1266']
    entries=[v for v in csv_rows(OUT/'contrasts.csv') if v['phase']=='test' and v['dataset']=='KSDD2'
            and v['high']=='B1' and v['category']=='ALL' and v['metric']=='ap' and v['kind']=='actual']
    fig,axes=plt.subplots(1,2,figsize=(13,5.65),sharey=True)
    fig.subplots_adjust(top=.714,bottom=.214,left=.08,right=.969,wspace=.12)
    st.heading(fig,'同样把高档改为 B1，换参照或改变重排约束都会改变解释',
               'E006     /     P18b     /     KSDD2 测试集     /     AP 差，百分点')
    modes=[('实际分配','count','actual',st.INK,'o'),('固定高档总数','count','random_mean',st.ORANGE,'s'),
           ('另固定高档内的三类数量','labels','random_mean',st.TEAL,'D')]
    fig.legend(handles=[Line2D([],[],lw=0,c=c,label=t,marker=m,ms=7) for t,_,_,c,m in modes],
               bbox_to_anchor=(.5,.802),loc='center',frameon=False,ncol=3)
    for ax,ref in zip(axes,('ADORE_SINGLE','ST'),strict=True):
        data={(r['signal'],r['rule']):r for r in entries if r['reference']==ref}
        require(len(data)==8,'incomplete plot')
        for i,(t,rule,k,c,m) in enumerate(modes):
            y=[100*float(data[v,rule][k]) for v in signals]
            ax.scatter(np.arange(4)+(i-1)*.16,y,c=c,marker=m,s=41,zorder=3)
        ax.set_title('高档 B1 减高档 '+ref,pad=10,fontsize=11)
        ax.set_xticks(range(4),signals)
        ax.axhline(0,color=st.MUTE,lw=.85)
        ax.set_xlim(-.47,3.47)
        ax.margins(y=.105)
        ax.grid(axis='y')
    axes[0].set_ylabel('AP 差')
    fig.text(.034,.097,'低档始终使用 SETS_VLM，高档由图像风险 ≥ 2 触发。每个标记都是同一批图上两条路径之差。重排标记为 4,095 次的平均差。',fontsize=10,color=st.MUTE)
    fig.text(.034,.044,'左图同时更换了多项公式。右图仅改变固定抑制项。原分配超过同类重排平均值时，才有额外的风险匹配线索。',fontsize=10,color=st.MUTE)
    return fig


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--verify',action='store_true')
    a.add_argument('--preview',action='store_true')
    q=a.parse_args()
    st.configure()
    st.FIGS=OUT/'figures'
    print(st.display(panel(),'compare','E006 P18b',q.verify,R/'tmp/high_endpoint' if q.preview else None))
