"""Dose response separated by balanced moments, and the achievable support."""
import argparse
from pathlib import Path
import plots6 as style
from plots6 import Line2D, np, plt, csv_rows, require, R

OUT=Path(__file__).resolve().parent/'results'
GROUP=('count','mean','moments','cdf')
LABELS=('换格数','再加均值','再加二阶量','再加八个 CDF 点')
COLORS=(style.INDIGO,style.TEAL,style.ORANGE,style.PURPLE)
PLANS=(('VisA','high','micro_tp',1.,'VisA    微小检出差（张）'),
       ('MVTec','high','tp',1.,'MVTec    全阳性检出差（张）'),
       ('KSDD2','rise','auroc',100.,'KSDD2    宏 AUROC 差（百分点）'))


def plot():
    data=csv_rows(OUT/'curves.csv')
    fig,axs=plt.subplots(2,3,figsize=(14.1,8.3),sharex=True,sharey='col')
    fig.subplots_adjust(left=.065,right=.973,top=.796,bottom=.163,wspace=.18,hspace=.245)
    style.heading(fig,'匹配换格数和关键格保留差后，五个固定种子的均值仍有波动',
        'E006     /     P15     /     上排按逐图概率求期望     /     下排为五个固定哈希的均值')
    fig.legend(handles=[Line2D([],[],c=c,lw=2,label=l) for c,l in zip(COLORS,LABELS)],
               bbox_to_anchor=(.5,.852),loc='center',frameon=False,ncol=4)
    for col,(ds,mode,key,scale,title) in enumerate(PLANS):
        for r,tag in enumerate(('actual_'+key,'sampled_'+key+'_delta')):
            a=axs[r,col]
            a.set_title(title if r==0 else '五个种子',loc='left',fontsize=11.3)
            a.grid(axis='y')
            a.axhline(0,c=style.MUTE,lw=.8)
            a.set_xlim(-.01,1.02)
            a.set_xticks([0,.125,.25,.5,.75,1],['0','1/8','1/4','1/2','3/4','1'])
            for color,g in zip(COLORS,GROUP):
                z=[t for t in data if (t['dataset'],t['direction'],t['group'])==(ds,mode,g)]
                require(len(z)==7,'missing dose')
                x=[float(v['dose']) for v in z]
                y=[scale*float(v[tag]) for v in z]
                a.plot(x,y,'o-',color=color,lw=1.75,ms=3.1)
            if r:
                a.set_xlabel('共同剂量比例')
            if col==0:
                a.set_ylabel('分布期望' if not r else '实际抽取')
    fig.text(.035,.062,'VisA、MVTec 画高侧减低侧，KSDD2 画风险正向减反向。上下两排同列共用纵轴。各图在 1/16 处另有一个点。',fontsize=10,color=style.MUTE)
    fig.text(.035,.028,'上排重新抽取校准图和测试图的端点，解析计算期望。下排只抽取五次，全部方案共用同图随机数。区间与逐项结果见数据表。',fontsize=10,color=style.MUTE)
    return fig


def bounds():
    data=[r for r in csv_rows(OUT/'bounds.csv') if r['phase']=='test'
          and r['population']=='all' and r['category']=='ALL']
    fig,axes=plt.subplots(1,3,figsize=(13.8,5.5),sharex=True)
    fig.subplots_adjust(left=.132,right=.97,top=.674,bottom=.24,wspace=.18)
    style.heading(fig,'19 个端点中可拉开的前六格保留差，随平衡约束收紧而缩小',
                  'E006     /     P15     /     U53 期望保留率差，百分点     /     各库对测试图取均值')
    legend=('共同剂量上限','单方向上限','均匀中心 LP','自由中心 LP')
    fig.legend(handles=[Line2D([],[],color=c,lw=0,marker=m,label=t) for c,m,t in zip(COLORS,'|oxD',legend)],
        bbox_to_anchor=(.5,.768),loc='center',frameon=False,ncol=4)
    for j,(a,ds) in enumerate(zip(axes,('VisA','MVTec','KSDD2'))):
        subset=[r for r in data if r['dataset']==ds]
        require([r['group'] for r in subset]==list(GROUP),'missing upper bound')
        y=np.arange(3,-1,-1)
        a.set_yticks(y,LABELS if j==0 else ['']*4)
        a.set_xlim(0,55)
        a.set_ylim(-.48,3.48)
        a.set_title(ds,loc='left',fontsize=11.7)
        a.grid(axis='x')
        a.set_xlabel('可达差值')
        values=np.array([[float(r[k])*100 for r in subset]
           for k in ('projection','group_own','uniform_center','free_center')])
        require((np.diff(values,axis=0)>-1.e-7).all(),'increasing bounds')
        a.hlines(y,values[0],values[-1],color=style.GRIDLINE,lw=2.7)
        for i,(color,marker) in enumerate(zip(COLORS,'|oxD')):
            a.scatter(values[i],y,c=color,marker=marker,s=150 if i==0 else 38,zorder=4-i*.1)
    fig.text(.035,.081,'前两项沿本轮投影方向，分别使用四种约束共同可行的最大值和各自最大值。后两项在保持各侧预期换格量相同的条件下另求最优值。',fontsize=10,color=style.MUTE)
    fig.text(.035,.03,'LP 界定关键格保留率差。横轴没有衡量缺陷检出率。',fontsize=10,color=style.MUTE)
    return fig


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--verify',action='store_true')
    a.add_argument('--preview',action='store_true')
    q=a.parse_args()
    style.configure()
    style.FIGS=OUT/'figures'
    for f,n in [(plot,'response'),(bounds,'capacity')]:
        print(style.display(f(),n,'E006 P15 '+n,q.verify,R/'tmp/equal_support' if q.preview else None))
