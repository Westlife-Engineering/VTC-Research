"""Distribution-matched directions and changes in the strength of the intervention."""
from pathlib import Path
import argparse
import numpy as np
import plots6 as p
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common6 import R,DS,require,csv_rows

OUT=Path(__file__).resolve().parent/'results'
LABEL=('同换','均值','二阶矩','分布八点')
GROUP=('count','mean','moments','cdf')
COLOR=(p.MUTE,p.BLUE,p.ORANGE,p.TEAL)


def six(rows):
    fig,axes=plt.subplots(2,3,figsize=(14.3,8.8))
    fig.subplots_adjust(top=.806,bottom=.15,left=.071,right=.977,wspace=.255,hspace=.43)
    p.heading(fig,'匹配条件增加后，前六格的覆盖差与检出差怎样变化',
              'E006     /     P12     /     两侧都离开 AP192     /     三层同格异常分前六     /     多留组与少留组的差')
    for j,ds in enumerate(DS):
        group={r['group']:r for r in rows if r['dataset']==ds and r['utility']=='U53' and r['condition']=='always'}
        require(set(group)==set(GROUP),'six coverage')
        for i in range(2):
            ax=axes[i,j]
            ax.set_title(ds,loc='left',pad=9)
            ax.grid(axis='y')
            ax.axhline(0,color=p.MUTE,lw=1.)
            x=np.arange(4)
            ax.set_xticks(x,LABEL,fontsize=9)
            ax.set_xlim(-.52,3.52)
            if i==0:
                y=[float(group[k]['area_expected_delta'])*100 for k in GROUP]
                ax.bar(x,y,width=.55,color=COLOR)
                for k,height in enumerate(y):
                    ax.text(k,height+1.5,f'{height:.1f}',ha='center',fontsize=10)
                ax.set_ylim(0,50)
                ax.set_ylabel('期望掩码面积差（百分点）')
            else:
                key='ap' if j==2 else 'micro_tp'
                scale=100 if j==2 else 1
                a,b,c=(np.array([float(group[g][key+suffix])*scale for g in GROUP])
                       for suffix in ('_delta','_joint_low','_joint_high'))
                for k in x:
                    ax.errorbar(k,a[k],yerr=[[a[k]-b[k]],[c[k]-a[k]]],fmt='o',c=COLOR[k],capsize=5,lw=2.)
                ax.margins(y=.12)
                ax.set_ylabel('AP 差（百分点）' if j==2 else '微小检出差（张）')
    fig.text(.033,.063,'约束从左到右累加。上排在抽样概率上计算覆盖期望。下排取五种子的平均差，竖线为每库每项指标内 252 个方向差的 95% 同时区间。',
             color=p.MUTE,fontsize=9.8)
    fig.text(.033,.032,'上排微小图分母依次为 722、123、8。KSDD2 下排取全体样本 AP。各档位的选点差异也在变化，不能将全程差值直接归入单一机制。',
             color=p.MUTE,fontsize=9.8)
    return fig


def spread(rows):
    fig,axes=plt.subplots(1,3,figsize=(14.4,5.9))
    fig.subplots_adjust(top=.69,bottom=.205,left=.075,right=.98,wspace=.25)
    p.heading(fig,'增加掩码覆盖，不一定同时改善正负样本排序',
              'E006     /     P12     /     每色 59 个选集评价函数     /     固定高侧减固定低侧     /     对抽样取期望')
    for ax,ds in zip(axes,DS,strict=True):
        ax.set_title(ds,loc='left',fontsize=12)
        ax.grid(axis='both')
        ax.axhline(0,c=p.MUTE,lw=1.)
        ax.axvline(0,c=p.MUTE,lw=1.)
        for j,g in enumerate(GROUP):
            v=[r for r in rows if r['dataset']==ds and r['condition']=='always' and r['group']==g]
            require(len(v)==59,'proxy group')
            x=[float(r['area_expected_delta'])*100 for r in v]
            y=[float(r['auroc_expected_delta'])*100 for r in v]
            ax.scatter(x,y,c=COLOR[j],s=21,alpha=.73,lw=.28,edgecolor='white',marker=('s','o','^','D')[j])
        ax.set_xlabel('微小缺陷期望保留面积差（百分点）')
        ax.set_ylabel('期望宏 AUROC 差（百分点）')
    keys=[Line2D([],[],c=c,ls='none',marker=m,label=l) for c,l,m in zip(COLOR,LABEL,('s','o','^','D'))]
    fig.legend(handles=keys,ncol=4,loc='center',bbox_to_anchor=(.5,.772),frameon=False,columnspacing=2.)
    fig.text(.035,.055,'每个点汇集 19 个可选公式的单次回答。按概率计算每个正负样本对的胜率与同分贡献。未平均语言分数。不同代理可选择相同端点。',
             fontsize=10,color=p.MUTE)
    return fig


def main(preview,verify):
    p.configure()
    p.FIGS=OUT/'figures'
    data=csv_rows(OUT/'pairs.csv')
    for k,f in [('six',six),('spread',spread)]:
        print(k,p.display(f(data),k,'E006 P12 '+k,verify,R/'tmp/moments' if preview else None))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--verify',action='store_true')
    a.add_argument('--preview',action='store_true')
    args=a.parse_args()
    main(args.preview,args.verify)
