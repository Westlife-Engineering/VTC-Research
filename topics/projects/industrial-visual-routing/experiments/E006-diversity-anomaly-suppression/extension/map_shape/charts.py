"""Parameter sensitivity of direct readouts. Panels reference the measured image ranking."""
import argparse
from pathlib import Path
import numpy as np

import plots6 as p
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analysis6 import keyed
from common6 import DS, R, csv_rows, require

DIR=Path(__file__).resolve().parent
OUT=DIR/'results'
BG=DIR.parent/'background/results'
STYLES=((p.TEAL,'o'),(p.INDIGO,'s'),(p.ORANGE,'^'),(p.PURPLE,'D'))
LAYER=('three','four','late')
GROUPS=('三层','四层','16、24 块')


def margins(title,sub,xlab,footer,height=7.75):
    fig,ax=plt.subplots(2,3,figsize=(13.55,height))
    fig.subplots_adjust(left=.06,right=.975,bottom=.14,top=.735,hspace=.61,wspace=.21)
    p.heading(fig,title,'E006     /     '+sub)
    fig.text(.033,.039,footer,ha='left',fontsize=10.15,color=p.MUTE)
    for idx,ds in enumerate(DS):
        for i in range(2):
            panel=ax[i,idx]
            panel.set_title(ds+('    宏 AUROC  /  %' if i==0 else '    宏 AP  /  %'),fontsize=11.6,pad=9)
            panel.set_xlabel(xlab[i],fontsize=10.5)
            panel.grid(axis='y')
    return fig,ax


def legend(fig,items,comparison='AnomalyDINO672'):
    handles=[Line2D([],[],color=color,marker=m,ms=4.7,lw=1.9,label=s)
             for (color,m),s in zip(STYLES,items)]
    handles.append(Line2D([],[],ls='--',lw=1.45,label=comparison,color=p.MUTE))
    fig.legend(handles=handles,ncol=len(handles),loc='center',bbox_to_anchor=(.5,.833),frameon=False,
               columnspacing=1.8,fontsize=10.8)


def pool(q,inv):
    fig,axes=margins('峰值附近与全图，证据在哪个尺度最强？',
        'P9     /     视觉直接评分     /     各产品正常参考标准化，每个点独立校准',
        ('取最高 k 格求均值','取最高 k 格求均值'),
        '横轴按对数显示。最右端是全部 576 格。每条曲线固定同格融合方式，保留原始空间支撑。虚线为同库专用检测器。')
    for j,ds in enumerate(DS):
        for i,k in enumerate(('auroc','ap')):
            ax=axes[i,j]
            ax.set_xscale('log',base=2)
            ax.set_xticks((1,3,6,12,24,48,96,192,576),('1','3','6','12','24','48','96','192','576'))
            ax.axhline(float(q[ds,'AnomalyDINO672'][k])*100,c=p.MUTE,ls='--',lw=1.2)
            for layer,(color,m) in zip(LAYER,STYLES):
                pts=sorted((int(v['level']),100*float(q[ds,a][k])) for a,v in inv.items()
                       if v['family']=='tail' and v['field']==layer and float(v['value'])==0)
                require(len(pts)==21,'top-k')
                ax.plot(*zip(*pts),marker=m,c=color,lw=1.6,ms=3.4)
    legend(fig,GROUPS)
    return fig


def gates(q,inv):
    fig,axes=margins('层间分歧能否帮助选择混合强度？',
        'P9     /     三层同格平均向 merger 偏移     /     前三格图分',
        ('最大混入量 γ','最大混入量 γ'),
        '固定曲线直接乘 γ，其余按 γ 乘以 sigmoid(层间绝对差 − t)。γ=0 复用三层同格前三格。比例只影响本图评分。')
    for j,ds in enumerate(DS):
        for i,k in enumerate(('auroc','ap')):
            panel=axes[i,j]
            panel.axhline(float(q[ds,'AnomalyDINO672'][k])*100,c=p.MUTE,ls='--',lw=1.2)
            for tau,(color,m) in zip(('fixed','0.0','2.0','8.0'),STYLES):
                pts=[(0.,100*float(q[ds,'MS0025'][k]))]+sorted(
                     (float(v['value']),100*float(q[ds,a][k])) for a,v in inv.items() if
                     v['family']=='gate' and v['field']=='merger' and v['level']=='3' and v['threshold']==tau)
                require(len(pts)==7,'gamma')
                panel.plot(*zip(*pts),c=color,marker=m,ms=4,lw=1.8)
            panel.set_xticks((0,.125,.25,.5,.75,1),('0','1/8','1/4','1/2','3/4','1'))
    legend(fig,('固定','t = 0','t = 2','t = 8'))
    return fig


def background(q):
    records=csv_rows(BG/'curve.csv')
    fig,axes=margins('加上还是扣除全图均值？两侧延伸后的排序',
        'P9c     /     三层同格     /     图分 = 最高 k 格均值 − g × 全图均值',
        ('背景系数 g','背景系数 g'),
        '横轴为对称对数，负值对应加回全图均值。图示 −64 至 64 的抽样点。全部实数 g 对应的分段结果见报告。')
    for j,ds in enumerate(DS):
        for i,m in enumerate(('auroc','ap')):
            panel=axes[i,j]
            panel.set_xscale('symlog',base=2,linthresh=1,linscale=.6)
            ticks=(-64,-8,-2,0,2,8,64)
            panel.set_xticks(ticks,[str(x) for x in ticks])
            panel.axvline(0,lw=.85,color=p.GRIDLINE)
            panel.axhline(float(q[ds,'AnomalyDINO672'][m])*100,c=p.MUTE,ls='--',lw=1.2)
            for k,(color,marker) in zip((1,3,6,12),STYLES,strict=True):
                pts=sorted((float(v['g']),100*float(v[m])) for v in records if
                       v['dataset']==ds and v['field']=='three' and int(v['k'])==k and abs(float(v['g']))<=64.)
                panel.plot(*zip(*pts),c=color,marker=marker,ms=3.8,lw=1.65,markevery=6)
    legend(fig,('k = 1','k = 3','k = 6','k = 12'))
    return fig


def near():
    rows=csv_rows(BG/'ranges.csv')
    fig,axes=plt.subplots(1,2,figsize=(13.45,6.7))
    fig.subplots_adjust(left=.139,bottom=.14,top=.715,right=.974,wspace=.177)
    p.heading(fig,'接近各自峰值时，哪些背景系数仍能兼顾多个场景？',
            'E006     /     P9c     /     三层同格     /     每条线独立遍历全部实数 g')
    for i,m in enumerate(('auroc','ap')):
        panel=axes[i]
        panel.set_title(('宏 AUROC','宏 AP')[i],pad=9)
        panel.axvline(0,color=p.MUTE,ls='--',lw=1)
        labels=[]
        for j,ds in enumerate(DS):
            for s,k in enumerate((1,3,6,12)):
                pos=4*j+s
                labels.append(f'{ds}    k = {k:>2}')
                for loss,lw,color in ((.02,10,'#e0e8ea'),(.01,7,'#8eb6c3'),(.005,3.6,p.TEAL)):
                    for r in rows:
                        if (r['dataset'],r['field'],int(r['k']),r['metric'],float(r['loss']))!=(ds,'three',k,m,loss):
                            continue
                        lo,hi=float(r['low']),float(r['high'])
                        if hi-lo<.01:
                            panel.scatter([lo],[pos],s=5,c=color)
                        else:
                            panel.hlines(pos,lo,hi,color=color,lw=lw)
            if j:
                panel.axhline(j*4-.5,lw=.7,color=p.GRIDLINE)
        panel.set_ylim(11.7,-.7)
        panel.set_yticks(range(12),labels if not i else [])
        panel.set_xlabel('背景系数 g')
        panel.grid(axis='x')
    fig.legend(handles=[Line2D([],[],lw=w,c=c,label=l) for w,c,l in (
        (4,p.TEAL,'距峰值 ≤ 0.5 个百分点'),(6,'#8eb6c3','≤ 1 个百分点'),(8,'#e0e8ea','≤ 2 个百分点'))],
        ncol=3,loc='center',bbox_to_anchor=(.5,.817),frameon=False)
    fig.text(.033,.027,'间断和极窄的段可能在图上相连。端点、是否含端点和孤点以 ranges.csv 为准。各段描述本批样本的经验排序。',fontsize=10.3,color=p.MUTE)
    return fig


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--preview',action='store_true')
    a=parser.parse_args()
    p.configure()
    q=keyed(csv_rows(OUT/'comparison.csv'),'dataset','arm')
    inv=keyed(csv_rows(OUT/'inventory.csv'),'arm')
    for name,fig,target in (('pool',pool(q,inv),OUT),('mix',gates(q,inv),OUT),
               ('span',background(q),BG),('near',near(),BG)):
        p.FIGS=target/'figures'
        print(name,p.display(fig,name,'E006 '+name,a.verify,R/'tmp/shape' if a.preview else None))
