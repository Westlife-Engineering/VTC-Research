"""Curves for the release. All horizontal positions are the actual evaluated settings."""
import argparse
from pathlib import Path
import os

import numpy as np
import plots6 as p
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analysis6 import keyed
from common6 import DS, R, csv_rows, require

OUT=Path(__file__).resolve().parent/'results'


def series(table,key):
    return {ds:keyed([r for r in table if r['dataset']==ds],key) for ds in DS}


def draw(ax,idx,items,metric,xlabel,scale=1.,control='AP192'):
    base=float(idx[control][metric])*scale
    ax.axhline(base,color=p.INK,ls='--',lw=1.2)
    ticks=set()
    for label,color,marker,fn,x in items:
        ticks.update(x)
        y=[float(idx[fn(k)][metric])*scale for k in x]
        ax.plot(x,y,marker=marker,ms=5.3,lw=1.75,c=color,label=label,alpha=.96)
    ax.set_xticks(sorted(ticks))
    ax.set_xlabel(xlabel)
    ax.grid(axis='y')
    ax.margins(x=.04,y=.1)


def legend(fig,items,y,control='AP192',cols=5):
    handles=[Line2D([],[],color=color,marker=shape,markersize=5.3,label=name,lw=1.8)
             for name,color,shape,_,_ in items]
    handles.append(Line2D([],[],color=p.INK,label=control,ls='--',lw=1.2))
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,y),ncol=cols,
               handlelength=2.1,columnspacing=2.,frameon=False,fontsize=10.4)


def curves(v):
    fig,panels=plt.subplots(2,3,figsize=(13.85,8.4))
    fig.subplots_adjust(left=.065,right=.976,top=.773,bottom=.13,hspace=.69,wspace=.23)
    p.heading(fig,'目标位置与正常回答偏移，哪一个改变了工作点？',
              'E006     /     P2     /     VisA     /     722 张微小图，962 张正常图     /     单次 Qwen 读出')
    m=(2,3,5,8,10,20)
    t=(24,26,28,29,30,31,32)
    groups=[
        [('中心和邻域',p.TEAL,'o',lambda k:f'G_align_6_ring_{k}',m),
         ('平移半幅',p.ORANGE,'s',lambda k:f'G_align_6_shift_{k}',m),
         ('只看中心',p.INDIGO,'^',lambda k:f'G_align_6_core_{k}',m),
         ('全图分块',p.PURPLE,'D',lambda k:f'G_grid_{k}',m)],
        [('硬切换',p.TEAL,'o',lambda k:f'H_support6_{k}_extremes',t),
         ('按均值插值',p.INDIGO,'^',lambda k:f'S_support6_{k}_nearest',t[:-1]),
         ('仅加偏移',p.ORANGE,'s',lambda k:f'ONLY_H_support6_{k}_extremes',t),
         ('扣去偏移',p.PURPLE,'D',lambda k:f'REM_H_support6_{k}_extremes',t)]]
    titles=(('micro_tp','微小检出  /  张',1),('fp','误报  /  张',1),('auroc','宏 AUROC  /  %',100))
    for i,items in enumerate(groups):
        legend(fig,items,(.844,.461)[i])
        for j,(key,title,scale) in enumerate(titles):
            ax=panels[i,j]
            draw(ax,v,items,key,('按 W₁ 距离保留的候选数','触发分位的分子  t / 32')[i],scale)
            ax.set_title(title,pad=9,fontsize=11.4)
    fig.text(.032,.036,'上排固定同格融合的 6 个种子。下排固定邻域支持分，橙色与紫色是硬切换的分数诊断。每条曲线逐点重新按产品校准。',color=p.MUTE,fontsize=10.6)
    return fig


def transfer(z):
    fig,axs=plt.subplots(1,3,figsize=(13.95,5.5))
    fig.subplots_adjust(left=.063,right=.975,top=.675,bottom=.235,wspace=.24)
    p.heading(fig,'切换越早，三个数据集能否同时受益？','E006     /     P2     /     按正常回答均值插值     /     同一策略跨库')
    t=(24,26,28,29,30,31)
    kinds=(('16 块前六',p.BLUE,'s','16x6'),('同格峰值',p.ORANGE,'o','align1'),
           ('同格前六',p.TEAL,'^','align6'),('邻域前六',p.PURPLE,'D','support6'))
    items=[(name,color,shape,lambda k,s=signal:f'S_{s}_{k}_nearest',t) for name,color,shape,signal in kinds]
    legend(fig,items,.786)
    for ax,ds,key,title in zip(axs,DS,('micro_tp','micro_tp','ap'),
               ('VisA  ·  微小检出 / 722','MVTec  ·  微小检出 / 123','KSDD2  ·  AP / %'),strict=True):
        draw(ax,z[ds],items,key,'触发分位的分子  t / 32',100 if key=='ap' else 1)
        ax.set_title(title,fontsize=12,pad=9)
    fig.text(.032,.054,'各产品使用自身留一正常参考的经验分位和独立校准。微小检出未固定测试误报率，完整误报与同 5% FPR 插值见数表。',color=p.MUTE,fontsize=10.6)
    return fig


def attribution(v,w):
    fig,panels=plt.subplots(1,2,figsize=(13.55,6.4))
    fig.subplots_adjust(left=.076,right=.965,top=.72,bottom=.185,wspace=.25)
    p.heading(fig,'比较两张图时，送进相同选择器的图对贡献了多少？',
              'E006     /     P2     /     VisA     /     726 条单次回答规则相对 AP192 的 AUROC 变化')
    colors={'location':p.MUTE,'context':p.MUTE,'matched':p.BLUE,'band':p.PURPLE,
            'hard':p.ORANGE,'soft':p.TEAL}
    names={'location':'位置与分块','matched':'触发后匹配','band':'均值加位置','hard':'硬切换','soft':'平滑切换'}
    for ax,source,title in zip(panels,('actual_within','actual_across'),
                              ('两张图使用同一选择器','两张图使用不同选择器'),strict=True):
        for role,color in colors.items():
            arms=[k for k in w if v[k]['role']==role]
            x=np.array([float(w[a][source]) for a in arms])*100
            y=np.array([float(v[a]['auroc'])-float(v['AP192']['auroc']) for a in arms])*100
            ax.scatter(x,y,facecolor=color,edgecolor='white',s=24,alpha=.69,lw=.45)
        ax.axhline(0,color=p.MUTE,lw=.8)
        ax.axvline(0,color=p.MUTE,lw=.8,ls='--')
        ax.set_title(title,fontsize=12,pad=10)
        ax.set_xlabel('该部分贡献  /  百分点')
        ax.set_ylabel('总变化  /  百分点')
        ax.grid()
    left=min(ax.get_xlim()[0] for ax in panels)
    right=max(ax.get_xlim()[1] for ax in panels)
    for ax in panels:
        ax.set_xlim(left,right)
    fig.legend(handles=[Line2D([],[],lw=0,color=colors[k],marker='o',label=name)
               for k,name in names.items()],ncol=5,loc='center',bbox_to_anchor=(.51,.798),frameon=False)
    fig.text(.032,.044,'每个点是一条规则。每个产品先以全部正负图对为分母计算两部分贡献，再取产品平均。左右横坐标之和等于对应规则的纵坐标。',fontsize=10.4,color=p.MUTE)
    return fig


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--preview',action='store_true')
    args=ap.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    p.configure()
    p.FIGS=OUT/'figures'
    q=series(csv_rows(OUT/'comparison.csv'),'arm')
    v=q['VisA']
    w=series(csv_rows(OUT/'partition.csv'),'arm')['VisA']
    require(len(w)==726,'missing policy')
    for k,name,fig in (('context','候选数与偏移控制',curves(v)),('transfer','触发点与跨库表现',transfer(q)),
                       ('partition','同一与不同选择器的贡献',attribution(v,w))):
        print(k,p.display(fig,k,name,args.verify,R/'tmp/context-preview' if args.preview else None))


if __name__=='__main__':
    main()
