"""Rebuild all P3 curves from the public table. No test-specific parameter labels."""
import argparse
import os
from pathlib import Path

import numpy as np
import plots6 as p
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analysis6 import keyed
from common6 import DS, R, csv_rows, require

OUT=Path(__file__).resolve().parent/'results'


def legend(fig,items,y,control):
    markers=[Line2D([],[],lw=1.9,c=color,label=name,marker=mark,ms=5)
             for name,color,mark,_ in items]
    markers.append(Line2D([],[],ls='--',lw=1.1,color=p.INK,label=control))
    fig.legend(handles=markers,loc='center',bbox_to_anchor=(.5,y),ncol=len(markers),
               frameon=False,fontsize=10.2,columnspacing=1.55)


def render(ax,q,items,x,keys,tags,base,log=False):
    for j,((field,metric,scale),label) in enumerate(zip(keys,tags,strict=True)):
        panel=ax[j]
        panel.axhline(float(q[base][field])*scale,c=p.INK,lw=1.1,ls='--')
        for name,c,m,f in items:
            panel.plot(x,[float(q[f(k)][field])*scale for k in x],marker=m,c=c,ms=5.2,lw=1.8)
        if log:
            panel.set_xscale('log',base=2)
        panel.set_xticks(x,[f'{t:g}' for t in x])
        panel.grid(axis='y')
        panel.set_title(metric,pad=10,fontsize=11.6)
        panel.margins(x=.046,y=.095)
        panel.set_xlabel(label)


def pooling(q):
    k=(1,3,6,12,24,48)
    fig,panels=plt.subplots(2,3,figsize=(13.45,7.85))
    fig.subplots_adjust(left=.066,right=.968,top=.735,bottom=.13,hspace=.58,wspace=.215)
    p.heading(fig,'先合并位置，还是先汇总每一层的高分？',
               'E006     /     P3     /     VisA     /     直接视觉信号，仅作独立检测对照')
    kinds=[('同格原值',p.PURPLE,'s','raw'),('同格稳健标准化',p.TEAL,'o','cell'),
           ('分层稳健标准化',p.INDIGO,'^','post'),('分层均值与标准差',p.ORANGE,'D','sd')]
    keys=(('micro_tp','微小检出  /  722',1),('fp','误报  /  962',1),('auroc','宏 AUROC  /  %',100))
    for i in range(2):
        items=[(n,c,m,lambda k,s=kind:f'DET_{s}_three_{k}_{i}') for n,c,m,kind in kinds]
        render(panels[i],q,items,k,keys,['最高分格数  k']*3,'AnomalyDINO672',True)
    legend(fig,items,.819,'AnomalyDINO672')
    fig.text(.033,.041,'上排保留原幅度，下排扣除图内 576 格的均值。固定使用第 8、16、24 块。横轴按对数间距排列，所有点单独校准。',fontsize=10.5,color=p.MUTE)
    return fig


def triggers(q):
    fig,panels=plt.subplots(2,3,figsize=(13.65,8.1))
    fig.subplots_adjust(left=.065,right=.97,top=.749,bottom=.132,hspace=.55,wspace=.225)
    p.heading(fig,'风险阈值和正常回答波动如何改变实际读出？',
              'E006     /     P3     /     VisA     /     同一张图只用一个公式端点和一次语言回答')
    kinds=[('c = -1.645',p.PURPLE,'v','minus'),('c = -0.5',p.BLUE,'s','below'),
           ('c = 0',p.TEAL,'o','avg'),('c = 0.5',p.ORANGE,'D','above'),('c = 1.645',p.GOLD,'^','plus')]
    keys=(('micro_tp','微小检出  /  722',1),('fp','误报  /  962',1),('auroc','宏 AUROC  /  %',100))
    for j in range(2):
        if j==0:
            im=[(n,c,m,lambda k,s=code:f'Q{k}_post_three_1_0_{s}') for n,c,m,code in kinds]
            x=(26,28,29,30,31)
            label='Q  ·  经验分位分子  /  32'
        else:
            im=[(n,c,m,lambda k,s=code:f'Z{int(2*k)}_post_three_1_0_{s}') for n,c,m,code in kinds]
            x=(1,1.5,2,2.5,3,4)
            label='Z  ·  稳健标准差倍数'
        render(panels[j],q,im,x,keys,[label]*3,'AP192')
    legend(fig,im,.83,'AP192')
    fig.text(.032,.044,'各视觉层先取峰值并按正常参考标准化，再做三层平均。c 只改变选择器的参考量 μ + cσ。各点用原始读出独立校准。',color=p.MUTE,fontsize=10.4)
    return fig


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--preview',action='store_true')
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    p.configure()
    p.FIGS=OUT/'figures'
    q=keyed([x for x in csv_rows(OUT/'comparison.csv') if x['dataset']=='VisA'],'arm')
    require(len(q)==1875,'result rows')
    for k,name,f in (('pooling','跨层融合与高分格数',pooling),('risk','视觉风险与正常回答尾部',triggers)):
        print(k,p.display(f(q),k,name,args.verify,R/'tmp/severity-preview' if args.preview else None))


if __name__=='__main__':
    main()
