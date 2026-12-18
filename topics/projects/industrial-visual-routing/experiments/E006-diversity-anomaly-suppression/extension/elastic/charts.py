"""All grid positions receive one cell. This avoids interpolating irregular scales."""
import argparse
from pathlib import Path
import numpy as np
import plots6 as p
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analysis6 import keyed
from common6 import R, DS, csv_rows, require

DIR=Path(__file__).resolve().parent
OUT=DIR/'results'
NAMES={'MS1339':'逐层峰值','MS0025':'三层同格前三','MS0740':'后两层 2×2 窗','MS0165':'同格前三加结构'}
STYLE=((p.TEAL,'o'),(p.INDIGO,'s'),(p.ORANGE,'^'),(p.PURPLE,'D'))
TASKS=(('VisA','auroc'),('MVTec','auroc'),('KSDD2','ap'))


def grid(index,q,ts,ws,sig,c):
    fig,panels=plt.subplots(2,3,figsize=(15.6,8.5))
    fig.subplots_adjust(top=.813,left=.063,bottom=.168,right=.956,wspace=.35,hspace=.5)
    p.heading(fig,NAMES[sig]+'触发下，阈值与宽度的共同作用',
        f'E006     /     P9b     /     每格对应一次回答规则     /     端点参考位置 μ + {c:g}σ')
    for i in range(2):
        for j,(ds,key) in enumerate(TASKS):
            k=('micro_tp' if j<2 else 'fp') if i else key
            factor=1 if i else 100
            ax=panels[i,j]
            matrix=np.array([[factor*float(q[ds,index[sig,t,w,c]][k]) for t in ts] for w in ws])
            im=ax.imshow(matrix,cmap='viridis_r' if k=='fp' else 'viridis',aspect='auto',
                      origin='lower',interpolation='none',rasterized=False)
            high=matrix.min() if k=='fp' else matrix.max()
            iy,ix=np.nonzero(matrix==high)
            ax.scatter(ix,iy,marker='s',edgecolor='#151f23',facecolors='none',s=56,lw=1.75)
            ax.set_title(ds+'   /   '+{'fp':'误报（少为好）','micro_tp':'微小检出','auroc':'宏 AUROC %','ap':'宏 AP %'}[k],pad=8)
            ax.set_xticks(range(len(ts)),[f'{t:g}' for t in ts],rotation=90,fontsize=8)
            ax.set_yticks(range(len(ws)),[f'{w:g}' for w in ws],fontsize=8.5)
            if j==0:
                ax.set_ylabel('过渡宽度 w')
            if i:
                ax.set_xlabel('触发中心 t',labelpad=5)
            bar=fig.colorbar(im,ax=ax,fraction=.036,pad=.021)
            bar.outline.set_visible(False)
            bar.ax.tick_params(labelsize=8.6)
    fig.text(.032,.06,'两轴按档位等距排列，浅黄表示本面板较好，黑框标出全部并列最高或误报最少的档位。各面板分别定色。w = 0 时直接二分。',
             color=p.MUTE,fontsize=10.35)
    return fig


def coefficients(index,q,ct):
    fig,panels=plt.subplots(2,3,figsize=(13.6,8.1))
    fig.subplots_adjust(top=.748,left=.06,bottom=.144,right=.975,wspace=.236,hspace=.6)
    p.heading(fig,'用正常波动调整端点参考位置，正负两侧的效果',
              'E006     /     P9b     /     固定 t = 2、w = 2，改变 μ + cσ 中的系数')
    for j,(ds,metric) in enumerate(TASKS):
        for i in range(2):
            k=('micro_tp' if j<2 else 'fp') if i else metric
            ax=panels[i,j]
            ax.set_title(ds+'   /   '+{'fp':'误报（少为好）','micro_tp':'微小检出','auroc':'宏 AUROC %','ap':'宏 AP %'}[k],
                         fontsize=11.5,pad=8)
            ax.set_xscale('symlog',base=2,linthresh=.5,linscale=.67)
            ticks=(-32,-8,-2,-.5,0,.5,2,8,32)
            ax.set_xticks(ticks,[f'{v:g}' for v in ticks],fontsize=9)
            ax.set_xlabel('正常标准差系数 c')
            ax.grid(axis='y')
            ax.axvline(0,c=p.GRIDLINE,lw=1)
            factor=1 if i else 100
            ax.axhline(float(q[ds,'AP192'][k])*factor,c=p.MUTE,ls='--',lw=1.1)
            for sig,(color,m) in zip(NAMES,STYLE,strict=True):
                y=[float(q[ds,index[sig,2.,2.,c]][k])*factor for c in ct]
                ax.plot(ct,y,c=color,marker=m,lw=1.6,ms=3.9)
    lines=[Line2D([],[],c=c,marker=m,label=s,lw=1.7,ms=4.2) for s,(c,m) in zip(NAMES.values(),STYLE,strict=True)]
    lines.append(Line2D([],[],c=p.MUTE,ls='--',lw=1.2,label='AP192'))
    fig.legend(handles=lines,ncol=len(lines),frameon=False,loc='center',bbox_to_anchor=(.5,.837),columnspacing=1.8)
    fig.text(.032,.043,'横轴为对称对数。极端 c 可能使较大的正常波动主导端点顺序。KSDD2 仅 8 张微小异常图，改列误报数。',
             color=p.MUTE,fontsize=10.4)
    return fig


def run(verify,preview):
    p.configure()
    q=keyed(csv_rows(OUT/'comparison.csv'),'dataset','arm')
    params=csv_rows(OUT/'inventory.csv')
    index={(r['signal'],float(r['threshold']),float(r['width']),float(r['c'])):r['arm'] for r in params}
    ts,ws,ct=(sorted({key[i] for key in index}) for i in range(1,4))
    require((len(ts),len(ws),len(ct))==(23,12,21) and len(index)==4301,'unknown scales')
    p.FIGS=OUT/'figures'
    for name,fig in [('cell',grid(index,q,ts,ws,'MS0025',.5)),
                     ('post',grid(index,q,ts,ws,'MS1339',.5)),('c',coefficients(index,q,ct))]:
        print(name,p.display(fig,name,'E006 P9b '+name,verify,R/'tmp/elastic' if preview else None))


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--verify',action='store_true')
    args.add_argument('--preview',action='store_true')
    a=args.parse_args()
    run(a.verify,a.preview)
