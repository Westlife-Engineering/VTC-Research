"""Ordered vs unordered saturation and the scale of the original five terms."""
import argparse
from pathlib import Path

import numpy as np
import plots6 as p
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common6 import R,DS,csv_rows,require

OUT=Path(__file__).resolve().parent/'results'
COLORS=(p.TEAL,p.ORANGE,p.INDIGO)


def values(rows,key):
    return np.asarray([float(r[key]) for r in rows])


def upper():
    fig,axes=plt.subplots(2,2,figsize=(13.25,8.9))
    fig.subplots_adjust(top=.78,bottom=.124,left=.082,right=.974,wspace=.20,hspace=.49)
    p.heading(fig,'相同的 192 个格子，比相同的选择次序更早出现',
        'E006      /      P8      /      876 张整图留出的正常参考      /      192 步贪心      /      CPU FP32')
    ws=[r for r in csv_rows(OUT/'weight_scan.csv') if r['dataset']=='ALL' and float(r['level'])>0]
    bs=[r for r in csv_rows(OUT/'limit_path_scan.csv') if r['dataset']=='ALL' and float(r['level'])>0]
    handles=[]
    for j,(title,rows,xmin,xmax,tick,stem,proof,legend) in enumerate([
            ('A    λ 逼近 0，比较纯多样性 V',ws,-30,2,4,'v_','certified_below_mean','全序'),
            ('B    λ 增大，比较纯异常 AN',ws,0,34,4,'','certified_all_above_mean','集合'),
            ('C    固定 β 增大，比较完全抑制路径',[r for r in bs if r['mode']=='fixed'],-4,30,4,
                '','certified_mean','全序'),
            ('D    线性终值 B 增大，比较完全抑制路径',[r for r in bs if r['mode']=='linear'],-4,30,4,
                '','certified_mean','全序')]):
        ax=axes.flat[j]
        ax.set_title(title,loc='left',fontsize=12,pad=9)
        x=np.log2(values(rows,'level'))
        require((np.diff(x)>0).all() and len(x)==(68 if j<2 else 34),'level order')
        for i,(key,label,style) in enumerate([(stem+'same_set_mean','实测同集合','o-'),
                                                (stem+'same_order_mean','实测同次序','^-'),
                                                (proof,'充分保证','--')]):
            y=values(rows,key)*100
            ax.plot(x,y,style,color=COLORS[i],markersize=3.5,lw=1.8)
            if not j:
                handles.append(Line2D([],[],c=COLORS[i],ls='--' if i==2 else '-',lw=1.8,
                            marker=style[0] if i!=2 else None,label=label))
        ax.grid(axis='y')
        ax.set_xlim(xmin-.5,xmax+.5)
        ax.set_xticks(range(xmin,xmax+1,tick))
        ax.set_ylim(-4,104)
        ax.set_yticks([0,25,50,75,100])
        ax.set_xlabel(('log₂ λ','log₂ λ','log₂ β','log₂ B')[j])
        ax.set_ylabel('符合条件的图像比例（%）')
        ax.text(.035 if j==0 else .965,.16,'虚线保证'+legend,fontsize=9.5,c=p.INDIGO,
                ha='left' if j==0 else 'right',transform=ax.transAxes)
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.848),ncol=3,frameon=False,columnspacing=3)
    fig.text(.036,.032,'A、B 关闭扣分。C、D 固定 λ=4，完全抑制指仅把正覆盖格的剩余异常度截为零。横轴是二进制指数。折线只连接已测档位。',
             fontsize=10,color=p.MUTE)
    return fig


def mechanism():
    fig,axes=plt.subplots(2,3,figsize=(14.2,8.7))
    fig.subplots_adjust(top=.77,bottom=.138,left=.072,right=.974,wspace=.247,hspace=.43)
    p.heading(fig,'贪心前缀在变，分数的相对尺度也在变',
          'E006      /      P8      /      在 ST 的前缀上重放      /      λ=4      /      每图 576 取 192')
    src=csv_rows(OUT/'geometry_prefix.csv')
    handles=[]
    for j,ds in enumerate(DS):
        rows=[r for r in src if r['dataset']==ds and r['category']=='ALL']
        x=values(rows,'step')
        require(len(x)==9 and (np.diff(x)>0).all(),'prefix order')
        for i in range(2):
            ax=axes[i,j]
            ax.set_title(f'{ds}   /   {rows[0]["n"]} 张',loc='left',fontsize=12,pad=8)
            ax.set_xticks([0,32,64,96,128,160,191])
            ax.grid(axis='y')
            ax.set_xlabel('已选格数')
            if i==0:
                ax.set_ylabel('IQR(D) / IQR(A)')
                ax.plot(x,values(rows,'equal_lambda_p50'),'o-',lw=2.,markersize=4.,c=p.INDIGO)
                ax.fill_between(x,values(rows,'equal_lambda_p10'),values(rows,'equal_lambda_p90'),
                                color=p.INDIGO,alpha=.135,linewidth=0)
            else:
                ax.set_ylabel('扣除异常度份额（%）')
                for h,(stem,label) in enumerate([('weak','固定 β=0.1'),('medium','固定 β=0.25'),('full','固定 β=1')]):
                    ax.plot(x,values(rows,stem+'_share_p50')*100,'o-',lw=1.9,markersize=4.,c=COLORS[h])
                    if j==0:
                        handles.append(Line2D([],[],lw=1.9,c=COLORS[h],marker='o',label=label))
                ax.set_ylim(-4,104)
    low=min(ax.get_ylim()[0] for ax in axes[0])
    high=max(ax.get_ylim()[1] for ax in axes[0])
    for ax in axes[0]:
        ax.set_ylim(low,high)
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.841),ncol=3,frameon=False,columnspacing=3)
    fig.text(.034,.039,'上排为分布宽度比的中位数，阴影为图像间 10% 至 90% 分位。下排为未选格总异常度中扣除份额的中位数，计算时固定 ST 已选格。',
             fontsize=10,color=p.MUTE)
    return fig


def run(preview,verify):
    p.configure()
    p.FIGS=OUT/'figures'
    for name,plot in [('saturation',upper),('prefix',mechanism)]:
        print(name,p.display(plot(),name,'E006 P8 '+name,verify,R/'tmp/geometry' if preview else None))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--preview',action='store_true')
    args=ap.parse_args()
    run(args.preview,args.verify)
