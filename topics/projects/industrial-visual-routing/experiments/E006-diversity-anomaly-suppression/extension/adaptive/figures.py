"""Rebuild the adaptive charts from released numbers, without GPU use."""
import argparse
import os
import numpy as np
import plots6 as p
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

from common6 import R, csv_rows, require
from analysis6 import keyed
from policy_run import OUT
from policy import FORMULA, GATE, LEVEL
from public_tables import FAMILY

SHORT=('V','AN','ST','DY','AN16','AP192','SETS','ADoRe','ADoRe-R','D1·5','D1·10','D2',
       'A2·8','A2·16','A2·24','A3','B1','线性·.2','线性·1','局部·2')
NAMES=dict(zip((*FORMULA,'ref_low','ref_high'),(*SHORT,'低均值','高均值'),strict=True))
BASES=[('AP192','D1_neighbors_10'),('A2_block_8','D1_neighbors_10'),('SETS_VLM','D1_neighbors_10'),
       ('ref_low','ref_high'),('ref_low','AP192'),('AP192','ref_high')]


def pick(x,y,signal=GATE,q=LEVEL):
    a=f'SW_{x}_to_{y}'
    return a if (signal,q)==(GATE,LEVEL) else a+f'__{signal}_q{q}'


def detail(k,ds='VisA'):
    return keyed([r for r in csv_rows(OUT/(k+'.csv')) if r['dataset']==ds],'arm')


def matrix(scores):
    fig,ax=plt.subplots(figsize=(13.65,11.45))
    fig.subplots_adjust(left=.119,right=.965,bottom=.096,top=.824)
    p.heading(fig,'同样的两个端点，切换方向会改变结果','E006     /     VisA     /     20 个固定端点     /     第 16 块最强六格，正常留出分位 95%')
    fig.text(.032,.90,'行是低偏离时采用的选择器，列是高偏离时采用的选择器。数字为相对 AP192 多检出的微小图数。',color=p.MUTE,fontsize=11.5)
    size=len(FORMULA)
    diff=np.zeros((size,size))
    base=int(scores['AP192']['micro_tp'])
    cmap=LinearSegmentedColormap.from_list('signed',['#a63e24','#fff1df','#f7f9fb','#c6ebe1','#00675f'],N=257)
    norm=TwoSlopeNorm(vcenter=0,vmin=-70,vmax=20)
    for i,x in enumerate(FORMULA):
        for j,y in enumerate(FORMULA):
            a=x if x==y else pick(x,y)
            gap=int(scores[a]['micro_tp'])-base
            diff[i,j]=gap
            same=i==j
            passed=not same and int(scores[a]['AP192_strict'])
            bg=p.LIGHT if same else cmap(norm(gap))
            dark=(gap>13 or gap< -53) and not same
            ax.add_patch(Rectangle((j-.49,i-.48),.98,.96,fc=bg,ec=p.INK if passed else 'white',lw=1.6 if passed else .55))
            ax.text(j,i,str(gap) if gap<=0 else f'+{gap}',ha='center',va='center',fontsize=10.5,
                    color='white' if dark else p.MUTE if same else p.INK,weight='bold' if passed else 'normal')
    ax.set(xlim=(-.5,size-.5),ylim=(size-.5,-.5))
    ax.set_xticks(range(size),SHORT,fontsize=10.0,rotation=32,ha='left',rotation_mode='anchor')
    ax.xaxis.tick_top()
    ax.set_yticks(range(size),SHORT,fontsize=11.)
    ax.tick_params(pad=5)
    fig.text(.032,.055,'深框表示检出增加、误报不增加且宏 AUROC 不降低。对角线浅灰格为固定端点，不计入 380 次有向比较。',color=p.MUTE,fontsize=11)
    fig.text(.032,.024,'微小图 722 张，正常图 962 张。AP192 检出 299 张，误报 55 张。色阶在 -70 和 +20 截断，格内数字未截断。',color=p.MUTE)
    return fig


def shifts(scores,diag):
    fig,axs=plt.subplots(2,3,figsize=(13.7,7.28))
    fig.subplots_adjust(left=.064,right=.983,top=.765,bottom=.121,hspace=.52,wspace=.22)
    p.heading(fig,'跨过触发分位时，有多少变化可以由分支偏移解释？','E006     /     VisA     /     第 16 块最强六格     /     相同两条分支')
    cols=[('raw','每图重放一条路径',p.TEAL,'o'),('only','仅加正常均值差',p.ORANGE,'s'),
          ('removed','扣除正常均值差',p.INDIGO,'D')]
    handles=[Line2D([],[],color=c,lw=2,marker=m,ms=5,label=name) for k,name,c,m in cols]
    handles.append(Line2D([],[],color=p.MUTE,ls='--',label='固定 AP192'))
    fig.legend(handles=handles,frameon=False,ncol=4,bbox_to_anchor=(.025,.857),loc='center left',fontsize=11.)
    base=int(scores['AP192']['micro_tp'])
    levels=[750,875,950,1000]
    for ax,(x,y) in zip(axs.flat,BASES,strict=True):
        ax.set_title(NAMES[x]+'  →  '+NAMES[y],loc='left',pad=8,fontsize=12.2)
        ax.axhline(base,color=p.MUTE,ls='--',lw=1.25)
        for k,name,c,m in cols:
            values=[int(diag[pick(x,y,q=q)][k+'_micro_tp']) for q in levels]
            ax.plot(range(4),values,lw=2,color=c,marker=m,ms=6,mew=.65,mec='white')
        ax.set_xticks(range(4),['75%','87.5%','95%','100%'])
        ax.set_yticks([250,275,300,325,350])
        ax.set_ylim(233,352)
        ax.grid(axis='y')
        ax.set_xlim(-.11,3.12)
    fig.text(.032,.039,'纵轴为微小检出张数。横轴为正常库留出分位，按档位等距排列。每种分数用自己的正常校准阈值，橙色与蓝色为回顾性诊断。',color=p.MUTE,fontsize=10.5)
    return fig


def gap(scores,diag):
    use=[a for a in FAMILY if int(scores[a]['AP192_strict'])]
    fig,ax=plt.subplots(1,2,figsize=(13.5,6.15))
    fig.subplots_adjust(left=.077,right=.962,top=.735,bottom=.2,wspace=.26)
    p.heading(fig,'同一批 68 条过线规则中，收益主要出现在哪些样本对？','E006     /     VisA     /     相对于 AP192 的宏 AUROC 变化，单位为百分点')
    fig.text(.033,.796,'每个点是一条规则，绿色标记同时满足三项严格比较的点估计。两图都包含完整 537 条规则。',fontsize=11,color=p.MUTE)
    for j,(k,title,domain) in enumerate([('auc_gap_within','同侧样本对的贡献',(-15.8,8.3)),
                                         ('auc_gap_across','异侧样本对的贡献',(-15.8,8.3))]):
        panel=ax[j]
        panel.set_title(title,fontsize=12.2,pad=12)
        for flag in (False,True):
            arr=[a for a in FAMILY if (a in use)==flag]
            x=[float(diag[a][k])*100 for a in arr]
            y=[float(diag[a]['raw_auc_gap'])*100 for a in arr]
            require(min(x)>domain[0] and max(x)<domain[1],'plot outside bounds')
            panel.scatter(x,y,alpha=.84 if flag else .48,s=27 if flag else 18,
                          facecolor=p.TEAL if flag else '#8499b0',edgecolor='white',linewidth=.38)
        panel.set_xlabel('该部分贡献  /  百分点')
        panel.set_ylim(-15.5,7.5)
        panel.set_xlim(*domain)
        panel.axhline(0,color=p.MUTE,lw=.85)
        panel.axvline(0,color=p.MUTE,ls='--',lw=.85)
        panel.grid()
        panel.set_ylabel('总增量  /  百分点')
    fig.text(.032,.042,'同侧表示一张阳性和一张正常图落在触发条件的同一侧。两项均按产品内全部正负对计权，再按产品平均，两项相加等于纵轴。',fontsize=10.4,color=p.MUTE)
    return fig


def run(verify,preview):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    p.configure()
    p.FIGS=OUT/'figures'
    scores=detail('comparison')
    diag=detail('offsets')
    require(set(diag)==set(FAMILY),'missing rows')
    for name,heading,fig in [('switch','各对选择器的检出变化',matrix(scores)),('offset','触发分位与读出偏移',shifts(scores,diag)),
                             ('pairs','按触发条件分解宏 AUROC',gap(scores,diag))]:
        print(name,p.display(fig,name,heading,verify,R/'tmp/adaptive-preview' if preview else None))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--preview',action='store_true')
    args=ap.parse_args()
    run(args.verify,args.preview)
