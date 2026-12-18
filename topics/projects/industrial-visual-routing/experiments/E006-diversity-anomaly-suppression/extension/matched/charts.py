"""Response-controlled evidence contrasts. Three-seed mean and paired simultaneous bands."""
import argparse
from pathlib import Path
import numpy as np
import plots6 as p
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analysis6 import keyed
from common6 import R, DS, csv_rows, require

OUT=Path(__file__).resolve().parent/'results'
COLORS=(p.TEAL,p.ORANGE,p.INDIGO,p.PURPLE)
STYLES=('o','^','s','D')
TITLES={'AP192':'AP192','EL1339':'逐层峰值','EL0580':'后两层','EL2170':'三层同格'}


def draw(k,ref,m):
    fig,axes=plt.subplots(2,3,figsize=(14.15,8.4))
    fig.subplots_adjust(top=.764,bottom=.145,left=.065,right=.975,wspace=.232,hspace=.46)
    p.heading(fig,'覆盖高分格的价值取决于原来的选点规则',
              'E006     /     P11     /     正常回答均值匹配     /     三个种子的指标差等权平均')
    handles=[]
    for j,(ds,metric) in enumerate([('VisA','micro_tp'),('MVTec','auroc'),('KSDD2','ap')]):
        unit=1. if j==0 else 100.
        for i,effect in enumerate(('mean_direction','mean_parent')):
            ax=axes[i,j]
            header=('多留组 − 少留组' if i==0 else '多留组 − 原目标')
            label=('微小检出差（张）','宏 AUROC 差（百分点）','AP 差（百分点）')[j]
            ax.set_title(f'{ds}    /    '+header,fontsize=11.5,pad=9)
            ax.grid(axis='y')
            ax.axhline(0,c=p.MUTE,lw=1.,zorder=1)
            ax.set_xticks(np.arange(len(k)),[str(a) for a in k])
            if i:
                ax.set_xlabel('三层同格异常分前 k 格')
            ax.set_ylabel(label,fontsize=9.5)
            for b,(base,name) in enumerate(TITLES.items()):
                lines=[m[effect][ds,ref[base,x],metric] for x in k]
                x=np.arange(len(k))+(.07*b-.1)
                y=np.array([float(a['delta'])*unit for a in lines])
                l=np.array([float(a['joint_low'])*unit for a in lines])
                h=np.array([float(a['joint_high'])*unit for a in lines])
                ax.plot(x,y,color=COLORS[b],marker=STYLES[b],markersize=4.5,lw=1.65)
                if b==0:
                    ax.fill_between(x,l,h,color=COLORS[b],alpha=.1,linewidth=0)
                if not i+j:
                    handles.append(Line2D([],[],color=COLORS[b],marker=STYLES[b],label=name))
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.835),frameon=False,
               ncol=4,columnspacing=2.5)
    fig.text(.033,.048,'上排比较尽量多留和尽量少留。下排比较尽量多留和改变前的目标。浅色带只画 AP192 的 95% 同时区间，分别覆盖 332、664 项。',
             fontsize=10,color=p.MUTE)
    return fig


def scatter(seeds):
    fig,axes=plt.subplots(1,3,figsize=(14.4,5.65))
    fig.subplots_adjust(top=.68,bottom=.235,left=.068,right=.974,wspace=.258)
    p.heading(fig,'相对自己的起点，微小检出、误报与排序怎样变化',
              'E006     /     P11     /     VisA     /     每点为三个种子的平均差     /     共 664 个方案')
    handles=[]
    for j,(key,label,f) in enumerate((('micro_tp','微小检出差（张）',1),('fp','误报差（越低越好）',1),
                              ('auroc','宏 AUROC 差（百分点）',100))):
        ax=axes[j]
        ax.grid(axis='y')
        ax.axhline(0,c=p.MUTE,lw=1,ls='--')
        for i,(b,name) in enumerate(TITLES.items()):
            part=[r for r in seeds if r['dataset']=='VisA' and r['base']==b]
            y=sorted(f*float(r[key+'_delta']) for r in part)
            x=(np.arange(len(y))+.5)*100./len(y)
            ax.plot(x,y,c=COLORS[i],label=name,lw=1.7)
            if j==0:
                handles.append(Line2D([],[],lw=1.9,c=COLORS[i],label=f'{name}   ({len(y)})'))
        ax.set_xlim(-2,102)
        ax.set_ylabel(label,fontsize=10)
        ax.set_xlabel('组内从小到大排列的百分位')
    fig.legend(handles=handles,ncol=4,loc='center',bbox_to_anchor=(.5,.757),frameon=False)
    fig.text(.033,.065,'四个目标的原图、原模型和回答协议相同。三列分别排序，不能按横坐标将某个方案跨图配对。所有均值均用同三种子。',
             fontsize=10,color=p.MUTE)
    return fig


def run(verify,preview):
    p.configure()
    utilities={r['utility']:int(r['weight']) for r in csv_rows(OUT/'utilities.csv') if r['anomaly']=='top'}
    k=sorted(utilities.values())
    ref={(r['base'],utilities[r['utility']]):r['arm'] for r in csv_rows(OUT/'inventory.csv')
         if r['utility'] in utilities and r['group']=='full' and r['direction']=='high' and r['seed']=='42'}
    require(len(k)==8 and len(ref)==32,'support grid')
    m={name:keyed(csv_rows(OUT/(name+'.csv')),'dataset','contrast','metric')
       for name in ('mean_direction','mean_parent')}
    p.FIGS=OUT/'figures'
    for name,fig in [('coverage',draw(k,ref,m)),('difference',scatter(csv_rows(OUT/'seeds.csv')))]:
        print(name,p.display(fig,name,'E006 P11 '+name,verify,R/'tmp/matched' if preview else None))


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--verify',action='store_true')
    args.add_argument('--preview',action='store_true')
    a=args.parse_args()
    run(a.verify,a.preview)
