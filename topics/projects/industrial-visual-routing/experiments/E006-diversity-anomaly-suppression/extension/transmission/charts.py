"""Display the complete grid and an expanded view around the only VisA strict interval."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common6 import csv_rows, DS, hashfile, load, require, run_dir, R
import plots6 as style
from channel import MODES, SIGNALS, T

OUT=Path(__file__).resolve().parent/'results'
COLOR=(style.BLUE,style.MUTE,style.PURPLE,style.GOLD,style.INDIGO,style.ORANGE,style.TEAL)
SHORT=('各层峰值','三层前三格','后两层前二格加均值','混入 1/8 合并层','分歧门控','第 8 块占一半','后两层前 12 格减均值','三层前六格')


def grid():
    rows=csv_rows(OUT/'curves.csv')
    fig,axes=plt.subplots(2,4,figsize=(15.2,8.1),sharey=True)
    fig.subplots_adjust(left=.062,right=.987,top=.745,bottom=.155,wspace=.088,hspace=.44)
    style.heading(fig,'四档和二档的排序差异取决于异常信号与触发阈值',
                  'E006     /     P13     /     VisA     /     全部 1,848 个参数点     /     单次回答')
    for j,(u,ax) in enumerate(zip(SIGNALS,axes.flat,strict=True)):
        ax.set_title(u+'   '+SHORT[j],loc='left',fontsize=10)
        ax.grid(axis='y')
        ax.axhline(84.55,ls=':',lw=1.1,c=style.INK)
        for k,m in enumerate(MODES):
            points=[r for r in rows if r['dataset']=='VisA' and r['signal']==u and r['mode']==m]
            require(tuple(float(r['t']) for r in points)==T,'incomplete curve')
            ax.plot(range(len(T)),[100*float(r['auroc']) for r in points],color=COLOR[k],
                    lw=1.65 if k in (0,6) else 1.0,alpha=1. if k in (0,6) else .82)
        if j%4==0:
            ax.set_ylabel('宏 AUROC（%）')
        x=[0,7,11,19,25,29,32]
        ax.set_xticks(x,[f'{T[t]:g}' for t in x],fontsize=9)
        ax.set_xlim(-.65,len(T)-.35)
    handles=[Line2D([],[],lw=2,c=c,label=m) for m,c in zip(MODES,COLOR)]
    handles.append(Line2D([],[],lw=1.2,ls=':',c=style.INK,label='P3'))
    fig.legend(handles=handles,ncol=8,frameon=False,loc='center',bbox_to_anchor=(.5,.844))
    fig.text(.034,.071,'横轴为预列的 33 个 t，按档位等距排列，实际间隔不同。纵轴为 12 个产品等权的 AUROC。所有曲线都用正常参考选取端点。',
             fontsize=10,color=style.MUTE)
    fig.text(.034,.032,'H、U、G、J、S 选择两个端点。U4 侧重远档胜率，Min4 优先提高六对档位中最低的胜率。同一端点可重复使用。',fontsize=10,color=style.MUTE)
    return fig


def detail():
    f=run_dir('continuum-test-VisA')
    key='all-MS1266-Min4.npy'
    require(hashfile(f/key)==load(f/'accepted.json')['files'][key],'unverified states')
    table=np.load(f/key,allow_pickle=False)
    ref=next(r for r in csv_rows(OUT/'comparison.csv') if r['dataset']=='VisA' and r['arm']=='TR0000')
    zone=[r for r in csv_rows(OUT/'ranges.csv') if r['dataset']=='VisA' and r['objective']=='strict' and r['limit']=='P3']
    require(len(zone)==1,'different strict ranges')
    a,b=[float(zone[0][k]) for k in ('left_open','right_closed')]
    fig,axes=plt.subplots(3,2,figsize=(13.3,9.2))
    fig.subplots_adjust(left=.082,right=.977,top=.805,hspace=.34,wspace=.22,bottom=.145)
    style.heading(fig,'只有一小段阈值能比 P3 多检、保持误报且提升排序',
                  'E006     /     P13     /     VisA     /     MS1266 × Min4     /     精确阶梯函数')
    for j,(lo,hi) in enumerate(((.75,2.55),(1.36,1.51))):
        axes[0,j].set_title('阈值局部放大' if j else '主要过渡区',loc='left',fontsize=11)
        t=np.asarray([z for z in T if lo<=z<=hi])
        for i,(k,scale,label,col) in enumerate((('micro_tp',1,'微小检出（张）',1),('fp',1,'误报（张）',2),
                                                  ('auroc',100,'宏 AUROC（%）',4))):
            ax=axes[i,j]
            x=table[:,0]
            s=slice(max(0,x.searchsorted(lo)-1),x.searchsorted(hi)+1)
            ax.grid(axis='y')
            ax.axvspan(a,b,color=style.TEAL,alpha=.15)
            ax.axhline(float(ref[k])*scale,c=style.MUTE,ls='--',lw=1.1)
            ax.step(x[s],table[s,col]*scale,where='pre',lw=1.25,c=style.BLUE)
            ax.scatter(t,table[x.searchsorted(t),col]*scale,s=22,color=style.ORANGE,zorder=3)
            ax.set_xlim(lo,hi)
            ax.set_ylabel(label)
            if i<2:
                ax.yaxis.set_major_locator(style.ticker.MaxNLocator(nbins=5,integer=True))
            if i==2:
                ax.set_xlabel('触发阈值 t')
    keys=[Line2D([],[],c=style.BLUE,label='实际分数'),Line2D([],[],c=style.MUTE,ls='--',label='P3'),
          Line2D([],[],c=style.ORANGE,ls='none',marker='o',label='预设阈值'),
          Line2D([],[],c=style.TEAL,alpha=.3,lw=8,label='三项过线')]
    fig.legend(handles=keys,ncol=4,frameon=False,loc='center',bbox_to_anchor=(.5,.876))
    fig.text(.042,.045,f'绿色区间为 ({a:.6f}, {b:.6f}] 的近似标示，共 50 个状态。检出较 P3 多 1 或 2 张，误报同为 51 张。连续区间经过事后筛选。',
             fontsize=10,color=style.MUTE)
    return fig


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--preview',action='store_true')
    q=ap.parse_args()
    style.configure()
    style.FIGS=OUT/'figures'
    for name,func in [('grid',grid),('detail',detail)]:
        print(name,style.display(func(),name,'E006 P13 '+name,q.verify,
                                 R/'tmp/transmission' if q.preview else None))
