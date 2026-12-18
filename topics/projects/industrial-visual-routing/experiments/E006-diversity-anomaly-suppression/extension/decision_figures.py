"""Normal-response analyses, with exactly matched field and routing budgets on each panel."""
import argparse
from pathlib import Path
import os
import numpy as np
import plots6 as p
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analysis6 import keyed
from common6 import R, csv_rows, require

DIR=Path(__file__).resolve().parent
MODES={'P6':[('baseline','全库'),('common','共同'),('relative','相对'),('both','联合'),('reverse','反向共同')],
       'P7':[('global','全库'),('common','共同'),('relative','相对'),('joint','联合'),('adaptive','自适应范围')]}
STYLE=[(p.INK,'s'),(p.INDIGO,'^'),(p.ORANGE,'d'),(p.TEAL,'o'),(p.PURPLE,'v')]
METRICS=(('micro_tp','微小检出  /  722',1),('fp','误报  /  962',1),('auroc','宏 AUROC  /  %',100))


def curves(stage,q,params,extra):
    fig,ax=plt.subplots(2,3,figsize=(13.5,7.9))
    fig.subplots_adjust(top=.731,bottom=.138,left=.064,right=.969,wspace=.219,hspace=.59)
    p.heading(fig,'相似正常图的响应可以预测该选哪条公式吗？' if stage=='P6' else
              '先看各公式实际选择的格，能否改善一次回答？',
              f'E006     /     {stage}     /     VisA     /     相同参考图、192 个原行和一次读出')
    lines=[]
    modes=MODES[stage]
    for j,(signal,rowlabel) in enumerate((('post_three_1_0','逐层峰值'),('cell_three_3_0','对齐前三格'))):
        for i,(field,name,scale) in enumerate(METRICS):
            panel=ax[j,i]
            panel.set_title(name,fontsize=11.7,pad=9)
            panel.grid(axis='y')
            panel.margins(y=.105)
            panel.axhline(float(q['AP192'][field])*scale,ls='--',color=p.MUTE,lw=1.25)
            for (mode,label),(color,marker) in zip(modes,STYLE,strict=True):
                pairs=[]
                for a,v in params.items():
                    if not(v['signal']==signal and v['mode']==mode and float(v['c'])==.5):
                        continue
                    if extra:
                        if v['group']!='core' or float(v['threshold'])!=2.:
                            continue
                        variable=float(v['width'])
                        xlabel='过渡宽度  w'
                    else:
                        if v['group']!='core' or float(v['width'])!=2.:
                            continue
                        variable=float(v['threshold'])
                        xlabel='触发中心  t'
                    pairs.append((variable,float(q[a][field])*scale))
                require(len(pairs)==(3 if extra else 4),'unmatched curve')
                x,y=zip(*sorted(pairs))
                obj,=panel.plot(x,y,label=label,c=color,marker=marker,lw=1.82,ms=5)
                if not i and not j:
                    lines.append(obj)
            if extra:
                panel.set_xscale('log',base=2)
            panel.set_xticks(x,[f'{z:g}' for z in x])
            panel.set_xlabel(rowlabel+'  /  '+xlabel,fontsize=10.4)
    lines.append(Line2D([],[],ls='--',lw=1.2,color=p.MUTE,label='AP192'))
    fig.legend(handles=lines,loc='center',bbox_to_anchor=(.5,.827),ncol=len(lines),
               frameon=False,fontsize=10.4,columnspacing=1.6)
    label='固定触发中心 2' if extra else '固定过渡宽度 2'
    fig.text(.033,.046,f'{label}，按正常回答均值加半个标准差确定参考位置。每点独立校准。误报越低越好，其余两项越高越好。',
             color=p.MUTE,fontsize=10.5)
    return fig


def averages(out,stage):
    values=keyed([r for r in csv_rows(out/'average.csv') if r['dataset']=='VisA'],'contrast','metric')
    labels={'common':'共同','relative':'相对','both':'联合','joint':'联合','reverse':'反向共同',
            'anti':'反向相对','damped':'半量相对','boost':'双量相对','relative_clip':'相对且截断',
            'reverse_joint':'反向共同 + 相对','adaptive':'自适应范围','adaptive_anti':'自适应反向',
            'adaptive_boost':'自适应双量','adaptive_joint':'自适应联合',
            'adaptive_reverse':'自适应反向共同','half':'半量共同','double':'双量共同',
            'limited':'共同且截断','bounded':'联合且截断'}
    modes=[a for a,k in values if k=='micro_tp']
    n=len(modes)
    fig,axes=plt.subplots(1,3,figsize=(13.15,3.1+.38*n))
    size=fig.get_figheight()
    fig.subplots_adjust(top=1-1.55/size,bottom=.79/size,left=.157,right=.965,wspace=.205)
    count=120 if stage=='P6' else 72
    p.heading(fig,'固定视觉信号与过渡参数，平均收益还有多少？',
              f'E006     /     {stage}     /     VisA     /     {count} 种环境等权平均     /     相对不作预测的全库规则')
    for i,(field,name,scale) in enumerate(METRICS):
        ax=axes[i]
        ax.set_title(('微小检出变化  /  张','误报变化  /  张','宏 AUROC 变化  /  百分点')[i],
                     pad=12,fontsize=11.2)
        ax.axvline(0,color=p.MUTE,ls='--',lw=1)
        ax.grid(axis='x')
        ax.set_yticks(range(n),[labels[a] for a in modes] if not i else [])
        ax.set_ylim(n-.45,-.55)
        for j,a in enumerate(modes):
            v=values[a,field]
            delta,left,right=[float(v[k])*scale for k in ('delta','joint_low','joint_high')]
            sign=(1 if i!=1 else -1)
            c=p.MUTE if left<=0<=right else (p.TEAL if sign*delta>0 else p.ORANGE)
            ax.hlines(j,left,right,lw=1.85,color=c)
            ax.scatter([delta],[j],s=26,color=c,zorder=3)
    fig.text(.033,.29/size,'横线为该指标下所有模式平均差的 95% 同时区间。绿色表示改善，橙色表示恶化，灰色表示区间含零。误报减少为好。',color=p.MUTE,fontsize=10.4)
    return fig


def run(stage,preview,verify):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    p.configure()
    out=DIR/('local_reference' if stage=='P6' else 'response_model')/'results'
    p.FIGS=out/'figures'
    query=keyed([x for x in csv_rows(out/'comparison.csv') if x['dataset']=='VisA'],'arm')
    config=keyed(csv_rows(out/'inventory.csv'),'arm')
    require(len(query)==3*len(config)+64,'inventory')
    for k,title,figure in (('center','风险信号与触发中心',curves(stage,query,config,False)),
                           ('width','风险信号与过渡宽度',curves(stage,query,config,True)),
                           ('mean','平均效应的同时区间',averages(out,stage))):
        print(k,p.display(figure,k,title,verify,R/'tmp'/(stage+'-preview') if preview else None))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=('P6','P7'))
    ap.add_argument('--preview',action='store_true')
    ap.add_argument('--verify',action='store_true')
    a=ap.parse_args()
    run(a.stage,a.preview,a.verify)
