"""Render the nested-pool and same-gate comparison for either action cube."""
from argparse import ArgumentParser
import csv
from io import BytesIO
from pathlib import Path
import os
import tempfile

from matplotlib.ticker import PercentFormatter
import numpy as np
import plots6 as style
from plots6 import plt
from common6 import load, require, R, digest, hashfile, sha

STUDIES={'P40':'full_cube','P42':'mixture_cube'}
SCOPE=('two','P34_8','P31_540','all','all_except_540','one_action','two_actions','three_actions')
LABELS=('两条原优选','原 8 条','原 540 条','全部组合','原 540 条外','固定单动作','两种动作','三种动作')


def read(folder):
    mark=load(R/'extension'/folder/'tree_summary.json')
    require(mark['stamp']==digest(mark['report']),'tree receipt')
    path=Path(__file__).resolve().parents[1]/folder/'results'/'tree'
    def table(k):
        f=path/(k+'.csv')
        require(hashfile(f)==mark['report']['tables'][k]['sha256'],'signed tree table')
        return list(csv.DictReader(f.open()))
    return {r['pool']:r for r in table('pools')},table('decisions')


def branches(stage,pools,decisions):
    fig,(left,right)=plt.subplots(1,2,figsize=(13.6,6.3),sharey=True)
    fig.subplots_adjust(left=.14,right=.93,top=.77,bottom=.20,wspace=.16)
    style.heading(fig,'逐层放开候选，检查同一组门限下原筛选漏掉的分支',
                f'E006     /     {stage}      ·      每道门 341 × 341 × 341 个三支组合')
    rows=[pools[k]for k in SCOPE]
    for ax in (left,right):
        ax.set_yticks(range(len(rows)),LABELS)
        ax.grid(axis='x')
        ax.axhline(4.5,c=style.GRIDLINE,lw=1.1)
    left.set_ylim(len(rows)-.45,-.6)
    left.set_title('完整通过的不同分数组与过半数',loc='left',fontsize=11.5,pad=14,weight='bold')
    right.set_title('各组中最弱库保持率的峰值',loc='left',fontsize=11.5,pad=14,weight='bold')
    colors=[style.TEAL]*3+[style.BLUE,style.ORANGE]+[style.INDIGO]*3
    for i,(row,c)in enumerate(zip(rows,colors)):
        n=int(row['different_scores'])
        positive=int(row['different_over_half'])
        left.barh(i,np.log10(n+1),height=.48,color=c,alpha=.90)
        left.text(np.log10(n+1)+.06,i,f'{n:,}    /    {positive:,}',ha='left',va='center',fontsize=9.2)
        if row['best24']:
            p=float(row['best24'])/20
            right.hlines(i,0,p,color=c,alpha=.27,linewidth=4)
            right.plot([p],[i],'o',color=c,ms=7)
            right.text(p+1.35,i,f'{p:.2f}%',va='center',fontsize=9.2)
        else:
            right.text(1,i,'没有完整通过位置',color=style.MUTE,fontsize=8.7,va='center')
    top=int(np.ceil(np.log10(float(rows[3]['different_scores'])+1)))
    left.set_xlim(0,top+1.6)
    left.set_xticks(range(top+1),['0']+[f'{10**i:,}'for i in range(1,top+1)])
    left.set_xlabel('不同分数组数，按 log₁₀(n+1) 缩放',labelpad=8,fontsize=9)
    right.set_xlim(0,max(65,5+max(float(r['best24']or 0)/20 for r in rows)+8))
    right.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    right.axvline(50,color=style.ORANGE,lw=1.2,ls=':')
    right.set_xlabel('每库 2,000 次配对重抽中同时胜过 24 项的比例',labelpad=8,fontsize=9)
    fig.text(.035,.092,'过半要求三库各自严格超过 50%。上四行是逐级扩展的候选集合。最后三行按每一条规则使用的不同动作数分组。',fontsize=9,color=style.MUTE)
    fig.text(.035,.046,'同一分数组可由多个参数组合实现，各组分别去重。每个组合重新计算正常校准阈值。',fontsize=9,color=style.MUTE)
    return fig


def matched(stage,pools,decisions):
    fig,(a,b)=plt.subplots(1,2,figsize=(13.6,6.3),sharey=True)
    fig.subplots_adjust(left=.087,right=.97,top=.78,bottom=.214,wspace=.14)
    style.heading(fig,'分支扩展能否提高每一道门的最好表现',f'E006     /     {stage}      ·      同门限配对')
    for ax,k,title in ((a,'P34_8','相对原 8 条'),(b,'P31_540','相对原 540 条')):
        available=[r for r in decisions if r['all']]
        inherited=sorted((r for r in available if r[k]),key=lambda v:(int(v[k]),int(v['all'])))
        new=sorted((r for r in available if not r[k]),key=lambda v:int(v['all']))
        base=np.array([int(r[k])/20 for r in inherited])
        peak=np.array([int(r['all'])/20 for r in inherited+new])
        m=len(inherited)
        x=np.arange(m)
        ax.plot(x,base,lw=1.6,color=style.TEAL)
        ax.vlines(x,base,peak[:m],color=style.ORANGE,alpha=.58,lw=1.15)
        ax.scatter(x,peak[:m],color=np.where(peak[:m]>base,style.ORANGE,style.TEAL),s=13,zorder=2)
        ax.scatter(np.arange(m,len(peak)),peak[m:],color=style.INDIGO,s=13)
        ax.axhline(50,c=style.MUTE,ls=':',lw=1.)
        ax.axvline(m-.5,c=style.GRIDLINE,lw=1.1)
        ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.set_xticks([])
        ax.set_title(title,loc='left',weight='bold',fontsize=11.5,pad=12)
        ax.set_ylim(0,max(62,10+float(pools['all']['best24'])/20))
        ax.set_xlabel(f'{m} 组可比，其中 {int(sum(peak[:m]>base))} 组提高，另有 {len(new)} 组新增通过',labelpad=10)
        ax.grid(axis='y')
    a.set_ylabel('最低保持率峰值')
    fig.text(.035,.085,'绿线按原候选峰值排序。橙线示同一门限全量搜索后的新增保持率。紫点表示该门限原候选无完整通过位置，放开后出现完整通过位置。',fontsize=9,color=style.MUTE)
    fig.text(.035,.041,f'只绘至少一个组合完整通过的 {len(peak)} 组门限，其余 {len(decisions)-len(peak)} 组见 decisions.csv。',fontsize=9,color=style.MUTE)
    return fig


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=tuple(STUDIES))
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    folder=STUDIES[args.stage]
    out=(R/'tmp'/(args.stage.lower()+'-tree-charts') if args.preview else
         Path(__file__).resolve().parents[1]/folder/'results')
    out.mkdir(exist_ok=True,parents=True)
    style.configure()
    table,rows=read(folder)
    for name,fn in (('pools',branches),('gates',matched)):
        fig=fn(args.stage,table,rows)
        fp=out/(name+'.svg')
        buf=BytesIO()
        fig.savefig(buf,format='svg',metadata={'Date':None,'Creator':'VTC Research / E006'})
        raw=buf.getvalue()
        if args.verify or fp.exists():
            require(fp.read_bytes()==raw,'chart changed')
        else:
            with tempfile.NamedTemporaryFile(dir=out) as temp:
                temp.write(raw)
                temp.flush()
                os.link(temp.name,fp)
        if args.preview:
            fig.savefig(fp.with_suffix('.png'),dpi=110)
        print(name,sha(raw),flush=True)
        plt.close(fig)
