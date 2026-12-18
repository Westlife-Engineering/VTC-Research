"""P43. Separate the main comparison from the added static-action requirement."""
from argparse import ArgumentParser
import csv
from io import BytesIO
from pathlib import Path
import numpy as np
from matplotlib.colors import LogNorm
import plots6 as style
from plots6 import plt
from common6 import load, require, R, hashfile, sha

ROOT=R/'extension/mixture_pressure'
OUT=Path(__file__).resolve().parent/'results'


def read():
    extra=load(ROOT/'frontier.json')
    rec=ROOT/'summary/accepted.json'
    require(hashfile(rec)==extra['parent'],'P43 frontier provenance')
    sign={**load(rec)['tables'],**extra['tables']}
    def rows(key):
        p=OUT/(key+'.csv')
        require(hashfile(p)==sign[key]['sha256'],'signed '+key)
        table=list(csv.DictReader(p.open()))
        require(len(table)==sign[key]['rows'],'row count')
        return table
    return rows


def joint(rows):
    table=rows('joint_counts')
    frontier=rows('joint_frontier')
    fig,(a,b)=plt.subplots(1,2,figsize=(12.8,5.65),sharey=True)
    fig.subplots_adjust(left=.09,right=.88,bottom=.235,top=.755,wspace=.10)
    style.heading(fig,'要求同次还胜过三个固定动作后，另一组背景占了多数',
             'E006   /   P43     ·     每条路线各取三库的最低保持率')
    counts=np.zeros((2,140,160),int)
    for row in table:
        if int(row['line'])==7:continue
        i,j=map(lambda k:int(row[k]),('best24','constant'))
        require(1000<i<=1130 and j>600,'plot bounds')
        counts[int(row['line'])==6 and 1 or 0,i-1000,(j-600)//3]+=int(row['count'])
    require(counts.sum()==136137,'frontier source')
    for l,axis in enumerate((a,b)):
        code=(2,6)[l]
        xs=[r for r in table if int(r['line'])==code]
        n=sum(int(r['count'])for r in xs)
        good=sum(int(r['count'])for r in xs if int(r['constant'])>1000)
        axis.set_title(f'{("RGD341","RGD093")[l]}     {good:,} / {n:,} 同时过半',loc='left',fontsize=11.8,pad=14,weight='bold')
        im=axis.imshow(counts[l].T,origin='lower',extent=(49.975,56.975,29.975,53.975),
            cmap='YlGnBu',norm=LogNorm(vmin=1,vmax=counts.max()),interpolation='nearest',aspect='auto')
        axis.set_xlim(50,56.96)
        axis.set_ylim(30,54)
        axis.axhline(50,ls='--',color=style.ORANGE,lw=1.2)
        axis.set_xlabel('胜过 24 项的最低保持率（%）',labelpad=7)
        pts=sorted({(int(r['best24'])/20,int(r['constant'])/20)for r in frontier
            if int(r['line'])==code and int(r['frontier'])})
        axis.scatter(*zip(*pts),facecolor='white',edgecolor=style.ORANGE,s=43,zorder=4)
    a.set_ylabel('同次还胜过三个固定动作（%）',labelpad=7)
    cb=fig.colorbar(im,cax=fig.add_axes([.91,.235,.012,.52]))
    cb.ax.set_title('位置数',fontsize=9,pad=10)
    fig.text(.033,.085,'橙圈标出两个目标上的非支配点。各格横跨 0.05、纵跨 0.15 个百分点，色深按位置数的对数变化。横虚线表示新增条件的 50%。',fontsize=9,color=style.MUTE)
    fig.text(.033,.037,'另有两个 RGD095 位置，均未通过新增条件。所有点按原要求筛入，重用同一批图像和重抽。',fontsize=9,color=style.MUTE)
    return fig


def pressure(rows):
    roles={x['role']:x for x in rows('roles')if x['sample']=='routes'}
    group={x['rule']:x for x in rows('joint')if x['sample']=='routes'}
    fig,(a,b)=plt.subplots(1,2,figsize=(13,6.25))
    fig.subplots_adjust(left=.125,right=.945,bottom=.213,top=.775,wspace=.5)
    style.heading(fig,'替代方案能否过半，和原方案能否同次击败它们，是两种检验',
                  'E006   /   P43     ·     136,139 个已过半位置，2,000 次配对重抽')
    for ax,table,names,labels,head in (
        (a,roles,('W','A5','W2','A1','GU','ST','GB','Rev','W2B'),
        ('原方案 W','换邻域窗','分散回退','改用 1×1','全部集中','原异常分','全部分散','交换两支','集中回退'),
        '各自胜过 24 项'),
        (b,group,('controls','constant','revert','merge','all_four','all_four_rev','center','windows','gates_windows_center'),
        ('原方案 W','加三个静态','加两个回退','加两个合并','加四个简化','四简化和交换','加均值平移','加三个替代窗','全部一起检验¹'),
        '原方案同次胜过 24 项和额外比较项')):
        ax.set_title(head,loc='left',pad=15,fontsize=11.4,weight='bold')
        for i,k in enumerate(names):
            x=table[k]
            c=style.TEAL if int(x['strict'])else style.BLUE
            high,mid=[float(x[p])/20 for p in ('peak','median')]
            ax.hlines(i,mid,high,color=c,alpha=.65,lw=2)
            ax.scatter(mid,i,color=c,s=21)
            ax.scatter(high,i,color='white',edgecolor=c,s=26)
            ax.text(high+1.2,i,f'{high:.2f}%',va='center',fontsize=8.5,color=c)
        ax.set_yticks(np.arange(len(labels)),labels)
        ax.set_xlim(-.5,67)
        ax.set_ylim(len(labels)-.4,-.65)
        ax.grid(axis='x')
        ax.axvline(50,color=style.ORANGE,ls='--',lw=1)
        ax.set_xlabel('三库最低保持率（%）',labelpad=7)
    fig.text(.035,.089,'实心点为位置中位数，空心点为各行最高值。换邻域窗将 3×3 与 5×5 对换。只改校准侧或测试侧的反事实另列于表格。',fontsize=9,color=style.MUTE)
    fig.text(.035,.04,'¹ 含两种回退、两种合并、交换、三个替代窗、均值平移及两项窗口平移，不含三个静态动作。',fontsize=9,color=style.MUTE)
    return fig


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--preview',action='store_true')
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    rows=read()
    style.configure()
    out=(R/'tmp/p43-preview' if args.preview else OUT)
    out.mkdir(exist_ok=True,parents=True)
    for name,fn in (('joint',joint),('pressure',pressure)):
        fig=fn(rows)
        buf=BytesIO()
        fig.savefig(buf,format='svg',metadata={'Date':None,'Creator':'VTC Research / E006'})
        raw=buf.getvalue()
        path=out/(name+'.svg')
        if args.verify or path.exists()and not args.preview:
            require(path.read_bytes()==raw,'P43 chart changed')
        else:
            path.write_bytes(raw)
        if args.preview:fig.savefig(path.with_suffix('.png'),dpi=110)
        print(name,sha(raw))
        plt.close(fig)
