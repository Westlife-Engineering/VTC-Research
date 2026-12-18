"""P39 weighted-tail simplex, calibrated robustness and local edge profiles."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from io import BytesIO, StringIO
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter
import numpy as np

from common6 import R, digest, load, require, sha
import plots6 as style
from plots6 import plt

ROOT = R / 'extension/tail_mixture/summary'
OUT = Path(__file__).resolve().parent / 'results'
PREVIEW = R / 'tmp/p39-charts-preview'
TABLES = ('P37', 'axes', 'cp', 'criteria', 'floors', 'groups', 'gain_runs', 'leaders')
SOURCE_DIGEST='9aab89f309c6f50a0dfc9a2c9a6c01805159eea0a024ac6c2b4ad5720e4a60cd'
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon


def source():
    receipt = load(ROOT / 'accepted.json')
    content = {key: value for key, value in receipt.items() if key not in ('digest', 'sealed')}
    require(receipt['digest'] == digest(content) == SOURCE_DIGEST and receipt['mode'] == 'paired' and
            receipt['phase'] == 'P39' and set(receipt['tables']) == set(TABLES) and
            receipt['settings']['draws'] == 2000, 'P39 sealed complete summary')
    sources = {}
    rows = {}
    for key in TABLES:
        raw = (ROOT / (key + '.csv')).read_bytes()
        parsed = list(csv.DictReader(StringIO(raw.decode('utf-8'))))
        mark = receipt['tables'][key]
        require(sha(raw) == mark['sha256'] and len(raw) == mark['bytes'] and len(parsed) == mark['rows'],
                'P39 CSV evidence ' + key)
        sources[key] = raw
        rows[key] = parsed
    require([row['risk'] for row in rows['axes']] == receipt['settings']['risks'], 'P39 risk order')
    return receipt, sources, rows


def publish(path, raw, verify):
    if verify or path.exists():
        require(path.read_bytes() == raw, 'P39 publication drift ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(raw)
        temporary.flush()
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            require(path.read_bytes() == raw, 'P39 publication race ' + str(path))



def triangle(rows):
    fig,(left,right)=plt.subplots(1,2,figsize=(13.3,6.45))
    fig.subplots_adjust(left=.035,right=.98,bottom=.19,top=.79,wspace=.15)
    style.heading(fig,'前两格与前三格均值混合后，最弱库的保持率提高','E006     /     P39      ·      风险信号的 231 种权重配比')
    selected=[x for x in rows['groups']if x['group']=='weight']
    require(len(selected)==231,'all simplex weights')
    coord=np.array([[int(r[k])/20 for k in ('i','j')]for r in selected])
    height=np.sqrt(.75)
    x=coord[:,1]+.5*coord[:,0]
    y=height*coord[:,0]
    pos=int(np.argmax([int(r['best_min']or 0)for r in selected]))
    for ax,key,title,vmin,vmax in ((left,'best_min','①   各配比的最弱库峰值',40.,57.),
                                   (right,'majority','②   三库过半的参数位置数',0,3000)):
        ax.set_title(title,fontsize=12,loc='left',pad=10,fontweight='bold')
        cmap=LinearSegmentedColormap.from_list('signed',['#d8e5ee','#a5c5d9','#6098b6','#216578','#003e46'])
        cmap.set_under('#edf1f3')
        val=np.array([float(r[key] or 0)/(20 if key=='best_min' else 1)for r in selected])
        layers=ax.scatter(x,y,c=val,s=93,marker='h',lw=0,cmap=cmap,vmin=vmin,vmax=vmax,zorder=2)
        ax.scatter(x[pos],y[pos],s=185,facecolors='none',edgecolors=style.ORANGE,lw=1.6,zorder=3)
        ax.text(.5,height+.04,'仅前 1 格',ha='center',color=style.MUTE,fontsize=9)
        ax.text(0,-.057,'仅前 2 格',ha='left',color=style.MUTE,fontsize=9)
        ax.text(1,-.057,'仅前 3 格',ha='right',color=style.MUTE,fontsize=9)
        ax.text(.55,-.057,'45%  /  55%',fontsize=9.4,weight='bold',color=style.ORANGE,ha='center')
        ax.set(xlim=(-.04,1.04),ylim=(-.095,.98),aspect='equal')
        ax.axis('off')
        bar=fig.colorbar(layers,ax=ax,shrink=.72,pad=.01,aspect=23,extend='min'if key=='best_min'else 'max')
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=8.5)
        if key=='best_min':
            bar.set_ticks([40,45,50,55,57])
            bar.ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    fig.text(.035,.111,'顶点表示取前 k 格的均值，三角形内每格移动 5 个百分点。每种配比扫描 15 个背景系数、15 个集中度阈值、8 个动作组合和全部风险变点。',fontsize=9,color=style.MUTE)
    fig.text(.035,.060,'每库分别重抽 2,000 次，在同一次抽样中同时赢过 24 个压缩对照。峰值按三库中最低比例排序。参数位置可能产生相同分数。',fontsize=9,color=style.MUTE)
    return fig


def edge(rows):
    edge=[r for r in rows['axes']if int(r['i'])==0]
    gs=sorted({float(r['g'])for r in edge})
    m=np.full((len(gs),21),np.nan)
    for r in edge:
        if int(r['spare_iso_omit']):
            m[gs.index(float(r['g'])),int(r['j'])]=int(r['best_min'])/20
    fig=plt.figure(figsize=(13.5,7.6))
    style.heading(fig,'沿前两格与前三格的混合边，进一步改变背景项','E006     /     P39      ·      同一配比下改变 g')
    ax=fig.add_axes([.09,.22,.81,.615])
    cmap=LinearSegmentedColormap.from_list('edge',['#ecf0f3','#b2cad8','#7fabca','#f6e9c7','#e2a66b','#a83d23'])
    cmap.set_bad('#f3f5f8')
    image=ax.imshow(m,cmap=cmap,aspect='auto',vmin=38,vmax=57,origin='lower')
    for i,j in zip(*np.nonzero(np.isfinite(m))):
        if m[i,j]>=50:
            ax.text(j,i,f'{m[i,j]:.1f}',ha='center',va='center',fontsize=7.7,
                    color='white'if m[i,j]>=54 else style.INK,weight='bold' if m[i,j]>55 else 'normal')
    ax.set_xticks(range(21),[str(i*5)for i in range(21)])
    ax.set_yticks(range(len(gs)),[f'{x:g}'for x in gs])
    ax.set_xlabel('前三格均值的权重（%）     ·     剩余权重给前两格均值',labelpad=9)
    ax.set_ylabel('整图均值系数 g',labelpad=9)
    ax.tick_params(labelsize=8.4)
    ax.set_title('最弱库对 24 项的配对保持率峰值（%）',fontsize=11.2,loc='left',pad=10,weight='bold')
    bar=fig.colorbar(image,cax=fig.add_axes([.923,.247,.012,.558]),extend='min')
    bar.outline.set_visible(False)
    bar.ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    fig.text(.035,.092,'风险原统计量为混合均值减 g 倍全图均值。再按产品用正常参考标准化。浅灰表示没有完整通过位置，只有达到一半的格子标数。',fontsize=9,color=style.MUTE)
    fig.text(.035,.053,'每格均允许重新选择集中度阈值、动作与风险阈值。高点用于比较各配比在已扫范围内的表现。',fontsize=9,color=style.MUTE)
    return fig


def local_plot():
    details=list(csv.DictReader((OUT/'domain/local.csv').open()))
    fig,axes=plt.subplots(1,3,figsize=(13.5,5.2))
    fig.subplots_adjust(left=.060,right=.978,top=.711,bottom=.236,wspace=.155)
    style.heading(fig,'固定混合权重与三支，比较三种集中度门限','E006     /     P39      ·      前二 45%    前三 55%    g = 0    RGD341')
    for j,(axis,idx)in enumerate(zip(axes,(6,7,8))):
        sub=[r for r in details if int(r['cp_index'])==idx]
        points=np.array([float(r['t_closed'])for r in sub])
        for ds,col in zip(('VisA','MVTec','KSDD2'),(style.BLUE,style.ORANGE,style.TEAL)):
            values=np.array([int(r[ds+'_best24'])for r in sub])/20
            axis.step(points,values,c=col,where='pre',lw=1.4,label=ds)
        axis.axhline(50,c=style.MUTE,ls=':',lw=1.2)
        axis.axvline(1.3,c=style.INK,ls='--',lw=1.)
        axis.set(xlim=(1.247,1.382),ylim=(40,88),xlabel='风险阈值 t')
        axis.grid(axis='y')
        axis.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        axis.set_title('CP31    '+('≈0.435697'if idx==7 else sub[0]['cp']),fontsize=10.6,weight='bold',loc='left')
        axis.tick_params(labelsize=8.7)
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc='upper right',ncol=3,frameon=False,bbox_to_anchor=(.985,.836),fontsize=9.2)
    fig.text(.035,.057,'每条线表示该库在同次重抽中同时赢过 24 个压缩参考的比例。竖线标出容易复现的 t = 1.30。只绘完整通过位置。',fontsize=9,color=style.MUTE)
    return fig


def render(preview,verify):
    receipt,sources,rows=source()
    style.configure()
    out=PREVIEW if preview else OUT
    for key,raw in sources.items():
        publish(out/'summary'/f'{key}.csv',raw,verify)
    for tag,name,fn in (('triangle','P39 风险权重全景',lambda:triangle(rows)),
                        ('edge','P39 混合与整图均值',lambda:edge(rows)),
                        ('local','P39 局部变化',local_plot)):
        fig=fn()
        stream=BytesIO()
        fig.savefig(stream,format='svg',metadata={'Date':None,'Title':name,'Creator':'VTC Research / E006'})
        raw=stream.getvalue()
        path=out/(tag+'.svg')
        publish(path,raw,verify)
        if preview:
            fig.savefig(path.with_suffix('.png'),dpi=112)
        plt.close(fig)
        print(path,len(raw),sha(raw),flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--preview',action='store_true')
    modes.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    render(args.preview,args.verify)
