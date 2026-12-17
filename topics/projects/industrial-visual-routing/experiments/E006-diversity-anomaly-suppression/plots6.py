"""Deterministic Markdown-native E006 SVGs. Generate with the isolated plotting libraries."""
from __future__ import annotations

import argparse
from collections import defaultdict
import io
import os
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

from analysis6 import GRID, keyed, results_path
from common6 import ALL, ANCHORS, HERE, R, csv_rows, hashfile, require, sha
from summaries6 import AXES

INK='#152c40'
MUTE='#466177'
GRIDLINE='#dce5ea'
INDIGO='#4054a2'
ORANGE='#ca5929'
TEAL='#007c78'
SEA='#e7f4ef'
BLUE='#23769a'
PURPLE='#825b98'
LIGHT='#f0f4f8'
GOLD='#ba741a'
AXIS_TEXT={
 'D1':('D1  残差方向','正常近邻数'),
 'D2':('D2  异常加权','秩权重斜率'),
 'D3':('D3  分区配额','高分池名额'),
 'A1':('A1  距离平均','正常近邻数'),
 'A2':('A2  合并前表征','视觉块编号'),
 'A3':('A3  两层互补','第 16 块权重'),
 'A4':('A4  正常子空间','保留主成分数'),
 'A5':('A5  局部标准化','窗口边长'),
 'B_fixed':('固定抑制','系数 β'),
 'B_progress_linear_max':('线性进度','终值'),
 'B_progress_power_mean025':('等均值进度','指数 γ'),
 'B_local':('局部抑制','触顶邻居数'),
}
SHORT=dict(zip(ANCHORS,('D1  近邻 1','D2  斜率 1','D3  高池 144','A1  近邻 5','A2  第 16 块',
                         'A3  权重 0.5','A4  秩 64','A5  窗口 3','固定  0.25','线性  0.5','局部  4')))
GROUPS={'diversity':('改变多样性与名额分配',list(AXES)[:3]),
        'anomaly':('改变异常分数的排序',list(AXES)[3:8]),
        'suppression':('改变扣分强度与时机',list(AXES)[8:])}
FIGS=HERE/'results/figures'
FONT=Path(os.environ['E005_HISTORY'])/'zenhei/extracted/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'


def configure():
    require(hashfile(FONT)=='79c18ebe7b811951e8311bad7103ebeae8c337ed9988ea69e8a78a66cfe029b9',
            'WenQuanYi Zen Hei hash')
    font_manager.fontManager.addfont(FONT)
    family=font_manager.FontProperties(fname=FONT).get_name()
    mpl.rcParams.update({'font.family':['DejaVu Sans',family],'font.size':10,'text.color':INK,
         'xtick.color':MUTE,'ytick.color':MUTE,'axes.labelcolor':MUTE,'axes.titlecolor':INK,
         'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
         'axes.spines.bottom':False,'axes.unicode_minus':False,'xtick.major.size':0,
         'ytick.major.size':0,'axes.linewidth':0.5,'axes.axisbelow':True,
         'grid.color':GRIDLINE,'grid.linewidth':.65,'figure.facecolor':'white',
         'axes.facecolor':'white','svg.fonttype':'path','svg.hashsalt':'ivr-e006'})


def display(fig,tag,title,verify=False,preview=None):
    stream=io.BytesIO()
    fig.savefig(stream,format='svg',metadata={'Date':None,'Title':title,'Creator':'VTC Research / E006'})
    raw=stream.getvalue()
    out=FIGS if preview is None else Path(preview)
    out.mkdir(parents=True,exist_ok=True)
    path=out/(tag+'.svg')
    if verify:
        require(hashfile(path)==sha(raw),f'figure drift {tag}')
    else:
        if path.exists() and preview is None:
            require(hashfile(path)==sha(raw),'changed plot requires explicit review')
        else:
            path.write_bytes(raw)
    if preview:
        fig.savefig(out/(tag+'.png'),dpi=104)
    plt.close(fig)
    return dict(sha256=sha(raw),bytes=len(raw))


def heading(fig,title,sup,width=0.032):
    h=fig.get_figheight()
    fig.text(width,1-.25/h,sup,color=TEAL,fontsize=10.5,ha='left',va='center',weight='bold')
    fig.text(width,1-.63/h,title,fontsize=18,ha='left',va='center',weight='bold')


def curve_fig(title,axes,records,q):
    count=len(axes)
    h=2.05+1.66*count
    fig,panels=plt.subplots(count,3,figsize=(13.5,h),squeeze=False)
    fig.subplots_adjust(left=.197,right=.98,bottom=.65/h,top=1-1.52/h,wspace=.24,hspace=.5)
    heading(fig,title,'E006     /     VisA     /     192 个视觉 token')
    handles=[Line2D([],[],ls='--',color=INDIGO,lw=1.6,label='ST'),
             Line2D([],[],ls=':',color=ORANGE,lw=2,label='AN'),
             Patch(color=SEA,label='单项过线区'),
             Line2D([],[],marker='D',color=TEAL,ls='',label='代表值'),
             Line2D([],[],marker='s',markerfacecolor='white',color=MUTE,ls='',label='复用端点'),
             Line2D([],[],marker='o',markerfacecolor='none',markeredgewidth=1.5,markersize=10,
                    color=INK,ls='',label='通过全部门槛')]
    fig.legend(handles=handles,loc='center right',bbox_to_anchor=(.988,1-.64/h),frameon=False,
               ncol=3,columnspacing=1.3,handletextpad=.55,fontsize=10.)
    columns=[('micro_tp','微小检出  /  '+q['ST']['micro']+'   ↑',1),
             ('fp','正常误报  /  '+q['ST']['normal']+'   ↓',1),
             ('auroc','宏 AUROC  (%)   ↑',100.)]
    rows={axis:[r for r in records if r['axis']==axis] for axis in axes}
    for j,(k,label,scale) in enumerate(columns):
        st,an=[float(q[a][k])*scale for a in ('ST','AN')]
        goal={'micro_tp':max(st,an)+1,'fp':min(st,an)+9,'auroc':max(st,an)-.5}[k]
        nums=[scale*float(r[k]) for axis in axes for r in rows[axis]]+[st,an,goal]
        span=max(max(nums)-min(nums),.65 if j==2 else 7)
        lo=min(nums)-span*.22
        hi=max(nums)+span*.32
        for i,axis in enumerate(axes):
            ax=panels[i,j]
            ax.set_ylim(lo,hi)
            if not i:
                ax.set_title(label,fontsize=12,pad=12)
            if j==0:
                a,b=AXIS_TEXT[axis]
                pos=ax.get_position()
                mid=(pos.y0+pos.y1)/2
                fig.text(.032,mid+.114/h,a,fontsize=11.2,weight='bold',va='center')
                fig.text(.032,mid-.132/h,b,fontsize=10.,color=MUTE,va='center')
            low,high=(lo,goal) if k=='fp' else (goal,hi)
            ax.axhspan(low,high,color=SEA,zorder=0,lw=0)
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3,integer=j!=2,prune='both'))
            ax.tick_params(axis='both',labelsize=9.4,pad=4)
            ax.grid(axis='y')
            ax.axhline(st,color=INDIGO,ls=(0,(4,3)),lw=1.2)
            ax.axhline(an,color=ORANGE,ls=(0,(1.1,2)),lw=1.5)
            group=rows[axis]
            x=np.arange(len(group))
            y=np.array([scale*float(r[k]) for r in group])
            ax.plot(x,y,color=TEAL,lw=1.8,zorder=3)
            for xpos,ypos,r in zip(x,y,group):
                role=r['curve_role']
                marker={'endpoint':'s','anchor':'D','sensitivity':'o'}[role]
                point=role!='endpoint'
                ax.scatter([xpos],[ypos],s=48 if role=='anchor' else 34,marker=marker,
                           facecolor=TEAL if point else 'white',edgecolor='white' if point else MUTE,
                           linewidth=1.1,zorder=4)
                if r['screened']=='pass':
                    ax.scatter([xpos],[ypos],s=135,facecolor='none',edgecolor=INK,zorder=5,lw=1.35)
                ax.annotate(f'{ypos:.2f}' if j==2 else f'{ypos:.0f}',(xpos,ypos),xytext=(0,7.5),
                            textcoords='offset points',ha='center',va='bottom',fontsize=9.2,
                            color=INK,bbox=dict(fc='white',alpha=.86,ec='none',pad=.45))
            ax.set_xticks(x,[r['parameter_value'] for r in group])
            ax.set_xlim(-.45,len(group)-.55)
    fig.text(.032,.016,'横轴按预设档位等距排列。浅色区同时满足该列相对 ST 和 AN 的门槛。每个图点均用本臂的产品校准阈值。',color=MUTE,fontsize=10.)
    return fig


def forest(pairs):
    fig,axes=plt.subplots(1,3,figsize=(13.6,7.15))
    fig.subplots_adjust(left=.18,right=.98,bottom=.127,top=.776,wspace=.18)
    heading(fig,'11 个预设代表值的同图差异','E006     /     VisA     /     配对重抽 2,000 次')
    fig.legend(handles=[Line2D([],[],ls='-',marker=m,color=c,label=desc,markersize=6,lw=1.45)
                        for c,m,desc in [(INDIGO,'o','相对 ST'),(ORANGE,'^','相对 AN')]],
               ncol=2,loc='center right',bbox_to_anchor=(.978,.916),frameon=False)
    ref=keyed(pairs,'left','right')
    y=np.arange(len(ANCHORS))
    for k,(metric,label) in enumerate([('micro_tp','微小检出数差   ↑'),('fp','误报数差   ↓'),
                                        ('auroc','宏 AUROC 差  (百分点)   ↑')]):
        ax=axes[k]
        ax.set_title(label,pad=13)
        ax.grid(axis='x')
        ax.axvline(0,color=INK,alpha=.65,lw=1.0)
        for i in range(0,len(ANCHORS),2):
            ax.axhspan(i-.48,i+.48,color=LIGHT,zorder=0,lw=0)
        for other,color,marker,dy in (('ST',INDIGO,'o',-.135),('AN',ORANGE,'^',.135)):
            v=np.array([[float(ref[a,other][metric+'_'+s]) for s in ('low','delta','high')] for a in ANCHORS])
            v*=100. if k==2 else 1.
            ax.hlines(y+dy,v[:,0],v[:,2],lw=1.5,color=color,alpha=.83)
            ax.scatter(v[:,1],y+dy,s=33,marker=marker,facecolor=color,edgecolor='white',lw=.7,zorder=4)
        ax.set_yticks(y,[SHORT[a] for a in ANCHORS] if k==0 else [])
        ax.tick_params(axis='y',labelsize=10.2,pad=9)
        ax.tick_params(axis='x',labelsize=9.8,pad=6)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5,integer=k!=2))
        ax.set_ylim(len(ANCHORS)-.4,-.6)
    fig.text(.032,.035,'点表示代表值减对照，线段为配对 95% 百分位区间。校准组单独重抽，每次重定阈值。同轮多项探索，区间未经多重校正。',fontsize=10,color=MUTE)
    return fig


def pathway(cov,q,screening):
    passed=[r['arm'] for r in screening if r['omitted']=='ALL' and r['status']=='pass']
    add=[a for a in passed if a not in ANCHORS]
    names=SHORT.copy()
    for a in add:
        family=GRID[a]['family']
        title={'D1':'D1  近邻','D2':'D2  斜率','A3':'A3  权重','B_progress':'线性'}.get(family,family)
        names[a]=title+' '+GRID[a]['value']
    arms=['V','ST','AN','DY','AN16','AP192','MMR_A_FIRST','MMR_A_NORM','SETS_VLM',
          'ADORE_SINGLE','ADORE_RANK','KEEP_GRID',*ANCHORS,*add,'DINO192','PC_MAP_1','PC_MAP_5']
    index=keyed((r for r in cov if r['subset']=='micro'),'arm','prefix')
    fig,axes=plt.subplots(1,4,figsize=(13.6,10.1+.29*len(add)),gridspec_kw={'width_ratios':[1.35,1,1,1]})
    fig.subplots_adjust(left=.185,right=.97,bottom=.081,top=.86,wspace=.19)
    heading(fig,'从选中目标格到实际报警','E006     /     VisA     /     '+q['ST']['micro']+' 张微小缺陷图')
    fig.legend(handles=[Line2D([],[],ls='',marker='o',color=c,label=f'前 {k} 格',markersize=7)
                        for k,c in zip((32,64,192),(GOLD,BLUE,TEAL))]+[Patch(color=SEA,label='双过项')],
               loc='center right',bbox_to_anchor=(.985,.94),ncol=4,frameon=False)
    titles=['至少一格命中','选全目标格','选全仍漏报','模型报警']
    y=np.arange(len(arms))
    for j,ax in enumerate(axes):
        ax.set_ylim(len(arms)-.48,-.52)
        ax.set_yticks(y,[names.get(a,a) for a in arms] if not j else [])
        ax.tick_params(axis='y',labelsize=9.7,pad=8)
        ax.set_title(titles[j],pad=10,fontsize=11.7)
        ax.tick_params(axis='x',labelsize=9)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=3,integer=True))
        ax.grid(axis='x')
        for i,a in enumerate(arms):
            if a in passed or i%2==0:
                ax.axhspan(i-.47,i+.47,color=SEA if a in passed else LIGHT,lw=0,zorder=0)
        for r in sorted({3.5,11.5,22.5,22.5+len(add)}):
            ax.axhline(r,color='#b8c6cf',lw=.9,zorder=1)
        if not j:
            end=None
            for k,c in zip(('32','64','192'),(GOLD,BLUE,TEAL)):
                v=[int(index[a,k]['any_hit']) for a in arms]
                if end is not None:
                    ax.hlines(y,end,v,color='#bbc6cd',lw=1.7)
                end=v
                ax.scatter(v,y,color=c,s=26,lw=.5,edgecolor='white',zorder=3)
            ax.set_xlim(0,int(q['ST']['micro'])*1.07)
        else:
            v=[int(q[a]['micro_tp']) if j==3 else
               int(index[a,'192']['all_cells' if j==1 else 'full_but_missed']) for a in arms]
            ax.barh(y,v,height=.46,color=(TEAL if j==1 else ORANGE if j==2 else INDIGO),alpha=.89)
            ax.set_xlim(0,max(v)*1.29)
            for k,x in enumerate(v):
                ax.annotate(str(x),(x,k),xytext=(4,0),textcoords='offset points',va='center',fontsize=9.3)
    fig.text(.032,.033,'单位为图数。后三列均用最终 192 格，报警统计覆盖全部微小缺陷图。D3 前缀按配额交织，KEEP_GRID 前 144 步先选局部代表。',fontsize=10,color=MUTE)
    return fig


def timing(rows):
    rows=[x for x in rows if x['subset']=='micro']
    fig,axes=plt.subplots(1,2,figsize=(13.5,5.5))
    fig.subplots_adjust(left=.082,right=.976,bottom=.22,top=.685,wspace=.2)
    heading(fig,'平均抑制系数相同，逐步核算实际扣分','E006     /     VisA     /     微小缺陷组')
    items=[('B2',INDIGO,'固定 0.25'),('B4',TEAL,'线性 0.5'),
           ('B_progress_power_mean025_0p5',GOLD,'早升 γ=0.5'),
           ('B_progress_power_mean025_2',PURPLE,'晚升 γ=2')]
    for j,col in enumerate(('mean_beta','mean_cumulative_deduction')):
        ax=axes[j]
        ax.set_title(('每步入选格的抑制系数 β','入选格累计扣分的逐图均值')[j],pad=13,fontsize=12)
        for a,c,label in items:
            data=[r for r in rows if r['arm']==a]
            require([int(r['pick']) for r in data]==list(range(1,193)),'time series')
            ax.plot(range(1,193),[float(r[col]) for r in data],label=label,color=c,lw=2.25)
        ax.set_ylabel('')
        ax.set_xlim(.1,193)
        ax.set_ylim(bottom=0)
        ax.set_xticks([1,32,64,96,128,160,192])
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
        ax.grid(axis='both')
        ax.tick_params(pad=5)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='center right',bbox_to_anchor=(.986,.894),
               frameon=False,ncol=2)
    fig.text(.032,.066,'横轴为选点步数。四条曲线的 192 步平均 β 都是 0.25。每步扣分按各自轨迹上实际入选格的 4 × min(A, βC) 累积。',color=MUTE)
    return fig


def transfer(curves,quality):
    """The same parameter values in both transfer datasets. Reference each panel to its own ST."""
    q=keyed(quality,'dataset','arm')
    passed={r['arm'] for r in curves if r['dataset']=='VisA' and r['screened']=='pass'}
    rows=defaultdict(list)
    for r in curves:
        rows[r['dataset'],r['axis']].append(r)
    axes=list(AXIS_TEXT)
    series=(('MVTec','micro_tp',1,TEAL,'MVTec AD   微小检出差（张）'),
            ('KSDD2','ap',100,PURPLE,'KSDD2   AP 差（百分点）'))
    fig=plt.figure(figsize=(13.5,13.8))
    heading(fig,'用同一组参数检查迁移','E006     /     每项相对本库 ST 的差值')
    legend=[Line2D([],[],color=color,lw=2.2,label=label) for _,_,_,color,label in series]
    legend+=[Line2D([],[],color=INK,marker='D',ls='',label='预设代表值'),
             Line2D([],[],color=INK,marker='o',markerfacecolor='none',ms=10,ls='',label='VisA 双过项')]
    fig.legend(handles=legend,ncol=2,frameon=False,loc='center right',bbox_to_anchor=(.98,.955))
    panels=fig.add_gridspec(4,3,left=.076,right=.976,top=.89,bottom=.069,hspace=.57,wspace=.25)
    for i,name in enumerate(axes):
        spec=panels[i//3,i%3].subgridspec(2,1,hspace=.16)
        source=rows['VisA',name]
        labels=[r['parameter_value'] for r in source]
        pos=list(range(len(labels)))
        for j,(ds,k,scale,color,label) in enumerate(series):
            ax=fig.add_subplot(spec[j])
            group=rows[ds,name]
            require(group and [(r['arm'],r['parameter_value']) for r in group]==
                    [(r['arm'],r['parameter_value']) for r in source],'nonmatching transfer grid')
            delta=lambda r:scale*(float(r[k])-float(q[ds,'ST'][k]))
            extent=max(abs(delta(r)) for r in curves if r['dataset']==ds)
            step=next(a*10**b for b in range(-4,4) for a in (1,1.5,2,2.5,3,4,5,6,8)
                      if a*10**b>=extent)
            y=[delta(r) for r in group]
            ax.set_xlim(-.37,len(labels)-.63)
            ax.set_ylim(-1.23*step,1.23*step)
            ax.set_yticks([-step,0.,step],labels=[f'-{step:g}','0',f'+{step:g}'])
            ax.set_xticks(pos,labels=labels if j else ['']*len(labels))
            ax.tick_params(axis='y',colors=color,labelsize=9.1,pad=4)
            ax.tick_params(axis='x',labelsize=9.8,pad=5)
            ax.grid(axis='x',lw=.6)
            ax.axhline(0,color=MUTE,ls='--',lw=.8)
            ax.plot(pos,y,lw=1.8,color=color)
            for m,v,r in zip(pos,y,group):
                form={'endpoint':'s','anchor':'D','sensitivity':'o'}[r['curve_role']]
                ax.plot(m,v,marker=form,ms=5,mfc='white' if form=='s' else color,
                        mec=color if form=='s' else 'white',mew=.9)
                if r['arm'] in passed:
                    ax.plot(m,v,marker='o',mfc='none',ms=10,mec=INK,mew=1.3)
            if j==0:
                ax.set_title('   ·   '.join(AXIS_TEXT[name]),fontsize=11.8,pad=9.5)
    fig.text(.032,.016,'横轴按登记档位排列，方块为共享端点。上、下两行分别使用各自统一的纵轴。只在 VisA 筛查，迁移库不重选配置。',color=MUTE)
    return fig


def plots(verify=False,preview=None):
    configure()
    query=lambda name:[r for r in csv_rows(results_path(name)) if r['dataset']=='VisA']
    q=keyed(query('quality'),'arm')
    records=query('curves')
    outputs={}
    for key,(title,axes) in GROUPS.items():
        outputs[key]=display(curve_fig(title,axes,records,q),key,title,verify,preview)
    for name,title,fig in [
        ('paired','代表值与 ST、AN 的配对差异',forest(query('paired_intervals'))),
        ('coverage','从选中目标格到实际报警',pathway(query('coverage'),q,query('screening'))),
        ('transfer','参数迁移与 ST 的差值',transfer(csv_rows(results_path('curves')),csv_rows(results_path('quality')))),
        ('timing','四种等均值抑制曲线',timing(query('beta_timing_micro')))]:
        outputs[name]=display(fig,name,title,verify,preview)
    return outputs


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--preview',action='store_true')
    args=ap.parse_args()
    print(plots(args.verify,R/'tmp/previews' if args.preview else None))

