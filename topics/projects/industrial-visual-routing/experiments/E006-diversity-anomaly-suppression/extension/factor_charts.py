"""Plot signed static results, preserving all factorial cells and every sampled level."""
import argparse
from itertools import product
from pathlib import Path

import plots6 as st
from plots6 import csv_rows, require, plt, np, R, Line2D
from matplotlib.colors import LinearSegmentedColormap
from design import STATES, CELLS
from scales.axes import PRIMARY, AXES, KINDS

OUT=Path(__file__).resolve().parent/'results'/'factor'
DS=('VisA','MVTec','KSDD2')
GROUPS=tuple(product(('base','res'),('base','mid','ap')))
L=(2,4,8)
SLABEL=('关闭抑制', '固定 / 原 C', '线性 / 原 C', '固定 / 秩 C', '线性 / 秩 C')
LABEL={'base':'原始','res':'残差','ap':'AP','mid':'16 层'}
TITLES=('D1   正常近邻数','D1   不同来源数','D1   残差倍率','D2   异常加权斜率','D3   高分配额',
        'A1   正常近邻数','A2   视觉层','A3   16 层权重','A4   子空间秩','A5   窗口边长',
        'A   AP 模板权重','λ   异常项倍率','β   固定抑制','β   线性终值','β   进度指数',
        'β   邻居触顶数','C   固定抑制','C   线性抑制')
assert len(PRIMARY)==len(TITLES)==18
COLORS=LinearSegmentedColormap.from_list('difference',('#ae4120','#f9e4d9','#f9fafb','#c9e9e1','#00615d'))


def value(row,metric):
    return float(row[metric]) * (100 if metric in ('ap','auroc') else -1 if metric=='fp' else 1)


def mat(q,metric):
    ref=value(q['ST'],metric)
    return np.asarray([[value(q[CELLS[d,a,l,b,c]],metric)-ref
                        for d,a in GROUPS for l in L] for b,c in STATES])


def panel(fig,ax,rows,metric,title):
    z=mat(rows,metric)
    require(z.shape==(5,18) and z[0,1]==0. and np.isfinite(z).all(),'90 cell matrix')
    span=max(np.max(abs(z)),1.e-6)
    ax.imshow(z,aspect='auto',cmap=COLORS,interpolation='nearest',vmin=-span,vmax=span)
    for j,(d,a) in enumerate(GROUPS):
        ax.text(j*3+1,-.84,f'{LABEL[d]} D  /  {LABEL[a]} A',ha='center',va='center',
                fontsize=9,color=st.MUTE)
        if j:
            ax.axvline(j*3-.5,color='white',lw=3)
    ax.set_yticks(range(5),SLABEL)
    ax.set_xticks(range(18),[str(i) for i in L]*6)
    ax.tick_params(labelsize=9)
    for i,j in np.ndindex(z.shape):
        v=z[i,j]
        txt='0' if v==0 else format(v,'+.1f' if metric in ('auroc','ap') else '+.0f')
        if v!=0 and abs(v)<.05 and metric in ('auroc','ap'):
            txt='+' if v>0 else '−'
        ax.text(j,i,txt,ha='center',va='center',fontsize=9,
                color='white' if abs(v)/span>.77 else st.INK)
    ax.set_title(title,loc='left',pad=25,fontsize=12,weight='bold')


def matrix(data,kind):
    fig,axes=plt.subplots(3,1,figsize=(13.8,10.2))
    fig.subplots_adjust(left=.105,right=.975,top=.833,bottom=.100,hspace=.635)
    titles={'task':'微小检出与排序', 'cost':'正常图误报', 'rank':'全量异常排序'}
    st.heading(fig,'固定一种组合，查看另一项改变的方向和大小',
               'E006     /     90 个组合     /     '+titles[kind]+'     /     相对 ST 的差')
    for ax,ds in zip(axes,DS):
        if kind=='cost':
            m,unit='fp','减少的误报数'
        elif kind=='rank':
            m,unit='auroc','宏 AUROC 变化，百分点'
        elif ds=='KSDD2':
            m,unit='ap','AP 变化，百分点'
        else:
            m,unit='micro_tp','新增微小检出数'
        panel(fig,ax,data[ds],m,ds+'    '+unit)
    fig.text(.033,.045,'每列下方标注 λ。固定 β = 0.1，线性 β 从 0 增至 0.2。各面板独立定色，绿表示改善，橙表示退步。',color=st.MUTE)
    fig.text(.033,.018,'残差 D 使用 10 个近邻，AP 型 A 采用原尺度重排。仅显示正负号时，差的绝对值不足 0.05 个百分点。',color=st.MUTE)
    return fig


def tick(x):
    if isinstance(x,str):
        return dict(base='原始',rank='秩',raw='乘积')[x]
    a=f'{x:g}'
    return a[1:] if 0<x<1 else a


def lines(data,page):
    fig,axes=plt.subplots(6,3,figsize=(14.6,13.9))
    fig.subplots_adjust(left=.061,right=.98,bottom=.084,top=.861,wspace=.20,hspace=.697)
    st.heading(fig,'逐项改变参数，比较不同数据集的响应',
               f'E006     /     {page+1} / 3     /     18 条参数轴     /     相对 ST 的变化')
    metrics=[('micro_tp','微小检出增量，张',st.TEAL,'o'),('fp','减少的误报，张',st.ORANGE,'s'),
             ('ap','AP，百分点',st.INDIGO,'D'),('auroc','AUROC，百分点',st.BLUE,'o')]
    fig.legend(handles=[Line2D([],[],lw=1.4,c=c,label=t,marker=m,ms=5) for _,t,c,m in metrics],
               loc='center',bbox_to_anchor=(.5,.919),frameon=False,ncol=4)
    for j,ds in enumerate(DS):
        ax=axes[0,j]
        fig.text((ax.get_position().x0+ax.get_position().x1)/2,.889,ds,ha='center',fontsize=13,weight='bold')
        q=data[ds]
        for i,ax in enumerate(axes[:,j]):
            pos=i+6*page
            name=PRIMARY[pos]
            x=AXES[name]
            attr=KINDS[name]=='category'
            for m,t,c,mark in (metrics[:2] if ds!='KSDD2' else metrics[2:]):
                values=[value(q[a],m)-value(q['ST'],m) for a in x.values()]
                ax.plot(range(len(x)),values,ls='' if attr else '-',c=c,marker=mark,ms=4,lw=1.2)
            ax.set_xticks(range(len(x)),[tick(a) for a in x],rotation=60 if len(x)>14 else
                          32 if max(map(len,map(tick,x)))>=4 else 0)
            ax.tick_params(axis='x',labelsize=8 if len(x)<15 else 7)
            ax.tick_params(axis='y',labelsize=8)
            ax.set_title(TITLES[pos],fontsize=10,loc='left',pad=6)
            ax.grid(axis='y')
            ax.axhline(0,color=st.MUTE,lw=.75)
            ax.margins(y=.16,x=.045 if len(x)>5 else .13)
    fig.text(.033,.031,'左、中列为检出和误报变化，右列为 AP 和 AUROC 变化。纵轴各自缩放，正值均表示改善。横轴按实测档等距排列。',color=st.MUTE)
    fig.text(.033,.010,'折线连接相邻实测值，未测档位的表现未知。C 为离散类别，复用端点及参数定义见 axis_grid.csv。',color=st.MUTE)
    return fig


def dev(verify,preview):
    q={r['arm']:r for r in csv_rows(OUT.parent/'development.csv')}
    require(len(q)==219,'incomplete dev data')
    st.configure()
    st.FIGS=OUT.parent/'figures'
    fig,ax=plt.subplots(2,1,figsize=(13.8,7.4))
    fig.subplots_adjust(left=.105,right=.975,top=.785,bottom=.142,hspace=.67)
    st.heading(fig,'开发集的最优方向取决于采用的排序指标',
               'E006     /     KSDD2 开发集     /     631 张图     /     相对 ST 的差，百分点')
    panel(fig,ax[0],q,'ap','AP')
    panel(fig,ax[1],q,'auroc','AUROC')
    fig.text(.033,.061,'每列下方标注 λ。固定 β = 0.1，线性 β 从 0 增至 0.2。各面板独立定色，绿表示改善，橙表示退步。',color=st.MUTE)
    fig.text(.033,.023,'残差 D 使用 10 个近邻，AP 型 A 采用原尺度重排。仅显示正负号时，差的绝对值不足 0.05 个百分点。',color=st.MUTE)
    print(st.display(fig,'factor_dev','E006 KSDD2 development',verify,preview))


def draw(rows,verify=False,preview=None):
    data={ds:{r['arm']:r for r in rows if r['dataset']==ds} for ds in DS}
    require(len(rows)==657 and all(len(v)==219 for v in data.values()),'joint comparison missing')
    st.configure()
    st.FIGS=OUT/'figures'
    for job in ('task','cost','rank',0,1,2):
        axis=isinstance(job,int)
        fig=(lines if axis else matrix)(data,job)
        name='axis_'+str(job+1) if axis else 'factor_'+job
        print(name,st.display(fig,name,'E006 '+name,verify,preview),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    p.add_argument('--preview',action='store_true')
    p.add_argument('--dev',action='store_true')
    args=p.parse_args()
    preview=R/'tmp/factor' if args.preview else None
    if args.dev:
        dev(args.verify,preview)
    else:
        draw(csv_rows(OUT/'comparison.csv'),args.verify,preview)
