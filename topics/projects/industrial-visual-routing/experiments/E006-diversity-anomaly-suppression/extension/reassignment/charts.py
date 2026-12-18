"""Show support and outcome on the same matched grid. Rows never sorted by performance."""
import argparse
from pathlib import Path
import plots6 as style
from plots6 import Line2D, np, plt, csv_rows, require, R, mpl
from analysis6 import keyed

OUT=Path(__file__).resolve().parent/'results'
MODES=('product','gate','rank','profile','joint','own')
LABELS=('产品','同侧','风险秩','均值档','联合','对应秩')
DIAGS=('actual','removed','only','restore')
DESC=('真实回答','去掉偏移','仅用偏移','放回偏移')
COLOR=(style.INK,style.PURPLE,style.ORANGE,style.TEAL)


def matrix():
    records=csv_rows(OUT/'inventory.csv')
    arms=[r['arm'] for r in records]
    names=[r['arm']+'   '+(r['selection'][:13]+'…' if len(r['selection'])>14 else r['selection']) for r in records]
    mv=keyed(csv_rows(OUT/'support.csv'),'dataset','arm','mode')
    diff=keyed(csv_rows(OUT/'effects.csv'),'dataset','arm','mode','kind','metric')
    fig,axes=plt.subplots(1,3,figsize=(15.3,12.8),sharey=True)
    fig.subplots_adjust(left=.158,right=.982,top=.846,bottom=.115,wspace=.075)
    style.heading(fig,'保留风险次序后，原分配相对同频重排的 AUROC 优势缩小',
                  'E006     /     P14     /     VisA     /     26 条规则 × 6 个分层条件     /     511 次重排均值')
    fig.text(.034,.907,'每格在同一产品、同一分层下重排。无测试图实际换路的格以短横线标记。后两栏的差值均为原分配减重排，单位为百分点。',fontsize=10,color=style.MUTE)
    grid=np.array([[float(mv['VisA',a,m]['changed_fraction'])*100 for m in MODES] for a in arms])
    for i,(ax,title) in enumerate(zip(axes,('测试图实际换路（%）','真实回答的 AUROC 差','去偏移后的 AUROC 差'),strict=True)):
        ax.set_title(title,loc='left',pad=12,fontsize=12)
        z=grid
        if i:
            z=np.array([[float(diff['VisA',a,m,DIAGS[i-1],'auroc']['delta'])*100 for m in MODES] for a in arms])
        cmap=mpl.colors.LinearSegmentedColormap.from_list('effects',[style.ORANGE,'#fafbfd',style.TEAL])
        if not i:
            cmap=mpl.colors.LinearSegmentedColormap.from_list('coverage',['#fafbfd',style.BLUE])
        bound=(100 if i==0 else 10.5 if i==1 else 1.6)
        require(np.max(np.abs(z))<=bound,'color bounds')
        ax.imshow(z,cmap=cmap,vmin=-bound if i else 0,vmax=bound,aspect='auto',interpolation='none')
        ax.set_xticks(range(6),LABELS,fontsize=9.3)
        ax.tick_params(top=True,labeltop=True,bottom=False,labelbottom=False,pad=5,length=0)
        ax.set_yticks(range(len(arms)),names,fontsize=9.6)
        for r,c in np.ndindex(z.shape):
            v=z[r,c]
            value='—' if not grid[r,c] else f'{v:.0f}' if not i else f'{v:.1f}' if abs(v)>=.05 else '0'
            ax.text(c,r,value,ha='center',va='center',fontsize=9.05,color='white' if abs(v)>.58*bound else style.INK)
        for y in (.5,5.5,6.5,8.5,9.5,12.5,14.5,19.5):
            ax.axhline(y,lw=.82,color=style.MUTE,alpha=.45)
    fig.text(.034,.063,'“同侧”限定在 z ≥ 2 的同侧。“风险秩”保留风险的 16 档。“均值档”保留原端点的正常均值四档。“联合”同时保留三项。“对应秩”采用表列信号的 16 档。',fontsize=10,color=style.MUTE)
    fig.text(.034,.032,'中栏色阶为 ±10.5，右栏为 ±1.6。蓝色深度表示实际换路比例，绿色表示原分配更好。接近零的值经过舍入。所有变化与未舍入数见 effects 和 support 表。',fontsize=10,color=style.MUTE)
    return fig


def directions():
    data=keyed(csv_rows(OUT/'direction.csv'),'dataset','contrast','metric')
    contrasts=('Q14-Q15','Q16-Q17','Q18-Q19','Q26-Q25')
    names=('P11  均值目标','P12  二阶匹配','P12  累积分布匹配','P13  G 减 U')
    fig,axs=plt.subplots(1,4,figsize=(15.4,6.65),sharey=True)
    fig.subplots_adjust(left=.08,right=.985,top=.715,bottom=.205,wspace=.11)
    style.heading(fig,'KSDD2 的前六格方向差依赖置换时是否保持风险分层',
                  'E006     /     P14     /     KSDD2     /     方向间的重排效应之差     /     AP 百分点')
    for j,(ax,id_,title) in enumerate(zip(axs,contrasts,names,strict=True)):
        ax.grid(axis='x')
        ax.axvline(0,c=style.INK,lw=1)
        ax.set_title(title,loc='left',fontsize=11)
        if j==2:
            ax.axhspan(-.46,.46,color=style.SEA,zorder=-4)
        for i,(k,c) in enumerate(zip(DIAGS,COLOR,strict=True)):
            h=[data['KSDD2',id_+'_'+m+'_'+k,'ap'] for m in MODES]
            y=np.arange(6)+(i-1.5)*.18
            def vals(key):return np.array([float(r[key])*100 for r in h])
            ax.hlines(y,vals('joint_low'),vals('joint_high'),lw=1.2,color=c,alpha=.7)
            ax.scatter(vals('delta'),y,s=25,color=c,marker='o',zorder=3)
            ax.scatter(vals('delta_all'),y,s=22,color=c,marker='|',zorder=3)
        ax.set_ylim(5.6,-.6)
        ax.set_yticks(range(6),LABELS)
        ax.set_xlim(-16,16)
        ax.set_xticks([-14,-7,0,7,14])
    fig.legend(handles=[Line2D([],[],c=c,marker='o',label=t) for c,t in zip(COLOR,DESC)],
               ncol=4,frameon=False,loc='center',bbox_to_anchor=(.5,.785))
    fig.text(.034,.102,'每个方向都先减去该条件下重排后的 AP，再算高侧减低侧。前三栏以三层前六格保留率区分方向，末栏的两条规则在该库完全相同。',fontsize=10,color=style.MUTE)
    fig.text(.034,.05,'圆点与横线用前 8 次重排和 2,000 次配对重抽，区间同时校正 96 项。短竖线使用全部 511 次重排。两者可能重合。',fontsize=10,color=style.MUTE)
    return fig


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--preview',action='store_true')
    q=ap.parse_args()
    style.configure()
    style.FIGS=OUT/'figures'
    for name,fn in [('matrix',matrix),('directions',directions)]:
        print(name,style.display(fn(),name,'E006 P14 '+name,q.verify,
                                 R/'tmp/reassignment' if q.preview else None))
