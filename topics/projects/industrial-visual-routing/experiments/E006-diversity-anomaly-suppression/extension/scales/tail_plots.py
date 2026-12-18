"""Full-range responses, all observed levels. No extrapolation."""
from pathlib import Path
import argparse
import plots6 as g
from plots6 import Line2D,np,plt,csv_rows,require,R

OUT=Path(__file__).resolve().parent/'results'


def pool(k):
    return [r for r in csv_rows(OUT/('tails_'+k+'.csv')) if r['dataset']=='ALL' and r['category']=='ALL']


def single():
    data=pool('scan')
    fig,axs=plt.subplots(1,3,figsize=(14.,5.9))
    fig.subplots_adjust(left=.058,right=.97,top=.714,bottom=.245,wspace=.23)
    g.heading(fig,'选集离开 ST 后可以向它靠近，也可以靠近另一个极限',
        'E006     /     P8     /     876 张正常图留一     /     192 行中被替换的平均格数')
    styles=[('st',g.INK,'相对于 ST','o'),('high',g.ORANGE,'相对于大参数极限','s')]
    fig.legend(handles=[Line2D([],[],c=c,lw=2,marker=m,ms=4,label=z) for _,c,z,m in styles],
               bbox_to_anchor=(.5,.795),loc='center',frameon=False,ncol=2)
    for j,(ax,axis,title,xlab,nums,xticks) in enumerate(zip(axs,('gain','shape','count'),
             ('十近邻残差强度','等均值幂进度','局部 β 的计数分母'),
             ('残差系数 α','进度指数 p','分母 h'),(41,45,38),
             ([-24,-8,0,8,20,32,48],[-40,-24,-8,0,4,12,20],[0,4,8,12,16,24,31]),strict=True)):
        rows=sorted((r for r in data if r['axis']==axis),key=lambda r:float(r['level']))
        require(len(rows)==nums,'single-axis coverage')
        x=np.array([np.log2(float(r['level'])) if float(r['level'])>0 else -30. for r in rows])
        # ST itself is the upper limit for count. Display that sequence only once.
        for k,c,_,m in styles[:1 if axis=='count' else 2]:
            y=[float(r[k+'_different_cells_mean']) for r in rows]
            ax.plot(x,y,color=c,lw=1.75,marker=m,ms=3.2)
        ax.set_title(title,fontsize=12,pad=11)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(xlab,labelpad=7)
        if axis=='gain':
            ax.axvline(-27,lw=.7,c=g.MUTE,ls=':')
            ax.set_xticks([-30]+xticks,['0']+[r'$2^{%d}$'%v for v in xticks])
        else:
            ax.set_xticks(xticks,[r'$2^{%d}$'%v for v in xticks])
        ax.grid(axis='y')
    fig.text(.032,.103,'正参数按二进制对数定位。左图的零单列。右端分别达到 2⁴⁸、2²⁰ 和 2³¹ − 1。大参数参照依次是负中心方向、只在最后一步扣分、ST。',fontsize=10,color=g.MUTE)
    fig.text(.032,.044,'中图极限进度最后一步的 β 为 48。右图两条曲线重合，只画一条。图中选择差反映选集变化，不代表语言检测质量。',fontsize=10,color=g.MUTE)
    return fig


def joint():
    data=pool('cross')
    fig,axs=plt.subplots(1,2,figsize=(14.,6.25))
    fig.subplots_adjust(left=.095,right=.95,top=.744,bottom=.268,wspace=.235)
    g.heading(fig,'覆盖方式能否区分，取决于异常权重和扣分强度',
        'E006     /     P8     /     112 张正常图 × 2 种 D × 3 种 A × 2 种进度     /     与原覆盖相比的平均变格数')
    levels=sorted(set(float(r['level']) for r in data))
    weights=sorted(set(float(r['weight']) for r in data))
    require((len(levels),len(weights))==(17,6) and len(data)==1224,'full grid')
    for ax,key,title in zip(axs,('raw','rank'),('乘残差余弦的覆盖 raw','正值上重排的覆盖 rank'),strict=True):
        table=[]
        for w in weights:
            a=[]
            for value in levels:
                rows=[r for r in data if float(r['weight'])==w and float(r['level'])==value]
                require(len(rows)==12,'crossed cells')
                a.append(np.mean([float(r['base_vs_'+key+'_different_cells_mean']) for r in rows]))
            table.append(a)
        m=ax.imshow(table,aspect='auto',interpolation='none',cmap='YlGnBu',vmin=0.,vmax=80.)
        ax.set_title(title,pad=12)
        ax.set_ylabel('异常权重 λ')
        ax.set_yticks(range(6),['¼','2','4','8','64','16,384'])
        ticks=[f'{x:g}' if x<16384 else r'$2^{%d}$'%np.log2(x) for x in levels]
        ax.set_xticks(range(len(ticks)),ticks,rotation=50,ha='right',fontsize=9)
        ax.set_xlabel('固定 β 或线性终值',labelpad=3)
        for j,row in enumerate(table):
            for i,v in enumerate(row):
                val='0' if v==0. else ('<1' if v<1. else str(round(v)))
                ax.text(i,j,val,ha='center',va='center',fontsize=8.2,color='white' if v>=49 else g.INK)
    fig.text(.032,.102,'所有方格用同一色标，数值为四舍五入后的格数。正差不足 1 格单独标注。两种扣分进度分别给出相同的权重。',fontsize=10,color=g.MUTE)
    fig.text(.032,.04,'rank 保留原覆盖中有正贡献的边，足够强的扣分会使两者给出同序。raw 能使部分边贡献归零，大系数时仍保留不同选集。',fontsize=10,color=g.MUTE)
    return fig


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--preview',action='store_true')
    args=cli.parse_args()
    g.configure()
    g.FIGS=OUT/'figures'
    for name,fn in [('ends',single),('coverage',joint)]:
        print(g.display(fn(),name,'E006 P8',args.verify,R/'tmp/tails' if args.preview else None))
