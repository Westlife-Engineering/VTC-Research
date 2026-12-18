"""P26. Success by family, common gate intervals and product sensitivity."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import plots6 as ft
from plots6 import np,plt,R,Patch,csv_rows,require
from matplotlib.colors import LinearSegmentedColormap

OUT=Path(__file__).resolve().parent/'results'
FAMILIES=('grid','initial','extra_axis','bridge','earlier_control','challenger')
CATEGORIES=('五项网格','初始其他','扩展单轴','桥接等','原对照','补充对照')


def rd(k):
    return csv_rows(OUT/(k+'.csv'))


def matrix():
    records=rd('successful_lines')
    lows=['X_RO_2_'+v for v in ('ZO','FO','LO','FR','LR')]+['X_RM_2_'+v for v in ('FO','LO','FR','LR')]
    require(set(lows)=={r['low']for r in records},'low identity')
    labels=['原 A   ·   关','原 A   ·   固原','原 A   ·   线原','原 A   ·   固秩','原 A   ·   线秩',
            '中层 A   ·   固原','中层 A   ·   线原','中层 A   ·   固秩','中层 A   ·   线秩']
    fig=plt.figure(figsize=(13.8,8.25))
    ft.heading(fig,'通过的 275 个方向只用了 9 种低档端点，但高档有 92 种',
          'E006     /     P26       225 个端点所有不同方向 × 5 个信号    ·    数字为有成功门限的线数')
    cmap=LinearSegmentedColormap.from_list('bluegreen',[ft.LIGHT,'#c4e3dc',ft.TEAL,'#135066'])
    for i,(key,num,title) in enumerate([('raw',615,'按原分胜过全部 24 项'),('all12',201,'同一门限在 12 种读法下都胜')]):
        ax=fig.add_axes([.136+.431*i,.227,.384,.516])
        z=np.zeros((len(lows),len(FAMILIES)),int)
        for r in records:
            z[lows.index(r['low']),FAMILIES.index(r['high_family'])]+=int(int(r[key])>0)
        require(z.sum()==num,'valid counts')
        u=np.sqrt(z)
        ax.imshow(u,cmap=cmap,aspect='auto',interpolation='none',vmin=0,vmax=8)
        for a,b in np.ndindex(z.shape):
            ax.text(b,a,str(z[a,b]),color='white' if u[a,b]>4.8 else ft.INK if z[a,b]else '#9cafbc',
                      ha='center',va='center',fontsize=10)
        ax.axhline(4.5,color='white',lw=2)
        ax.set_xticks(range(6),CATEGORIES,fontsize=9.3)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.set_yticks(range(len(lows)),labels if not i else ['']*len(lows),fontsize=9.6)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title+f'    ·    {num} 条',fontsize=12,pad=26)
        ax.set_xlabel('高档端点所属组',labelpad=14)
    fig.text(.032,.098,'低档全部用十近邻残差和 λ = 2。行标签后两字表示固定或线性 β、原值或秩覆盖。白线下方使用中层异常项。',color=ft.MUTE)
    fig.text(.032,.051,'其余 216 个低档端点在此次扫描中没有过线。同一方向可能用不同信号或多个门限通过。每格都保留零值，两图颜色共用平方根刻度。',color=ft.MUTE)
    return fig


def gate():
    fig=plt.figure(figsize=(13.8,8.65))
    ft.heading(fig,'高档选多少异常格，会改变可用门限的范围',
        'E006     /     P26       固定 MS0165    ·    比较两种低档抑制和相同的高档端点    ·    横条展示每一段成功门限')
    rows=rd('intervals/MS0165')
    groups=['D3_high_count_'+str(k)for k in (96,128,144,160,176)]+[
        'X_OO_8_ZO','X_OO_12_ZO','X_OO_16_ZO','X_OO_32_ZO','X_OO_64_ZO']
    labels=['高池  '+str(k)for k in (96,128,144,160,176)]+['λ = '+str(k)for k in (8,12,16,32,64)]
    tests=('raw','all12','spare','omit27')
    colors=(ft.BLUE,ft.TEAL,ft.ORANGE,ft.INDIGO)
    ranges={}
    for r in rows:
        if r['low'] in ('X_RO_2_ZO','X_RO_2_FO') and r['high'] in groups and r['group']in tests:
            ranges.setdefault((r['low'],r['high'],r['group']),[]).append((float(r['left']),float(r['width'])))
    v=[a for items in ranges.values()for a in items]
    lo=min(a for a,b in v)-.11
    hi=max(a+b for a,b in v)+.11
    for i,low in enumerate(('X_RO_2_ZO','X_RO_2_FO')):
        ax=fig.add_axes([.098+i*.476,.218,.387,.550])
        for j,k in enumerate(groups):
            for u,name in enumerate(tests):
                spans=ranges.get((low,k,name),[])
                ax.broken_barh(spans,(j-.36+u*.18,.16),facecolors=colors[u],linewidth=0,antialiased=False)
        ax.axhline(4.5,lw=1.2,color=ft.MUTE)
        ax.set_yticks(range(10),labels,fontsize=9.3)
        ax.set_xlim(lo,hi)
        ax.set_ylim(9.5,-.5)
        ax.grid(axis='x')
        ax.set_title(('低档关闭抑制','低档固定 β = 0.1、原覆盖')[i],fontsize=12,pad=12)
        ax.set_xlabel('共同门限 t',labelpad=10)
    fig.legend(handles=[Patch(fc=c,label=k) for c,k in zip(colors,('原分胜 24 项','12 种读法均胜','另有一检一报余量','原分删产品全过'),strict=True)],
          bbox_to_anchor=(.5,.898),loc='upper center',ncol=4,frameon=False,fontsize=9.7)
    fig.text(.032,.075,'上半为 D3 在最高异常的 192 格中保留的个数，其余名额来自另外 384 格。下半为高档原多样性、原 A、关闭抑制时的 λ。',color=ft.MUTE)
    fig.text(.032,.031,'低档均为十近邻残差、原 A、λ = 2。空白处在这些门限未达标。紫色只要求原分与逐产品剔除，和青色或橙色无包含关系。',color=ft.MUTE)
    return fig


def products():
    rows=rd('product')
    fig=plt.figure(figsize=(13.8,7.85))
    ft.heading(fig,'优势最依赖哪些产品',
        'E006     /     P26       242,585 个原分胜 24 项的共同状态    ·    候选和所有对照同步删去一个产品')
    denom=sum(int(r['states'])for r in rd('summary')if r['signal']=='ALL'and r['condition']=='raw')
    for i,d in enumerate(('VisA','MVTec')):
        ax=fig.add_axes([.125+i*.498,.21,.327,.562])
        block=[r for r in rows if r['dataset']==d and r['group']=='raw']
        counts={k:Counter()for k in ('micro','fp','auc','failed')}
        for row in block:
            for k,v in counts.items():
                v[row['product']]+=int(row[k])
        items=sorted(counts['failed'],key=lambda k:(-counts['failed'][k],k))
        positions=np.arange(len(items))
        def apply(k):
            return np.array([counts[k][v] for v in items])*100/denom
        ax.barh(positions,apply('failed'),height=.72,color='#ccdce7')
        for k,marker,color in [('micro','o',ft.INDIGO),('fp','x',ft.ORANGE),('auc','^',ft.TEAL)]:
            ax.scatter(apply(k),positions,marker=marker,color=color,s=24,lw=.9,zorder=3)
        ax.grid(axis='x')
        ax.set_xlim(-2,103)
        ax.set_ylim(len(items)-.42,-.58)
        ax.set_yticks(positions,items,fontsize=9.1)
        ax.set_xlabel('删去该产品后失去优势的状态占比（%）',labelpad=9)
        ax.set_title(d,fontsize=12,pad=14)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Patch(fc='#ccdce7',label='任一条件失败')]+[Line2D([],[],ls='',marker=m,color=c,label=k,markersize=5.4)
           for k,m,c in [('微小检出','o',ft.INDIGO),('误报','x',ft.ORANGE),('宏 AUROC','^',ft.TEAL)]],
           bbox_to_anchor=(.5,.894),loc='upper center',ncol=4,frameon=False,fontsize=9.8)
    fig.text(.032,.057,'同一状态可能同时失去多项优势。按已测门限状态计权，共享相同的原图和产品。此比例不能解释为新产品的失败概率。',color=ft.MUTE)
    return fig


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--preview',action='store_true')
    a=ap.parse_args()
    ft.configure()
    ft.FIGS=OUT/'figures'
    for name,fn in (('matrix',matrix),('gate',gate),('products',products)):
        print(ft.display(fn(),name,'P26 '+name,a.verify,R/'tmp/host_frontier'if a.preview else None))
