"""Curves on the native FPR knots and sensitivity to the reference method."""
from argparse import ArgumentParser
from pathlib import Path
import plots6 as ft
from plots6 import R,np,plt,require,csv_rows,Line2D
OUT=Path(__file__).resolve().parent/'results'


def read(name):
    return csv_rows(OUT/(name+'.csv'))


def controls():
    fig=plt.figure(figsize=(13.4,7.55))
    ft.heading(fig,'5% 误报率处的领先会随工作点改变',
       'E006     /     P26b       453 个通过 12 种读法且有完整正常参考的代表点     ·     两库微小召回同时更高')
    tabs={(r['measure'],r['comparator']):int(r['both'])for r in read('summary')
           if r['group']=='stable'and r['direction']=='forward'and r['precision']=='raw'}
    names=('p01','p025','p05','p075','p10','p20')
    labels=('1','2.5','5','7.5','10','20')
    levels=(('AP192','AP192',ft.BLUE),('best24','24 项各自最佳',ft.TEAL),
            ('Bm','正常均值平移 Bm',ft.PURPLE),('drop2','相对 Bm 删任两产品',ft.ORANGE))
    ax=fig.add_axes([.08,.207,.55,.55])
    ids=np.arange(len(names))
    ax.grid(axis='y')
    ax.set_xlim(-.55,5.55)
    for j,(k,label,color)in enumerate(levels):
        x=ids+.215*(j-1.5)
        y=[tabs[m,k]for m in names]
        ax.bar(x,y,width=.187,color=color,label=label,zorder=3)
        for xx,yy in zip(x,y,strict=True):
            ax.text(xx,yy+10,str(yy),ha='center',va='bottom',fontsize=8.2,color=color)
    ax.set_xticks(ids,labels)
    ax.set_ylim(0,513)
    ax.set_yticks([0,100,200,300,400,453])
    ax.set_ylabel('两库同时领先的代表点数',labelpad=8)
    ax.set_xlabel('每产品采用相同的测试误报率（%）',labelpad=9)
    ax.set_title('六个位置   /   原始排序',pad=14,fontsize=12)
    b=fig.add_axes([.694,.207,.265,.55])
    b.grid(axis='y')
    x=np.arange(len(levels))
    for j,(k,label,color)in enumerate(levels):
        y=tabs['a01_10',k]
        b.bar(j,y,color=color,width=.63,zorder=3)
        b.text(j,y+10,str(y),ha='center',fontsize=10,color=color)
    b.set_xticks(x,['AP192','24 项','Bm','删任二'])
    b.set_yticks([0,100,200,300,400,453])
    b.set_ylim(0,513)
    b.set_xlim(-.7,3.7)
    b.set_title('1% 至 10%   /   区间均值',pad=14,fontsize=12)
    b.set_xlabel('比较对象',labelpad=9)
    fig.legend(*ax.get_legend_handles_labels(),bbox_to_anchor=(.495,.9),loc='upper center',
               ncol=4,frameon=False,fontsize=10.3)
    fig.text(.038,.044,'24 项在各库、各位置或窗口独立选取最强的固定对照。窗口比较各方法自己的积分。删任二时，分子与分母同时扣除这两个产品。',color=ft.MUTE)
    return fig


def witnesses():
    fig=plt.figure(figsize=(14,8.5))
    ft.heading(fig,'同一个门控，在不同产品库得到不同的低误报增量',
        'E006     /     P26b      原分微小召回差（百分点）    ·    横轴为相同的产品内误报率    ·    竖跳保留并列处理')
    series=[('HP00308',ft.TEAL),('HP00558',ft.INDIGO),('HP00474',ft.ORANGE),('HP01271',ft.PURPLE)]
    for j,ds in enumerate(('VisA','MVTec')):
        table=read(ds+'/curves')
        for i,(field,title)in enumerate((('Bm','正常均值平移'),('best24','该位置的最强对照'))):
            a=fig.add_axes([.082+.464*j,.535-.387*i,.407,.255])
            a.grid(axis='y')
            a.axhline(0,color=ft.MUTE,lw=1.15,ls='--')
            for k,(case,color) in enumerate(series):
                rows=[r for r in table if r['case']==case]
                require(len(rows)>400,'coverage')
                rows=[r for r in rows if .01<float(r['x'])<=.1
                       or (float(r['x'])==.01 and r['limit']=='right')]
                x=[float(r['x'])*100 for r in rows]
                y=[(float(r['W'])-float(r[field]))*100 for r in rows]
                a.plot(x,y,color=color,lw=1.95 if k==0 else 1.5,ls='-'if k!=1 else '--',
                       zorder=5-k)
            a.set_xlim(1,10)
            a.set_xticks([1,2.5,5,7.5,10],['1','2.5','5','7.5','10'])
            a.set_ylim([(-2.7,5.3),(-3.1,12.4),(-1.8,9.9),(-6.3,7.1)][i*2+j])
            a.set_title(ds+'    /    W 减'+title,pad=10,fontsize=11.6)
            if j==0:
                a.set_ylabel('微小召回差（百分点）')
            if i:
                a.set_xlabel('测试误报率（%）',labelpad=6)
    fig.legend(handles=[Line2D([],[],lw=2,color=color,label=k,ls='--'if i==1 else '-')
               for i,(k,color)in enumerate(series)],loc='upper center',bbox_to_anchor=(.5,.91),
               ncol=4,frameon=False)
    fig.text(.036,.034,'下排在有理节点上比较并连线，最强对照可随位置改变。区间均值另按固定对照逐条计算。W 在每张图上只采用一个端点的回答。',color=ft.MUTE)
    return fig


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    ft.configure()
    ft.FIGS=OUT/'figures'
    for k,fn in (('controls',controls),('witnesses',witnesses)):
        print(ft.display(fn(),k,'P26b '+k,args.verify,R/'tmp/operating_curve'if args.preview else None))
