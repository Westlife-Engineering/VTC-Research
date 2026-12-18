"""P24. Matched counterfactuals at every original segment midpoint and a prespecified example."""
from argparse import ArgumentParser
from pathlib import Path
import plots6 as ft
from plots6 import np,plt,R,Patch,csv_rows,require

OUT=Path(__file__).resolve().parent/'results'
DS=('VisA','MVTec','KSDD2')


def read(name,group='official'):
    z=csv_rows(OUT/(name+'.csv'))
    return [v for v in z if v.get('group',group)==group and v.get('direction','forward')=='forward'
                         and v.get('precision','original')=='original']


def mechanism():
    fig=plt.figure(figsize=(13.6,7.5))
    ft.heading(fig,'跨档正负对解释了主要排序增量','E006     /     P24       原评分通过 24 项的 358 个连续区间    ·    每段中点等权')
    ax=fig.add_axes([.101,.258,.35,.50])
    rows=read('ranking')
    require(tuple(x['dataset']for x in rows)==DS,'datasets')
    for j,(key,color) in enumerate([('cross',ft.BLUE),('hh',ft.ORANGE),('delta',ft.INDIGO)]):
        y=np.arange(3)+(j-1)*.213
        x=np.array([float(t[key])*100 for t in rows])
        ax.barh(y,x,color=color,height=.178)
        for r,u in zip(y,x,strict=True):
            ax.text(u+np.sign(u)*.059,r,f'{u:+.2f}',va='center',ha='left'if u>=0 else 'right',
                    fontsize=9,color=ft.MUTE)
    ax.axvline(0,color=ft.MUTE,lw=.7)
    ax.grid(axis='x')
    ax.set_yticks(range(3),DS)
    ax.set_ylim(2.5,-.5)
    ax.set_xlim(-1.1,5.45)
    ax.set_xlabel('切换相对固定低端的宏 AUROC 变化（点）',labelpad=11)
    ax.set_title('高档内部与跨档次序的贡献',pad=15,fontsize=12)
    fig.legend(handles=[Patch(fc=c,label=k) for k,c in [('跨档',ft.BLUE),('高档内部',ft.ORANGE),('总量',ft.INDIGO)]],
           loc='upper center',bbox_to_anchor=(.276,.887),ncol=3,frameon=False,fontsize=9)
    panel=fig.add_axes([.642,.258,.326,.50])
    rows={q['method']:q for q in read('wins')}
    codes=['W','calL_testW','Bm','Bq','Am','Rm','Rq']
    labels=['实际切换 W','只换测试图','仅加均值差','仅加分位差','AP192 加均值差','扣均值差','扣分位差']
    for j,(key,color) in enumerate([('AP192',ft.BLUE),('expanded',ft.TEAL)]):
        y=np.arange(len(codes))+(j-.5)*.323
        values=[int(rows[r][key])for r in codes]
        panel.barh(y,values,height=.28,color=color)
        for r,v in zip(y,values,strict=True):
            panel.text(v+6,r,str(v),va='center',fontsize=8.8,color=ft.MUTE)
    panel.grid(axis='x')
    panel.set_xlim(0,402)
    panel.set_ylim(6.62,-.58)
    panel.set_yticks(np.arange(len(labels)),labels,fontsize=9)
    panel.set_xlabel('保留三库共同优势的原区间数',labelpad=11)
    panel.set_title('改变读出或校准后还能保留多少',pad=15,fontsize=12)
    fig.legend(handles=[Patch(fc=ft.BLUE,label='胜 AP192'),Patch(fc=ft.TEAL,label='胜全部 24 项')],ncol=2,
            loc='upper center',bbox_to_anchor=(.793,.887),fontsize=9,frameon=False)
    fig.text(.032,.083,'左图中，低档图的回答没有改变，因此低档内部贡献为零。右图的平移量来自同产品正常库，分位数取 95%。',color=ft.MUTE)
    fig.text(.032,.041,'所有区间已按原评分胜负筛选，共享图像和端点。平移、扣除以及仅换测试图均用于诊断，未加入正式压缩排名。',color=ft.MUTE)
    return fig


def strata():
    fig=plt.figure(figsize=(12.9,6.7))
    ft.heading(fig,'同一组高风险图中，AP 与 AUROC 的变化方向可以相反',
         'E006     /     P24       KSDD2    ·    CT4152 × mean4    ·    门限 1.2    ·    高档内 98 张异常、170 张正常')
    rows=[r for r in read('KSDD2/high_rank') if r['arm']=='CT4152']
    require(len(rows)==4,'point')
    for j,(k,label) in enumerate([('ap','AP'),('auroc','AUROC')]):
        ax=fig.add_axes([.084+j*.489,.248,.383,.506])
        y=np.array([float(r[k])*100 for r in rows])
        n=np.arange(4)
        ax.bar(n,y,color=[ft.TEAL if u>0 else ft.ORANGE for u in y],width=.58)
        ax.axhline(0,lw=.85,color=ft.MUTE)
        for x,z in enumerate(y):
            ax.text(x,z+.066*np.sign(z),f'{z:+.3f}',ha='center',fontsize=10,va='bottom' if z>0 else 'top')
        ax.set_ylim(-1.75,1.75)
        ax.set_xticks(n,[f'Q{i+1} · {r["n"]} 张' for i,r in enumerate(rows)],fontsize=9)
        ax.set_xlabel('高档异常图按 AP192 原分从低到高分组',labelpad=11)
        ax.set_ylabel(f'对档内 {label} 变化的贡献（点）')
        ax.set_title(f'合计 {y.sum():+.3f} 点',pad=16)
        ax.grid(axis='y')
    fig.text(.032,.071,'正例按原回答同分中秩分组，组内人数可不同。两图都比较固定低端 L 与切换后的高端 U，保持评价图像和正常图不变。',color=ft.MUTE)
    return fig


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--verify',action='store_true')
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    ft.configure()
    ft.FIGS=OUT/'figures'
    for name,fn in (('mechanism',mechanism),('strata',strata)):
        print(ft.display(fn(),name,'E006 P24 '+name,a.verify,R/'tmp/switch_effects' if a.preview else None))
