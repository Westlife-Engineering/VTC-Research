"""P24b matched corners at a common threshold. No re-ranking across metrics."""
from argparse import ArgumentParser
from pathlib import Path
import plots6 as ft
from plots6 import np,plt,R,Patch,csv_rows,require

OUT=Path(__file__).resolve().parent/'results'
COLORS=(ft.BLUE,ft.INDIGO,ft.ORANGE,ft.TEAL)
BLOCKS=[('CA0212','mean4',1.2,('两项不动','只调 λ','只换 C','两项都改'),'λ 与 C'),
        ('CA0383','MS0165',2.6691400856807252,('两项不动','只换 D','只调 β','两项都改'),'D 与 β')]


def read(k):
    return csv_rows(OUT/(k+'.csv'))


def coverage():
    fig=plt.figure(figsize=(13.6,7.7))
    ft.heading(fig,'组合带来的有效门限，在两个例子中方向相反',
      'E006     /     P24b       各图固定低档与风险信号，只改变高档端点    ·    横条是实际连续门限范围')
    rows=read('changes')
    for i,(rect,sig,point,labels,heading) in enumerate(BLOCKS):
        ax=fig.add_axes([.103+.491*i,.219,.355,.551])
        checks=[r for r in rows if r['rect']==rect and r['signal']==sig and int(r['code'])>0
                and r['condition'] in ('expanded','all12','spare')]
        ends=(.85,2.4)if i==0 else (2.27,4.69)
        require(all(ends[0]<float(r['left'])<float(r['right'])<ends[1]for r in checks),'crop')
        for j,k in enumerate(('expanded','all12','spare')):
            for h in range(4):
                ranges=[(float(r['left']),float(r['width']))for r in checks
                        if r['condition']==k and int(r['code'])&(1<<h)]
                ax.broken_barh(ranges,(h+(j-1)*.19-.082,.164),
                      facecolors=(ft.BLUE,ft.TEAL,ft.ORANGE)[j],linewidth=0,antialiased=False)
        ax.axvline(point,color=ft.MUTE,lw=.92,ls='--')
        ax.set_xlim(ends)
        ax.grid(axis='x')
        ax.set_ylim(3.52,-.52)
        ax.set_yticks(range(4),labels)
        ax.set_title(heading+'     /     '+sig,pad=16,fontsize=12.6)
        ax.set_xlabel('共同门限 t',labelpad=10)
        for j in range(3):
            ax.axhline(j+.5,color=ft.GRIDLINE,lw=.65)
    fig.legend(handles=[Patch(fc=color,label=name)for color,name in zip((ft.BLUE,ft.TEAL,ft.ORANGE),
        ('按原分胜 24 项','12 种读法均胜','另有一检一报余量'),strict=True)],
        loc='upper center',bbox_to_anchor=(.50,.894),ncol=3,frameon=False,fontsize=10.5)
    fig.text(.032,.068,'虚线标出左图 1.2 与右图 2.66914。所有成功区间均已展示，空白处未通过。不同风险信号的横轴单位不同。',color=ft.MUTE)
    fig.text(.032,.026,'左图的两项变动为 λ 从 2 调至 8、覆盖从原值改为秩。右图为近邻残差改为原多样性、固定抑制改为线性抑制。',color=ft.MUTE)
    return fig


def flips():
    fig=plt.figure(figsize=(13.2,7.5))
    ft.heading(fig,'加入另一项后，单项的改进也可能变成退步',
      'E006     /     P24b       同门限比较    ·    条形为在另一项改变前后，效果严格变号的状态占比')
    keys=('V_micro','V_fp','V_auroc','M_micro','M_fp','M_auroc','K_ap')
    names=('VisA 微小检出','VisA 误报','VisA AUROC','MVTec 微小检出','MVTec 误报','MVTec AUROC','KSDD2 AP')
    for i,(rect,sig,point,labels,heading) in enumerate(BLOCKS):
        ax=fig.add_axes([.149+.480*i,.212,.312,.531])
        bykey={r['metric']:r for r in read('per_signal/'+sig+'_differences')if r['rect']==rect}
        for j,color in enumerate((ft.INDIGO,ft.ORANGE)):
            value=np.array([float(bykey[k]['signflip_'+str(j+1)])*100/16400 for k in keys])
            y=np.arange(len(keys))+(j-.5)*.335
            ax.barh(y,value,height=.28,color=color)
            for a,b in zip(y,value,strict=True):
                ax.text(b+1.03,a,f'{b:.1f}',color=ft.MUTE,fontsize=8.5,va='center')
        ax.set_title(heading+'     /     '+sig,pad=34,fontsize=12.6)
        ax.legend(handles=[Patch(fc=c,label=k)for c,k in zip((ft.INDIGO,ft.ORANGE),
             (('调 λ 的效果','换 C 的效果')if not i else ('换 D 的效果','调 β 的效果')),strict=True)],
              loc='upper center',bbox_to_anchor=(.50,1.113),ncol=2,frameon=False,fontsize=9)
        ax.set_xlim(0,73)
        ax.set_ylim(len(keys)-.54,-.54)
        ax.set_yticks(range(len(keys)),names,fontsize=9.5)
        ax.set_xlabel('变号的状态占比（%）',labelpad=9)
        ax.grid(axis='x')
    fig.text(.032,.067,'每一项都比较另一项关与开时的条件增量。只统计正变负或负变正，两次中有一次持平便不计入。',color=ft.MUTE)
    fig.text(.032,.026,'分母为同一信号的全部 16,400 个共同状态，含空档极限。状态共享图像，比例只描述已测网格。',color=ft.MUTE)
    return fig


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--preview',action='store_true')
    args=cli.parse_args()
    ft.configure()
    ft.FIGS=OUT/'figures'
    for name,fn in (('coverage',coverage),('flips',flips)):
        print(ft.display(fn(),name,'E006 P24b '+name,args.verify,R/'tmp/coupled_axes' if args.preview else None))
