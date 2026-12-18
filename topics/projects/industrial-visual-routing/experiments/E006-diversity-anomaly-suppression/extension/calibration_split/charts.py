"""P26d. Present the calibration and response replacement diagnostics in their own units."""
from argparse import ArgumentParser
from pathlib import Path
import plots6 as ft
from plots6 import R,plt,np,Line2D,require,csv_rows

OUT=Path(__file__).resolve().parent/'results'
DS=('VisA','MVTec','KSDD2')
COLORS=(ft.INDIGO,ft.TEAL,ft.ORANGE)
LABELS=('单抽校准','单抽测试','两侧同抽')


def rd(k):
    return csv_rows(OUT/(k+'.csv'))


def replays():
    fig=plt.figure(figsize=(13,7.3))
    ft.heading(fig,'只改正常校准样本，也会改变同一批图上的胜负',
        'E006    /    P26d      同次超过全部 24 个本地压缩对照的比例    ·    1,506 个原样过线点    ·    每点 2,000 次配对重抽')
    for j,ds in enumerate(DS):
        t=rd(ds+'/best24_joint')
        a=fig.add_axes([.068+.315*j,.215,.262,.525])
        if ds=='KSDD2':
            # The two testing lines coincide by design since K's criterion is AP.
            require([r['passed']for r in t if r['mode']=='test_only']==[r['passed']for r in t if r['mode']=='both'],'KSDD2')
        for i,mode in enumerate(('calibration_only','test_only','both')):
            x=np.sort([float(r['passed'])/20 for r in t if r['mode']==mode])
            require(len(x)==1506,'points')
            y=np.arange(1,len(x)+1)*100/len(x)
            a.step(x,y,where='post',lw=1.8 if j<2 or i!=1 else 3.4,color=COLORS[i],
                   ls='--'if i==2 else '-')
            a.scatter(np.median(x),50,color=COLORS[i],s=36,edgecolor='white',linewidth=.55,zorder=4)
        a.set(xlim=(-3,103),ylim=(-1,102),xticks=[0,25,50,75,100],yticks=[0,25,50,75,100])
        a.grid(axis='x')
        a.set_title(ds,pad=12,fontsize=12)
        a.set_xlabel('同库重抽保持率（%）',labelpad=10)
        if not j:
            a.set_ylabel('累计代表点占比（%）',labelpad=6)
    fig.legend(handles=[Line2D([],[],lw=2,label=lab,color=col,ls='--' if i==2 else '-')
            for i,(lab,col)in enumerate(zip(LABELS,COLORS,strict=True))],
            bbox_to_anchor=(.5,.891),loc='upper center',ncol=3,frameon=False,fontsize=10.7)
    fig.text(.039,.048,'圆点是中位数。单抽时另一侧取原图。KSDD2 只判全异常 AP，固定测试时通过率保持在 100%，另两条曲线完全重合。',color=ft.MUTE)
    return fig


def products():
    fig=plt.figure(figsize=(13.9,7.75))
    ft.heading(fig,'去掉 screw 后，微小图上的局部排序和实际报警分开了',
        'E006    /    P26d      MVTec    ·    相对 Bm 的 33 个代表点    ·    5% 误报率下微小召回上升，宏 AUROC 下降    ·    纵轴为替入来源')
    v=rd('MVTec/groups')
    q={(r['excluded'],r['source'],r['metric']):r for r in v if r['group']=='M33'}
    labels=['校准图','测试正常','微小异常','其他异常','总差']
    for j,(metric,title,unit)in enumerate([('micro_at_05','5% 误报率下微小召回（百分点）',100.),
          ('micro_tp','实际微小检出（张）',1.),('auroc','宏 AUROC（百分点）',100.)]):
        a=fig.add_axes([.105+.308*j,.202,.245,.524])
        a.axvline(0,color=ft.MUTE,ls='--',lw=1.)
        for i,key in enumerate(('calibration','normal','micro','other','total')):
            for h,cut in enumerate(('','screw')):
                y=i+.11*(2*h-1)
                r=q[cut,key,metric]
                require(int(r['n'])==33,'subset')
                lo,m,hi=[float(r[k])*unit for k in ('q25','median','q75')]
                a.plot([lo,hi],[y,y],lw=2.25,color=COLORS[h],solid_capstyle='round')
                a.scatter(m,y,s=37,color=COLORS[h],edgecolor='white',linewidth=.6,zorder=4)
        a.set_ylim(4.53,-.58)
        a.set_yticks(range(5),labels if j==0 else ['']*5)
        a.set_xlabel(title,fontsize=10.4,labelpad=10)
        a.axhline(3.5,lw=.65,color=ft.MUTE,alpha=.5)
        a.grid(axis='y')
        a.margins(x=.13)
    fig.legend(handles=[Line2D([],[],marker='o',lw=1.7,label=x,color=c)for x,c in
                       zip(('全库','去掉 screw'),COLORS[:2],strict=True)],bbox_to_anchor=(.5,.875),
                        loc='upper center',ncol=2,frameon=False,fontsize=10.8)
    fig.text(.037,.041,'对固定答案按全部 24 种先后顺序分摊 W 与 Bm 的差。点与线表示 33 个点的中位数和四分位范围。各点的分摊相加等于总差，中位数不必相加。',color=ft.MUTE)
    return fig


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--preview',action='store_true')
    a=parser.parse_args()
    ft.configure()
    ft.FIGS=OUT/'figures'
    for n,fn in (('replays',replays),('products',products)):
        print(ft.display(fn(),n,'P26d '+n,a.verify,R/'tmp/calibration_split'if a.preview else None))
