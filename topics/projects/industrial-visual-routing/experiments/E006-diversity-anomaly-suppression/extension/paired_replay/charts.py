"""P26c. Paired changes against the pointwise strongest fixed controls."""
from argparse import ArgumentParser
from pathlib import Path
import plots6 as ft
from plots6 import R,plt,np,Line2D,require,csv_rows

OUT=Path(__file__).resolve().parent/'results'
DS=('VisA','MVTec','KSDD2')
CODES=('HP00467','HP00474','HP00629','HP01271','HP01365','HP00917','HP01477')
COLORS=(ft.TEAL,ft.INDIGO,ft.ORANGE)


def rd(k):
    return csv_rows(OUT/(k+'.csv'))


def spread():
    fig=plt.figure(figsize=(13.6,7.2))
    ft.heading(fig,'同时超过全部 24 个对照，最难保住的是 MVTec',
       'E006    /    P26c       1,506 个原样过线点    ·    每点同一批 2,000 次分组重抽    ·    每次重定各方法校准阈值')
    for j,(ds,ref)in enumerate(zip(DS,('PA_soft5','PC_MAP_5','PC_MAP_1'),strict=True)):
        rows=rd(ds+'/retention')
        ax=fig.add_axes([.069+.315*j,.22,.262,.525])
        for k,color in zip(('AP192',ref,'best24'),COLORS,strict=True):
            x=np.sort([100*float(r[k])for r in rows])
            y=np.arange(1,len(x)+1)*100/len(x)
            ax.plot(x,y,lw=1.8,color=color)
            mid=np.median(x)
            ax.scatter([mid],[50],s=31,color=color,zorder=5,edgecolor='white',linewidth=.7)
        ax.axhline(50,ls=':',color=ft.MUTE,lw=1)
        ax.set_xticks([0,25,50,75,100])
        ax.set_yticks([0,25,50,75,100])
        ax.set_xlim(-3,103)
        ax.set_ylim(-1,102)
        ax.set_xlabel('保持原判据的重抽比例（%）',labelpad=9)
        ax.set_title(ds+'   /   '+ref,pad=11,fontsize=11.5)
        if j==0:
            ax.set_ylabel('累计代表点占比（%）',labelpad=7)
        ax.grid(axis='x')
    fig.legend(handles=[Line2D([],[],lw=2,label=t,color=color)for t,color in
              zip(('AP192','图题中的单一压缩对照','同次超过全部 24 项'),COLORS,strict=True)],
              bbox_to_anchor=(.50,.896),loc='upper center',ncol=3,frameon=False,fontsize=10.4)
    fig.text(.037,.051,'圆点为每条线的中位数。VisA 和 MVTec 要求微小检出更多、误报不增、宏 AUROC 不降。KSDD2 要求全库 AP 更高。点之间共用图像。',color=ft.MUTE)
    return fig


def margin():
    cases=rd('witness')
    fig=plt.figure(figsize=(14,8.7))
    ft.heading(fig,'最强对照随指标和样本改变，检出与误报的不确定性更大',
         'E006    /    P26c       每次重抽重新计算 24 个固定对照的最佳值    ·    差值全部换算为正向有利    ·    横线为配对 95% 区间')
    for j,(ds,met,scale,label,xlim) in enumerate([
       ('VisA','micro_tp',1,'微小多检出（张）',(-16,65)),('VisA','fp',-1,'少报正常（张）',(-24,16)),
       ('VisA','auroc',100,'宏 AUROC（百分点）',(-2.5,7)),('KSDD2','ap',100,'AP（百分点）',(-5,9)),
       ('MVTec','micro_tp',1,'微小多检出（张）',(-16,18)),('MVTec','fp',-1,'少报正常（张）',(-13,10)),
       ('MVTec','auroc',100,'宏 AUROC（百分点）',(-2.5,3.5)),('MVTec','micro_at_05',100,'5% 召回（百分点）',(-16,16))]):
        i=j//4
        a=fig.add_axes([.10+.225*(j%4),.548-.386*i,.183,.25])
        a.axvline(0,ls='--',color=ft.MUTE,lw=.85)
        q={t['case']:t for t in cases if t['dataset']==ds and t['metric']==met and t['comparison']=='best24'}
        lim=list(xlim)
        for k,code in enumerate(CODES):
            u=q[code]
            lo,hi=sorted([float(u[c])*scale for c in ('lower','upper')])
            x=float(u['difference'])*scale
            color=ft.TEAL if lo>0 else ft.INDIGO
            a.plot([lo,hi],[k,k],color=color,solid_capstyle='round',lw=1.55)
            a.scatter([x],[k],s=24,color=color,edgecolor='white',linewidth=.5,zorder=3)
            lim[0]=min(lim[0],lo-1,x-1)
            lim[1]=max(lim[1],hi+1,x+1)
        a.set_xlim(*lim)
        a.set_yticks(range(len(CODES)),list(CODES) if j%4==0 else ['']*len(CODES),fontsize=9.3)
        a.set_ylim(6.65,-.75)
        a.grid(axis='y')
        a.set_title(ds+'   /   '+label,fontsize=10.35,pad=11)
    fig.text(.034,.061,'绿色为区间下界大于零。5% 一列只作附加诊断。七个展示点从同批测试结果中选出，区间没有消除跨轮筛选带来的乐观偏差。',color=ft.MUTE)
    return fig


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--preview',action='store_true')
    a=parser.parse_args()
    ft.configure()
    ft.FIGS=OUT/'figures'
    for n,fn in (('spread',spread),('margin',margin)):
        print(ft.display(fn(),n,'P26c '+n,a.verify,R/'tmp/paired_replay'if a.preview else None))
