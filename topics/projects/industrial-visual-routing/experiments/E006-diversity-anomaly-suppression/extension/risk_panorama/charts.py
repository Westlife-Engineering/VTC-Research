"""P27. Coverage of directional pairs, local threshold sensitivity and paired bootstrap."""
from argparse import ArgumentParser
from pathlib import Path
import plots6 as ft
from plots6 import R,plt,np,Line2D,Patch,require,csv_rows

OUT=Path(__file__).resolve().parent/'results'


def rd(key):
    return csv_rows(OUT/(key+'.csv'))


def labels():
    segments=rd('segments/complete')
    return [f"WP{i+1:05}    {r['signal']}    {r['arm']}"for i,r in enumerate(segments)]


def census():
    fig=plt.figure(figsize=(13.6,7.6))
    ft.heading(fig,'达到原分要求的信号很多，移除产品后仍通过的集中在少数方案',
        'E006    /    P27      1,414 个风险信号 × 550 个方向    ·    每种信号遍历三库校准和测试的全部阈值')
    rows=rd('panorama/populations')
    families=('tail','adaptive','shape','gate','window','cluster','post','mean4','labels')
    names=('尾部','自适应','形状','门限','窗口','聚集','后处理','四信号均值','合计')
    rules=('AP192','previous','raw','all12','spare','spare_iso','spare_iso_omit')
    xnames=('胜 AP192','胜原 12 项','胜 24 项','12 种读法','加报警余量','加同误报','加逐产品删除')
    tab={(r['name'],r['rule']):r for r in rows if r['origin']=='all'and r['group']in ('family','all')}
    a=fig.add_axes([.165,.205,.79,.611])
    counts=np.array([[int(tab[k,u]['active_signals']) for u in rules] for k in families])
    n=np.array([int(tab[k,rules[0]]['signals']) for k in families])
    require(counts[-1,-1]==11 and np.all(counts[:-1].sum(0)==counts[-1]),'all signals')
    a.imshow(counts/n[:,None],cmap='GnBu',vmin=0,vmax=1,aspect='auto',interpolation='nearest')
    for j in range(len(names)):
        for i in range(len(rules)):
            a.text(i,j,f'{counts[j,i]:,}',ha='center',va='center',fontsize=11.3,
                   color='white' if counts[j,i]/n[j]>=.68 else ft.INK,weight='bold'if j==8 else 'normal')
    a.set_yticks(range(9),[f'{x}   ({y:,})'for x,y in zip(names,n,strict=True)])
    a.set_xticks(range(len(rules)),xnames)
    a.xaxis.tick_top()
    a.tick_params(axis='x',pad=11,labelsize=10.5)
    a.tick_params(axis='y',pad=8,labelsize=10.3)
    a.axhline(7.5,color='white',lw=2)
    fig.text(.04,.115,'格内为至少有一组方向和阈值通过的信号数，颜色越深代表该行通过比例越高。各列由左至右逐步叠加条件。',color=ft.MUTE)
    fig.text(.04,.064,'括号为相应分母。按信号名统计，7 个数据分区逐值相同的 5 个重复项不影响 24 项及其后各列。',color=ft.MUTE)
    return fig


def neighborhood():
    fig=plt.figure(figsize=(14.1,8.0))
    ft.heading(fig,'全部检查都通过的区间很窄',
        'E006    /    P27      12 个最大连续区间    ·    各自中点左右 0.15 个正常参考标准化单位    ·    条件逐项叠加')
    data=rd('edges/curve')
    seg=rd('segments/complete')
    a=fig.add_axes([.225,.195,.58,.575])
    rules=('raw','all12','spare_iso','spare_iso_omit')
    colors=('#dae4ef','#93c1cc',ft.INDIGO,ft.ORANGE)
    title=('原分胜 24 项','12 种读法','报警余量和同误报','再通过 27 次剔除')
    a.axvline(0,color=ft.MUTE,ls=':',lw=.8,zorder=-1)
    for i,row in enumerate(seg):
        values=[v for v in data if v['case']==f'WP{i+1:05}']
        hi=np.array([float(v['t'])for v in values])-float(row['midpoint'])
        lo=np.r_[-.15,hi[:-1]]
        for j,rule in enumerate(rules):
            keep=np.array([v[rule]=='1'for v in values])
            first=keep&~np.r_[False,keep[:-1]]
            last=keep&~np.r_[keep[1:],False]
            for l,h in zip(lo[first],hi[last],strict=True):
                a.barh(i,h-l,left=l,height=.62,color=colors[j],zorder=1+j)
        a.scatter([0.],[i],s=16,marker='o',color=ft.ORANGE,zorder=6,linewidth=.45,edgecolor='white')
        a.text(.156,i,f"{float(row['width']):.5f}",ha='left',va='center',color=ft.INK,fontsize=10,clip_on=False)
        a.text(.217,i,row['states'],ha='right',va='center',color=ft.MUTE,fontsize=10,clip_on=False)
    a.set(xlim=(-.15,.15),ylim=(11.55,-.55))
    a.set_yticks(range(12),labels())
    a.set_xticks(np.linspace(-.15,.15,7))
    a.set_xlabel('相对区间中点的门限偏移',labelpad=8)
    a.tick_params(axis='y',pad=9)
    a.grid(axis='x')
    for x,v in ((.156,'宽度'),(.217,'状态数')):
        a.text(x,-.98,v,ha='left' if x<.2 else 'right',va='center',color=ft.MUTE,fontsize=10.3,clip_on=False)
    fig.legend(handles=[Patch(color=c,label=t)for t,c in zip(title,colors,strict=True)],
       bbox_to_anchor=(.5,.876),loc='upper center',ncol=4,frameon=False,fontsize=10.8)
    fig.text(.039,.046,'最右两列只计算橙色区间，圆点标记中点。相邻状态共享绝大部分输入。橙色区间的 24 个边界中，每处只需一张校准图或测试图改变选路。',color=ft.MUTE)
    return fig


def hold():
    fig=plt.figure(figsize=(13.8,7.9))
    ft.heading(fig,'同一张表上的领先，经过正常校准和测试重抽后能保留多少',
        'E006    /    P27      12 个区间中点    ·    各库 2,000 次配对重抽    ·    横轴为重抽中通过比较的比例（%）')
    colors=(ft.TEAL,ft.INDIGO,ft.ORANGE)
    rules=('AP192','best24','Bm')
    titles=('对 AP192','对全部 24 项','对正常均值平移 Bm')
    rows=rd('recheck/complete/overview')
    for j,d in enumerate(('VisA','MVTec','KSDD2')):
        a=fig.add_axes([.22+.259*j,.166,.218,.561])
        for i,(key,c)in enumerate(zip(rules,colors,strict=True)):
            y=np.arange(12)+(i-1)*.2
            val=[float(r[d+'_'+key])*100 for r in rows]
            a.scatter(val,y,s=40,color=c,edgecolor='white',linewidth=.5,zorder=4)
        a.set(xlim=(-3,103),ylim=(11.6,-.6),xticks=(0,25,50,75,100))
        a.set_yticks(range(12),labels()if j==0 else ['']*12)
        a.set_title(d,pad=8,fontsize=12)
        a.tick_params(axis='y',pad=8)
        a.grid(axis='both')
    fig.legend(handles=[Line2D([],[],lw=0,marker='o',color=c,label=t)for t,c in zip(titles,colors,strict=True)],
      bbox_to_anchor=(.51,.874),loc='upper center',ncol=3,frameon=False,fontsize=11.2)
    fig.text(.038,.057,'两大库要求微小检出上升、误报不增加且宏 AUROC 不降，KSDD2 按全异常 AP。各库分开重抽。中点由同批测试图筛出，保持率仅用于诊断。',color=ft.MUTE)
    return fig


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--preview',action='store_true')
    a=ap.parse_args()
    ft.configure()
    ft.FIGS=OUT/'figures'
    for name,fn in (('census',census),('neighborhood',neighborhood),('retention',hold)):
        print(ft.display(fn(),name,'P27 '+name,a.verify,R/'tmp/risk_panorama' if a.preview else None))
