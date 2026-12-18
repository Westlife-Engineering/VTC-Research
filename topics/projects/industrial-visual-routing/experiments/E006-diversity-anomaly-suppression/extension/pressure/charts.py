"""Render the transfer screen and the actual false-alarm frontier."""
import argparse
from pathlib import Path
from collections import Counter

import plots6 as st
from plots6 import R,plt,np,csv_rows,Line2D,require,Patch

HERE=Path(__file__).resolve().parent
G=HERE/'results'/'grid'
C=HERE/'results'/'continuous'
CONTROLS=[r['arm'] for r in csv_rows(G/'controls.csv') if r['dataset']=='VisA']
PANEL=('P4__CT4153','P4__CT4411','P9b__EL3181','P20__SW1097','P20__SW0692',
       'P20__SW0902','P9b__EL4012','P20__SW0134','P3__Z4_post_three_1_0_above','P18__PX2221')


def combined(base,name):
    return [r for f in sorted(base.glob(name+'_[0-9][0-9].csv')) for r in csv_rows(f)]


def transfer():
    selection={r['arm']:r for r in combined(G,'comparison')}
    counts={r['control']:r for r in csv_rows(G/'screens.csv') if r['family']=='all'}
    require(len(selection)==37398 and len(CONTROLS)==24,'axis inventory')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(14.4,10.7),gridspec_kw={'width_ratios':[1.7,1.]})
    fig.subplots_adjust(left=.155,right=.955,top=.82,bottom=.094,wspace=.11)
    st.heading(fig,'同一方案在三个数据集上都能超过哪些对照',
       'E006     /     P22       ·       192 行一次原答       ·       样本复用，按原始点估计筛查')
    x=np.arange(len(PANEL))
    y=np.arange(len(CONTROLS))
    scale=np.array([[int(v) for v in selection[a]['mask']] for a in PANEL]).T
    require(all(scale[:,i].sum()==int(selection[a]['wins']) for i,a in enumerate(PANEL)),'mask count')
    for i in y:
        for j in x:
            v=scale[i,j]
            ax.add_patch(plt.Rectangle((j-.48,i-.456),.96,.912,facecolor=st.TEAL if v else st.LIGHT,ec='none'))
            if not v:
                ax.plot(j,i,marker='x',ls='',color=st.ORANGE,mew=1.3,ms=5)
    ax.set_xlim(-.5,len(PANEL)-.5)
    ax.set_yticks(y,CONTROLS)
    ax.set_xticks(x,[a.split('__')[-1].split('_')[0] if i!=8 else 'P3' for i,a in enumerate(PANEL)],
                  rotation=36,ha='left',fontsize=9.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=5)
    for j in x:
        ax.text(j,23.99,str(scale[:,j].sum()),ha='center',va='center',color=st.INK,weight='bold',fontsize=10)
    ax.text(-.64,23.99,'胜出对照数',ha='right',va='center',color=st.MUTE,fontsize=9.5)
    p=[int(counts[a]['distinct_joint']) for a in CONTROLS]
    bx.barh(y,p,color=[st.INDIGO if i<12 else st.BLUE for i in y],height=.62)
    bx.set_xticks([0,2000,4000,6000])
    bx.tick_params(axis='x',labelsize=9,length=0)
    bx.set_xlim(0,max(p)*1.16)
    bx.xaxis.tick_top()
    bx.xaxis.grid()
    bx.set_axisbelow(True)
    bx.set_yticks([])
    bx.set_title('三库均胜该对照的不同分数序列数',pad=12,fontsize=11)
    for i,v in enumerate(p):
        bx.text(v+max(p)*.024,i,f'{v:,}',ha='left',va='center',color=st.MUTE,fontsize=9)
    for axis in (ax,bx):
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.axhline(11.5,c=st.INK,lw=1.2)
        axis.set_ylim(23.52,-.52)
    fig.text(.036,.031,'绿色表示三库同一规则全部通过，叉号表示至少一库未过。横线以上为原 12 项，以下为新增 12 项。右图在全部 33,184 组不同回答中计数。',c=st.MUTE)
    return fig


def frontier():
    q=[combined(G/d,'quality') for d in ('VisA','MVTec','KSDD2')]
    candidates=combined(G,'comparison')
    require(len(candidates)==37398 and all([r['arm'] for r in t]==[r['arm'] for r in candidates] for t in q),'alignment')
    passing=[]
    for i,t in enumerate(candidates):
        if int(t['first'])!=i or t['family']=='reference':
            continue
        if all(float(x[i]['expanded_micro'])>0 and float(x[i]['expanded_auroc'])>=-1.e-14 for x in q[:2]) and (
                '0' not in q[-1][i]['mask']):
            passing.append((-int(float(q[0][i]['expanded_fp'])),-int(float(q[1][i]['expanded_fp']))))
    fig,(ax,bx)=plt.subplots(1,2,figsize=(14.6,6.7),gridspec_kw={'width_ratios':[1.14,1.]})
    fig.subplots_adjust(left=.077,right=.965,top=.754,bottom=.18,wspace=.24)
    st.heading(fig,'只剩误报数未过线时，两库要各少报几张',
        'E006     /     P22       ·       先满足 24 个对照的检出与排序要求，再检查校准误报')
    cnt=Counter(passing)
    xx,yy=zip(*cnt)
    ax.set_xlim(min(xx)-1,max(xx)+1)
    ax.set_ylim(min(yy)-1,max(yy)+1)
    ax.scatter(xx,yy,s=[14+32*np.log10(v) for v in cnt.values()],color=st.INDIGO,alpha=.64,edgecolor='white',lw=.35)
    ax.axhline(0,c=st.MUTE,lw=1)
    ax.axvline(0,c=st.MUTE,lw=1)
    ax.fill_between([min(xx)-1,0],min(yy)-1,0,color=st.SEA,zorder=-2)
    ax.set_title(f'还满足其余五项条件的 {len(passing):,} 组回答',loc='left',fontsize=12)
    ax.set_xlabel('VisA 误报数 − 40')
    ax.set_ylabel('MVTec 误报数 − 12')
    ax.set_axisbelow(True)
    ax.grid(alpha=.6)
    base=sorted(set((int(v['extra_VisA']),int(v['extra_MVTec'])) for v in combined(G,'frontier')
                    if v['group']=='expanded'))
    require(base==[(0,3),(2,2),(3,1),(5,0)],'unexpected frontier')
    swept=sorted(set((int(v['VisA_extra_fp']),int(v['MVTec_extra_fp'])) for v in csv_rows(C/'fp_frontier.csv')
                      if v['require_strict_micro_ap']=='1'))
    require(swept==[(0,7),(5,6),(6,5)],'continuous frontier')
    bx.set_xlim(-.5,6.5)
    bx.set_ylim(-.55,7.7)
    for label,points,color in [('全部有限配置',base,st.TEAL),('P13 连续门限',swept,st.ORANGE)]:
        xx,yy=zip(*points)
        bx.step(xx,yy,where='post',color=color,lw=1.65,label=label)
        bx.plot(xx,yy,'o',c=color,ms=7)
        for x,y in points:
            bx.text(x+.04,y+.24,f'({x}, {y})',c=color,ha='center',fontsize=10,weight='bold')
    bx.plot(0,0,'*',ms=15,c=st.INK)
    bx.text(.24,.08,'目标',fontsize=10,c=st.INK)
    bx.set_axisbelow(True)
    bx.grid()
    bx.set_title('各库额外误报数的前沿',loc='left',fontsize=12)
    bx.legend(loc='lower right',bbox_to_anchor=(1,.2),frameon=False,fontsize=9)
    bx.set_xlabel('VisA 至少需减少的误报数')
    bx.set_ylabel('MVTec 至少需减少的误报数')
    fig.text(.042,.042,'左图每点代表一组误报差，重合越多点越大。右图把负差截为 0，列出无法同时再降低的组合。星号是既有门槛，两库仍各用原定校准规则。',c=st.MUTE)
    return fig


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--preview',action='store_true')
    ap.add_argument('--verify',action='store_true')
    opts=ap.parse_args()
    st.configure()
    st.FIGS=G/'figures'
    for fn in (frontier,transfer):
        name=fn.__name__
        print(name,st.display(fn(),name,'E006 P22 '+name,opts.verify,R/'tmp/pressure' if opts.preview else None))
