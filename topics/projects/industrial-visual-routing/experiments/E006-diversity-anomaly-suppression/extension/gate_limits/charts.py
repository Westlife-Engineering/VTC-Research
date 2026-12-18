"""P23: count the full grid and render exact right-closed threshold paths."""
import argparse
from collections import Counter
from pathlib import Path
import plots6 as st
from plots6 import R,plt,np,csv_rows,require,hashfile,Line2D,Patch
from common6 import load,run_dir

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
ROOT=R/'extension/gate_limits'
SIG=('P4','MS0740','MS0165','MS0924','mean4')


def table(k):
    rows=csv_rows(OUT/'grid'/(k+'.csv'))
    require(len(rows)==8864,'P23 portfolio')
    return rows


def index():
    records=csv_rows(HERE.parent/'grid.csv')
    names={v['arm']:v for v in records if v['role']=='factorial'}
    require(len(names)==90,'factor levels')
    return names


def matrix():
    src=index()
    data=[r for k in SIG for r in table(k) if r['group']=='grid' and int(r['expanded_states'])]
    left=[n for n in src if any(n==r['low'] for r in data)]
    right=[n for n in src if any(n==r['high'] for r in data)]
    hits=Counter((r['low'],r['high']) for r in data)
    require(len(left)==6 and len(right)==20 and len(hits)==59 and sum(hits.values())==157,'P23 grid summary')
    def desc(k):
        r=src[k]
        d={'res':'残差','base':'原始'}[r['d']]
        a={'base':'原始','mid':'中层'}[r['a']]
        b={'off':'关','linear':'线性','fixed':'固定'}[r['b']]
        c={'base':'原','rank':'秩'}[r['c']] if b!='关' else ''
        return f"{d} / {a} / {int(float(r['lam']))} / {b}{c}"
    fig,ax=plt.subplots(figsize=(12,7.1))
    fig.subplots_adjust(left=.192,right=.895,top=.756,bottom=.369)
    st.heading(fig,'低风险端点集中在残差多样性与 λ = 2',
        'E006    /    P23       ·       五项格 8,010 个有向对 × 5 种视觉信号       ·       24 项压缩对照')
    fig.text(.032,.818,'格内数字为能找到共同通过区间的信号数。行是低风险端点，列是高风险端点。仅列有通过记录的行和列。',color=st.MUTE)
    counts=np.array([[hits[a,b] for b in right] for a in left])
    colors=['#eff3f6','#cde6e3','#91cfc4','#4eaaa5','#147b7b','#12465b']
    for i,a in enumerate(left):
        for j,b in enumerate(right):
            value=counts[i,j]
            ax.add_patch(plt.Rectangle((j-.476,i-.466),.952,.932,facecolor=colors[value],
              edgecolor=st.GOLD if a==b else 'none',linewidth=.95))
            if value:
                ax.text(j,i,str(value),ha='center',va='center',color='white' if value>=3 else st.INK,weight='bold')
        ax.text(len(right)-.11,i,str(counts[i].sum()),va='center',color=st.TEAL,weight='bold')
    ax.text(len(right)-.11,-.89,'小计',ha='left',color=st.TEAL)
    ax.set_xlim(-.5,len(right)+.92)
    ax.set_ylim(len(left)-.5,-.5)
    ax.set_yticks(np.arange(len(left)),[desc(k) for k in left],fontsize=10)
    ax.set_xticks(np.arange(len(right)),[desc(k) for k in right],rotation=64,ha='right',fontsize=9.1)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.tick_params(length=0,pad=7)
    fig.text(.032,.060,'标签依次为 D / A / λ / 抑制与覆盖。固定为 β = 0.1，线性为终值 0.2，原与秩分别指原始与残差秩覆盖。空格表示 5 种信号均未通过。',color=st.MUTE)
    return fig


def curve(signal,arm):
    records=table(signal)
    j=next(i for i,v in enumerate(records) if v['arm']==arm)
    pivots=sorted((ROOT/'screen'/signal).glob('*/accepted.json'))
    p=next(p for p in pivots if load(p)['first']<=j<=load(p)['last'])
    slice_info=load(p)
    h=slice_info['first']
    joint=p.parent/'joint.npy'
    require(hashfile(joint)==slice_info['files']['joint'],'comparison receipt')
    colors=np.load(joint,mmap_mode='r')[j-h]
    z=np.load(ROOT/'screen'/signal/'right.npy')
    root=run_dir('switch-limits-'+signal)
    path=root/'pieces'/f'{h:05d}'
    meta=load(path/'accepted.json')
    out={}
    for d in ('VisA','MVTec','KSDD2'):
        grid=np.load(root/(d+'.npy'))
        ix=np.searchsorted(grid,z)
        for k,fields in [('counts',('micro','fp','tp')),('rank',('auroc','ap','iso'))]:
            x=d+'-'+k+'.npy'
            require(hashfile(path/x)==meta['files'][x],'native file')
            v=np.load(path/x,mmap_mode='r')[j-h,ix]
            for n,label in enumerate(fields):
                out[d+'_'+label]=v[:,n]
    out['wins']=np.array([int(v).bit_count() for v in colors])
    return z,out


PATHS=(('MS0165','CT4060',4.,(-1.,8.)),('mean4','CT4152',1.2,(-.75,3.35)))
FIELDS=('VisA_micro','VisA_fp','MVTec_micro','MVTec_fp','KSDD2_ap','wins')


def paths():
    limits=(299,40,79,12,52.41587006506533,24)
    names=('VisA  微小检出','VisA  正常误报','MVTec  微小检出','MVTec  正常误报','KSDD2  AP（%）','共同超过的对照数')
    fig,ax=plt.subplots(6,2,figsize=(13,10.6),sharex='col')
    fig.subplots_adjust(left=.154,right=.973,bottom=.111,top=.824,hspace=.246,wspace=.166)
    st.heading(fig,'同一对端点，改变切换门限的收益和代价',
        'E006    /    P23       ·       每个状态重做正常校准       ·       三库共用同一个实数门限')
    for j,(signal,k,t,xlim) in enumerate(PATHS):
        z,r=curve(signal,k)
        a,b=np.searchsorted(z,xlim)
        a=max(0,a-1)
        cut=slice(a,b+1)
        periods=[row for row in csv_rows(OUT/'grid'/('intervals_'+signal+'.csv'))
                 if row['panel']=='expanded' and row['arm']==k]
        for i,metric in enumerate(FIELDS):
            panel=ax[i,j]
            y=r[metric].astype(float)*(100 if metric.endswith('_ap') else 1.)
            line=st.INDIGO if i<5 else st.TEAL
            for row in periods:
                panel.axvspan(float(row['left']),float(row['right']),facecolor='#cbece4',zorder=0)
            panel.axhline(limits[i],color=st.ORANGE,ls='--',lw=1.,zorder=1)
            panel.axvline(t,color=st.MUTE,lw=.85,ls=':')
            panel.step(z[cut],y[cut],where='pre',lw=1.05,color=line)
            value=y[np.searchsorted(z,t)]
            panel.plot([t],[value],'o',color=line,markeredgecolor='white',markeredgewidth=.8,ms=6,zorder=5)
            panel.set_xlim(xlim)
            panel.margins(y=.166)
            panel.yaxis.set_major_locator(st.ticker.MaxNLocator(nbins=3,integer=True))
            if i==5:
                panel.set_yticks([0,12,24])
                panel.set_ylim(-1.,27.)
            panel.grid(axis='y',lw=.55,color=st.GRIDLINE)
            for sp in ('right','top'):panel.spines[sp].set_visible(False)
            panel.tick_params(labelsize=9)
            if not j:
                panel.set_ylabel(names[i],rotation=0,ha='right',va='center',color=st.MUTE,labelpad=16)
            if not i:
                panel.set_title(('CT4060   ·   MS0165   ·   只切换 λ，标记 t = 4',
                    'CT4152   ·   四信号均值   ·   切换 λ 与覆盖，标记 t = 1.2')[j],pad=12,fontsize=11.7)
        ax[-1,j].set_xlabel('视觉风险门限 t')
    fig.legend(handles=[Patch(fc='#cbece4',label='三库全部通过'),Line2D([],[],ls='--',c=st.ORANGE,label='对应限制'),
                 Line2D([],[],c=st.INDIGO,label='区间右端计入本段')],fontsize=10,
             frameon=False,ncol=3,loc='upper right',bbox_to_anchor=(.982,.914))
    fig.text(.032,.029,'仅放大部分横轴。微小检出和 AP 要严格高于限制，误报不得超过限制。底行还要求 VisA 与 MVTec 的宏 AUROC 均不降低。',color=st.MUTE)
    return fig


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--preview',action='store_true')
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    st.configure()
    st.FIGS=OUT/'figures'
    for fn in (matrix,paths):
        print(st.display(fn(),fn.__name__,'E006 P23 '+fn.__name__,args.verify,
              R/'tmp/gate_limits' if args.preview else None))
