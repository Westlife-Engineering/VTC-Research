"""P20d. Plot each measured tier threshold and check signs of the actual swaps."""
import argparse
from collections import Counter
import csv
import gzip
from pathlib import Path
import plots6 as st
from plots6 import R,plt,csv_rows,require,np,Line2D
from common6 import digest,hashfile,load
from analysis6 import checked_csv

OUT=Path(__file__).resolve().parent/'results'
DS=('VisA','MVTec','KSDD2')
MODES=('answer','offset_only','offset_removed')
LINES=(('high_ap_shapley_normal','低档正常图对最高档的影响',st.TEAL),
       ('high_ap_shapley_anomaly','低档异常图对最高档的影响',st.ORANGE),
       ('high_ap_delta','最高档净变化',st.BLUE),('ap_delta','全部正图净变化',st.INK))


def direction():
    f=R/'extension/lower_trace/leave_one_out.csv.gz'
    obj=load(OUT/'receipt.json')
    require(digest(obj['spec'])==obj['stamp'] and
        obj['spec']['artifacts']['leave_one_out']['sha256']==hashfile(f) and
        obj['spec']['artifacts']['overall']['sha256']==hashfile(OUT/'overall.csv'),'P20d signatures')
    sums={}
    with gzip.open(f,'rt') as fp:
        for r in csv.DictReader(fp):
            key=r['dataset'],r['score'],float(r['threshold']),int(r['gold'])
            a=sums.setdefault(key,Counter())
            a['images']+=1
            if r['base_endpoint']!=r['lower_endpoint']:
                a['changed']+=1
                diff=float(r['lower_score'])-float(r['base_score'])
                a['increased' if diff>0 else 'decreased' if diff<0 else 'tied']+=1
            else:
                require(r['base_score']==r['lower_score'],'same response changed')
    require(len(sums)==594 and sum(a['images'] for a in sums.values())==484209,'support')
    return [dict(dataset=d,score=m,threshold=t,gold=y,**{z:a[z] for z in
                 ('images','changed','increased','decreased','tied')})
            for (d,m,t,y),a in sorted(sums.items())]


def plot(rows):
    fig,axs=plt.subplots(3,3,figsize=(15,10.6))
    fig.subplots_adjust(left=.067,right=.979,top=.813,bottom=.10,wspace=.234,hspace=.36)
    st.heading(fig,'最高档回答保持不变时，低档图怎样改变排序',
               'E006   /   P20d      ·      四信号均值，U4      ·      相对原始四档规则的 AP 变化，百分点')
    fig.legend(handles=[Line2D([],[],color=c,lw=2,label=n) for _,n,c in LINES],
               ncol=4,frameon=False,loc='center',bbox_to_anchor=(.5,.873))
    for i,(mode,label) in enumerate(zip(MODES,['原答','仅加偏移','去掉偏移'],strict=True)):
        for j,d in enumerate(DS):
            ax=axs[i,j]
            v=sorted([r for r in rows if r['scope']=='threshold' and r['dataset']==d and r['score']==mode],
                     key=lambda r:float(r['threshold']))
            t=np.array([float(r['threshold']) for r in v])
            mid=np.flatnonzero((t>=1)&(t<=3))
            require(len(t)==33 and len(mid)==15,'grid')
            ax.axvspan(mid[0]-.5,mid[-1]+.5,color='#edf4f6',zorder=-3)
            ax.axhline(0,color=st.MUTE,lw=.8)
            ax.grid(axis='y')
            for k,_,c in LINES:
                ax.plot(range(len(t)),[100*float(r[k]) for r in v],color=c,marker='o',ms=2.7,
                        lw=1.65,ls='--' if k=='ap_delta' else '-')
            if not j:
                ax.set_ylabel(label+'  /  百分点')
            if not i:
                ax.set_title(d,pad=9,fontsize=12)
            ticks=[0,3,7,11,15,19,23,27,30,32]
            ax.set_xticks(ticks,[f'{t[a]:g}' for a in ticks],rotation=28,fontsize=8)
            ax.set_xlim(-.5,32.5)
            ax.margins(y=.11)
    fig.text(.067,.027,'横轴门限 t 按实测位置等距排列，底色标出 1 至 3。纵轴独立。前两条曲线相加得到最高档净变化。',color=st.MUTE)
    return fig


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--preview',action='store_true')
    opt=ap.parse_args()
    st.configure()
    st.FIGS=OUT/'figures'
    data=direction()
    if not opt.preview:
        print(checked_csv(OUT/'direction.csv',data,opt.verify))
    print(st.display(plot(csv_rows(OUT/'overall.csv')),'ranks','E006 P20d',opt.verify,
                     R/'tmp/lower_trace' if opt.preview else None))
