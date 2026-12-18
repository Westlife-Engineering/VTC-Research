"""P20b. Hold the codebook fixed, map both directions and show matched veto counts."""
from pathlib import Path
import argparse

import plots6 as st
from plots6 import R,plt,csv_rows,require,np,Line2D
from matplotlib.colors import LinearSegmentedColormap

OUT=Path(__file__).resolve().parent/'results'
DS=('VisA','MVTec','KSDD2')
LINES=(('top','只改最高档',st.BLUE),('lower','只改其余三档',st.ORANGE),
       ('cap','最高档降至 2',st.TEAL),('matched','按参考降档数匹配',st.PURPLE))
CMAP=LinearSegmentedColormap.from_list('delta',['#a04121','#f2c5a5','#f8f7f5','#95d4c8','#00665f'])
G=['−2²⁰','−4','−1','−¼','0','¼','1','4','2²⁰']


def plot(rows,signal,k,heat):
    fig,axs=plt.subplots(2,3,figsize=(15.9,8.7))
    fig.subplots_adjust(left=.064,right=.975,top=.778,bottom=.174,wspace=.235,hspace=.41)
    name='均值' if signal=='mean' else signal
    label='AP' if k=='ap' else '误报数'
    unit='百分点' if k=='ap' else '张'
    st.heading(fig,name+'风险信号   /   '+('改变降档门限后的' if heat else '干预不同档位后的')+label+'变化',
          'E006   /   P20b     ·     相对各自四档基准     ·     '+('高档降至 2 与未降档相比' if heat else '最高档降至 2 与匹配对照取 g = 0'))
    if not heat:
        fig.legend(handles=[Line2D([],[],color=c,lw=2,label=n) for _,n,c in LINES],
          ncol=4,frameon=False,loc='center',bbox_to_anchor=(.5,.838))
    else:
        fig.text(.065,.843,'纵轴 g 越大，一致性要求越低。横轴 t 与纵轴 g 按采样档位等距显示。每库两张图共用同一色标。',color=st.MUTE)
    for j,d in enumerate(DS):
        part=[r for r in rows if r['dataset']==d and r['signal']==signal]
        require(len(part)==2*33*21,'incomplete tier sweep')
        lookup={(r['mode'],r['rule'],float(r['threshold']),float(r['gap'] or '0')):
                         float(r['d_'+k])*(100 if k=='ap' else 1) for r in part}
        ts=sorted(set(key[2] for key in lookup))
        gaps=sorted(set(key[3] for key in lookup))
        ticks=[0,3,7,11,15,19,23,27,30,32]
        require(len(ts)==33 and len(gaps)==len(G),'grid mismatch')
        limit=max(abs(val) for key,val in lookup.items() if key[1]=='cap')
        for i,m in enumerate(('U4','Min4')):
            ax=axs[i,j]
            ax.set_title(d+'   /   '+m,fontsize=12,pad=7)
            if heat:
                vals=np.asarray([[lookup[m,'cap',t,g] for t in ts] for g in gaps])
                h=ax.pcolormesh(np.arange(34)-.5,np.arange(10)-.5,vals,cmap=CMAP,vmin=-limit,
                     vmax=limit,edgecolors='white',lw=.11)
                ax.set_yticks(range(9),G,fontsize=8)
                if not j:
                    ax.set_ylabel('一致性余量 g')
            else:
                ax.axvspan(11,25,color=st.LIGHT)
                ax.axhline(0,color=st.MUTE,lw=.65)
                for rule,_,color in LINES:
                    ax.plot(range(33),[lookup[m,rule,t,0.] for t in ts],color=color,lw=1.6,
                            marker='o',ms=2.5)
                ax.grid(axis='y')
                ax.set_xlim(-.5,32.5)
                if not j:
                    ax.set_ylabel(label+'变化，'+unit)
            ax.set_xticks(ticks,[f'{ts[v]:g}' for v in ticks],rotation=31,fontsize=8)
        if heat:
            box=axs[1,j].get_position()
            ca=fig.add_axes([box.x0+.025,.095,box.width-.05,.011])
            fig.colorbar(h,cax=ca,orientation='horizontal',ticks=[-limit,0.,limit],format='%.2f')
            ca.tick_params(labelsize=8)
    note=('绿色为增加，橙色为减少。'+label+'的变化按'+unit+'计。' if heat else
          '横轴为风险门限 t，按 33 个采样值等距显示。底色标出 1 到 3 的 15 档。各图纵轴独立。')
    fig.text(.064,.04,note+' 每个点均使用自己的正常校准阈值。',color=st.MUTE)
    return fig


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--preview',action='store_true')
    a=parser.parse_args()
    rows=csv_rows(OUT/'curves.csv')
    require(len(rows)==8514,'results')
    st.configure()
    st.FIGS=OUT/'figures'
    for s in ('MS1339','mean'):
        for k in ('ap','fp'):
            for heat in (False,True):
                tag=('gap_' if heat else 'level_')+s+'_'+k
                print(tag,st.display(plot(rows,s,k,heat),tag,'E006 P20b '+tag,a.verify,
                                      R/'tmp/top_tier' if a.preview else None),flush=True)
