"""P20. All low and high width combinations; the other two screens stay visible."""
from pathlib import Path
import argparse

import plots6 as st
from plots6 import R,plt,csv_rows,require,np
from matplotlib.colors import LinearSegmentedColormap

OUT=Path(__file__).resolve().parent/'results'
DS=('VisA','MVTec','KSDD2')
W=('0','2⁻²⁰','1/16','¼','1','2','4','8','16','32','128','4096','2²⁴','平')
CMAP=LinearSegmentedColormap.from_list('delta',['#ac4830','#f5d5bc','#f7f7f5','#a1d2ce','#006963'])


def panel(rows,start):
    fig,axes=plt.subplots(3,3,figsize=(13.7,11.3))
    fig.subplots_adjust(left=.099,right=.978,top=.88,bottom=.133,wspace=.22,hspace=.31)
    st.heading(fig,'风险阈值两侧分别改变宽度，哪一侧更敏感',
        f'E006   /   P20    ·    第 {start//3+1} 组，共 4 组    ·    横轴为低风险侧，纵轴为高风险侧    ·    对角线为两侧同宽')
    for c,d in enumerate(DS):
        metric='d_origin_ap' if c==2 else 'd_origin_micro_tp'
        group=[r for r in rows if r['dataset']==d and start<=int(r['context'])<start+3]
        val=np.asarray([float(r[metric]) for r in group])*(100 if c==2 else 1)
        scale=max(1.,float(abs(val).max()))
        for i in range(3):
            ax=axes[i,c]
            part=group[i*196:(i+1)*196]
            require(len(part)==196 and all(int(r['context'])==start+i
                     and int(r['arm'][2:])==196*(start+i)+j for j,r in enumerate(part)),'plane order')
            data=val[i*196:(i+1)*196].reshape(14,14).T
            x=np.arange(15)-.5
            heat=ax.pcolormesh(x,x,data,cmap=CMAP,vmin=-scale,vmax=scale,
                           snap=True,edgecolors='#ffffff',linewidth=.09)
            ax.plot([-.5,13.5],[-.5,13.5],color=st.MUTE,lw=.66,alpha=.55,ls='--')
            for flag,color,marker,ms in [('screen',st.INK,'o',3.6),('common',st.GOLD,'D',4.7)]:
                idx=np.flatnonzero([int(float(r[flag])) for r in part])
                ax.plot(idx//14,idx%14,marker=marker,linestyle='none',ms=ms,mec='white',mew=.45,mfc=color)
            origin=int(part[0]['original'][2:])%196
            ax.scatter([origin//14],[origin%14],marker='s',s=80,lw=1.5,ec=st.PURPLE,fc='none',zorder=5)
            ax.set_xticks(range(14),W,rotation=42,fontsize=8)
            ax.set_yticks(range(14),W if not c else ['']*14,fontsize=8)
            if not c:
                r=part[0]
                ax.set_ylabel(f"{r['signal']}    t={r['threshold']}\nc={r['c']}",labelpad=7)
            if not i:
                ax.set_title(d+'   /   '+('AP 变化，百分点' if c==2 else '微小检出变化，张'),pad=9,fontsize=12)
        rect=axes[-1,c].get_position()
        z=fig.add_axes([rect.x0+.022,.076,rect.width-.044,.011])
        fig.colorbar(heat,cax=z,orientation='horizontal',ticks=[-scale,0,scale],format='%.1f')
        z.tick_params(labelsize=8)
    fig.text(.042,.021,'相对紫框原始宽度的变化，橙降绿升，每列独立色标。深点通过该库全部 12 个对照，金菱形三库同时通过。0 为硬切换，平为恒定中点。',c=st.MUTE)
    return fig


def make(args):
    st.configure()
    st.FIGS=OUT/'figures'
    data=csv_rows(OUT/'curves.csv')
    screen={r['arm']:r['common'] for r in csv_rows(OUT/'common.csv')}
    require(len(data)==7056 and len(screen)==2352,'full curves')
    for r in data:
        r['common']=screen[r['arm']]
    for i in range(4):
        print(st.display(panel(data,i*3),'width'+str(i+1),'E006 P20 width plane '+str(i+1),
              args.verify,R/'tmp/split_width' if args.preview else None),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    p.add_argument('--preview',action='store_true')
    make(p.parse_args())
