"""P45 scale census and matched background reversals."""
from argparse import ArgumentParser
import csv
from io import BytesIO
from pathlib import Path
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import plots6 as s
from plots6 import plt
from common6 import load, require, R, digest, hashfile, sha

FOLDER=Path(__file__).resolve().parent/'results'


def read(key):
    rec=load(R/'extension/upper_action/action_summary.json')
    f=FOLDER/'paired'/(key+'.csv')
    require(rec['stamp']==digest(rec['report']) and
        hashfile(f)==rec['report']['tables'][key]['sha256'],'P45 evidence')
    with f.open()as fp:
        return list(csv.DictReader(fp))


def weight():
    acts=read('actions')
    rows={x['label']:x for x in read('panels')if x['group']=='U'}
    labels=sorted((float(x['weight']),x['upper'])for x in acts if x['D']=='base' and x['beta']=='off')
    fig,(a,b)=plt.subplots(1,2,figsize=(13.8,6.2),gridspec_kw=dict(width_ratios=[1.3,1]))
    fig.subplots_adjust(left=.073,right=.957,top=.755,bottom=.215,wspace=.23)
    s.heading(fig,'关闭抑制时的权重范围，以及抑制与多样性的交互','E006     /     P45      ·      集中高风险分支 U')
    xs=np.arange(len(labels))
    y=[float(rows[key]['best_min'])/20 for _,key in labels]
    a.set_title('D0、β=0，每个 λ 的三库最低保持率峰值',loc='left',pad=14,fontsize=11)
    a.grid(axis='y')
    a.axhline(50,ls=':',color=s.ORANGE)
    a.axhline(float(rows['X_OO_8_FR']['best_min'])/20,ls='--',color=s.TEAL,lw=1.2)
    a.text(.03,56.85,'λ=8，固定抑制与秩覆盖    56.50%',color=s.TEAL,fontsize=9.2)
    a.plot(xs,y,lw=1.6,color=s.BLUE,marker='o',ms=5)
    for j,v in enumerate(y):
        if v>50:
            a.scatter([j],[v],s=37,color=s.ORANGE,zorder=4)
            a.text(j+(.2 if j==10 else -.3),v+.94,f'{v:.2f}',ha='center',color=s.ORANGE,fontsize=8.5)
    a.set_xticks(xs,[f'{k:g}'for k,_ in labels],fontsize=8.3)
    a.set_ylim(34,59)
    a.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    a.set_xlabel('λ 实测档位，按顺序等距排列',labelpad=8)
    b.set_title('λ=2、4、8 的相同条件比较',loc='left',pad=14,fontsize=11)
    vals=np.full((6,5),np.nan)
    combos=[('off','base'),('fixed','base'),('fixed','rank'),('linear','base'),('linear','rank')]
    for x in acts:
        w=float(x['weight'])
        if w not in (2,4,8):continue
        i=3*(x['D']=='res')+[2,4,8].index(w)
        j=combos.index((x['beta'],x['C']))
        if rows[x['upper']]['best_min']:
            vals[i,j]=float(rows[x['upper']]['best_min'])/20
    b.imshow(vals,cmap='BrBG',norm=TwoSlopeNorm(vcenter=50,vmin=30,vmax=58),aspect='auto')
    b.set_xticks(range(5),['关','固定原','固定秩','线性原','线性秩'],fontsize=8.7)
    b.set_yticks(range(6),[f'D{d}   λ{l}'for d in range(2)for l in (2,4,8)],fontsize=9.4)
    b.axhline(2.5,color='white',lw=3)
    for (i,j),v in np.ndenumerate(vals):
        b.text(j,i,'—' if np.isnan(v)else f'{v:.2f}',ha='center',va='center',
               color='white'if v<39 or v>54 else s.INK,fontsize=9.3)
    fig.text(.037,.089,'每种 U 在相同的 4 种低风险与分散动作、8 条风险、15 个集中度门、16,400 个风险状态中取峰值。左、右图均用百分数。',color=s.MUTE,fontsize=9.2)
    fig.text(.037,.043,'右图按 50% 分色。原与秩分别使用原覆盖值和秩变换。空格表示无完整通过位置。每个峰值可来自不同门，配对影响另见同门对照。',color=s.MUTE,fontsize=9.2)
    return fig


def matched():
    rows={(int(r['left']),int(r['right'])):r for r in read('matched')}
    pairs=[(20,22),(22,24),(102,104),(24,54),(20,72),(20,74),(74,76),(24,74),(24,25),(104,105)]
    names=['关闭到固定，原 C','原 C 到秩 C，低档 LR','原 C 到秩 C，低档 FO',
           'D0 到 D1，秩 C','关闭，λ8 到 12','关闭，λ8 到 16','关闭，λ16 到 32',
           '固定秩 λ8 到关闭 λ16','3×3 到 5×5，低档 LR','3×3 到 5×5，低档 FO']
    fig,(a,b)=plt.subplots(1,2,figsize=(13.6,6.8),sharey=True,gridspec_kw=dict(width_ratios=[1.4,1]))
    fig.subplots_adjust(left=.226,right=.955,top=.786,bottom=.192,wspace=.17)
    s.heading(fig,'同一个门换动作，三库最低保持率的变化随低风险分支反转','E006     /     P45      ·      仅比较两侧都完整通过的位置')
    a.set_title('下降、持平与上升的占比，右列为配对数',loc='left',pad=12,fontsize=11.3)
    b.set_title('配对差的中位数，单位为百分点',loc='left',pad=12,fontsize=11.3)
    for i,k in enumerate(pairs):
        r=rows[k]
        n=int(r['spare_iso_omit_both'])
        down,up=[int(r['minimum_'+v])for v in ('down','up')]
        left=0
        for num,col in zip([down,n-down-up,up],[s.ORANGE,s.GRIDLINE,s.TEAL]):
            a.barh(i,num/n*100,left=left,color=col,height=.54)
            left+=num/n*100
        a.text(122,i,f'{n:,}',ha='right',va='center',fontsize=9)
        delta=float(r['minimum_median_delta'])/20
        b.barh(i,delta,color=s.TEAL if delta>0 else s.ORANGE,height=.49)
        b.text(delta+(.45 if delta>=0 else -.45),i,f'{delta:+.2f}',ha='left' if delta>=0 else 'right',
               va='center',fontsize=9)
    for ax in (a,b):
        ax.grid(axis='x')
        ax.set_yticks(range(len(pairs)),names,fontsize=9.5)
        ax.set_ylim(len(pairs)-.4,-.65)
        for y in (3.5,7.5):
            ax.axhline(y,color=s.GRIDLINE,lw=.95)
    a.set_xlim(0,124)
    a.set_xticks([0,25,50,75,100])
    a.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    b.set_xlim(-11,8)
    b.axvline(0,c=s.MUTE,lw=.75)
    fig.text(.038,.083,'橙色为下降，灰色为持平，绿色为上升。按原位匹配风险、两道门与未改动作。每次配对重抽均重做正常校准。',fontsize=9,color=s.MUTE)
    fig.text(.038,.04,'低档 LR 使用线性抑制和秩覆盖，FO 使用固定抑制和原覆盖。每条配对的单侧通过数和各指标变化见 matched.csv。',fontsize=9,color=s.MUTE)
    return fig


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    out=R/'tmp/p45-action-charts' if args.preview else FOLDER
    out.mkdir(parents=True,exist_ok=True)
    s.configure()
    for key,fn in (('weight',weight),('matched',matched)):
        fig=fn()
        f=out/(key+'.svg')
        buf=BytesIO()
        fig.savefig(buf,format='svg',metadata={'Date':None,'Creator':'VTC Research / E006'})
        raw=buf.getvalue()
        if args.verify or f.exists():
            require(f.read_bytes()==raw,'P45 plot changed')
        else:
            with f.open('xb')as fp: fp.write(raw)
        if args.preview:fig.savefig(f.with_suffix('.png'),dpi=116)
        print(key,sha(raw),flush=True)
        plt.close(fig)
