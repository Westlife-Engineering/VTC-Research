"""Conditional prefix displays. Show all 192 prefixes with endpoint-inclusive h bins."""
from argparse import ArgumentParser
import sys
import csv
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib.ticker import PercentFormatter
import plots6 as s
from plots6 import plt
from common6 import R,require,digest,load,hashfile,sha

STAGE=sys.argv[1]
FOLDER={'P59':'conditional_prefix','P61':'peak_prefix'}[STAGE]
ROOT=R/'extension'/FOLDER
OUT=Path(__file__).resolve().parents[1]/FOLDER/'results'


def rows(path,receipt,stem):
    rec=load(ROOT/(receipt+'.json'))
    require(rec['stamp']==digest(rec['report']),'table identity')
    for k,t in sorted(rec['report']['tables'].items()):
        if k==stem or k.startswith(stem+'-'):
            f=OUT/path/(k+'.csv')
            require(hashfile(f)==t['sha256'],'signed source')
            with f.open()as fp:yield from csv.DictReader(fp)


def chart():
    r=list(rows('comparison','common_summary','panels'))
    keys=[k for k in r if k['family']=='risk']
    require([v['value']for v in keys]==['K%03d'%k for k in range(1,193)],'prefix order')
    allrow=next(x for x in r if x['family']=='all')
    pts=list(rows('comparison','common_summary','representatives'))
    a,b=(next(x for x in pts if x['position']==allrow[k+'_id']) for k in ('primary','public'))
    titles=[]
    for p,panel in zip((a,b),('原 24 项','加六个固定动作')):
        op='≥' if p['choose_fo']=='ge' else '<'
        titles.append(f"{p['signal']} · t={p['t']} · 低档 {p['low_id']} · u={float(p['u']):.6f}    换位 {op} h 用 FO    {panel}")
    z=np.full((2,15,192),np.nan)
    for j,(folder,file,stem,line,key)in enumerate([
        ('paired','action_summary','over_half_deployable',int(a['line']),'minimum'),
        ('comparison','common_summary','joint_majority',int(b['line']),'public_min')]):
        for x in rows(folder,file,stem):
            if int(x['line'])!=line:continue
            k,h=int(x['k']),int(x['h'])
            require(np.isnan(z[j,h,k-1]),'duplicate coordinates')
            z[j,h,k-1]=int(x[key])/20
    ks=[int(x['k'])for x in (a,b)]
    hs=[int(x['h'])for x in (a,b)]
    require(all(z[i,h,k-1]==int(allrow[tag+'_peak'])/20 for i,(k,h,tag) in
        enumerate(zip(ks,hs,('primary','public')))),'highlighted peaks')
    fig,axes=plt.subplots(3,1,figsize=(14.3,11.4),gridspec_kw=dict(height_ratios=(1.25,1,1)))
    fig.subplots_adjust(left=.079,right=.893,top=.843,bottom=.121,hspace=.55)
    s.heading(fig,'比较多少步，以及相差几格时才切换？','E006     /     '+STAGE+'      ·      不同低侧规则下的前缀分歧')
    a=axes[0]
    for c,key,name in [(s.BLUE,'primary_peak','主对照 24 项'),(s.TEAL,'public_peak','加六个固定动作')]:
        v=np.array([int(x[key])for x in keys])/20
        a.plot(np.arange(1,193),v,lw=1.6,color=c,label=name)
        i=np.argmax(v)
        a.scatter([i+1],[v[i]],s=42,color=c,zorder=4)
        y=v[i]+.85 if key=='primary_peak' else (54. if STAGE=='P61' else 48.)
        a.annotate('%d 步 · %.2f%%'%(i+1,v[i]),(i+1,v[i]),xytext=(max(11,min(i+1,181)),y),
                   ha='center',fontsize=9.3,color=c,arrowprops=None if key=='primary_peak'else
                   dict(arrowstyle='-',lw=.8,color=c,alpha=.55))
    ticks=[1,15,24,41,48,64,80,96,112,128,144,160,180,192]
    a.set_title('每个前缀在全部 36 个背景、两个方向和所有换位门中的峰值',loc='left',fontsize=11.4,pad=11)
    a.set_xlim(.5,192.5)
    a.set_ylim(52. if STAGE=='P61' else 44.0,68)
    a.set_xticks(ticks)
    a.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    a.grid(axis='y')
    a.legend(ncol=2,loc='upper right' if STAGE=='P61' else 'upper left',frameon=False,fontsize=9)
    a.set_ylabel('三库最低保持率')
    for j,(a,title,k,h,hi)in enumerate(zip(axes[1:],titles,ks,hs,(66,63))):
        a.set_title(title,loc='left',pad=11,fontsize=11.4)
        a.set_facecolor('#ecedef')
        im=a.imshow(z[j],origin='lower',aspect='auto',extent=(.5,192.5,-.5,14.5),interpolation='nearest',
            vmin=50,vmax=hi,cmap='YlGnBu'if not j else 'BuGn')
        a.scatter([k],[h],s=90,facecolors='none',edgecolors=s.ORANGE,lw=1.7)
        a.set_yticks(np.arange(0,15,2))
        a.set_ylabel('单向换位数 h')
        a.set_xticks(ticks)
        x,y,w,height=a.get_position().bounds
        cb=fig.colorbar(im,cax=fig.add_axes([x+w+.018,y,.013,height]))
        cb.ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    axes[-1].set_xlabel('比较前 k 步的两个选行集合')
    fig.text(.075,.041,'下两图固定各自峰值所在的风险、低侧和集中度设置。灰色为不完整或三库最低未过半，橙圈标出峰值。两幅色标范围不同。',fontsize=9.3,color=s.MUTE)
    return fig


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    s.configure()
    fig=chart()
    dest=R/'tmp'/(STAGE.lower()+'-comparison')if a.preview else OUT
    dest.mkdir(parents=True,exist_ok=True)
    buf=BytesIO()
    fig.savefig(buf,format='svg',metadata={'Date':None,'Creator':'VTC Research / E006'})
    f=dest/'comparison.svg'
    raw=buf.getvalue()
    if a.verify or f.exists():require(f.read_bytes()==raw,STAGE+' identical chart')
    else:
        with f.open('xb')as fp:fp.write(raw)
    if a.preview:fig.savefig(f.with_suffix('.png'),dpi=110)
    print(STAGE,sha(raw))
    plt.close(fig)
