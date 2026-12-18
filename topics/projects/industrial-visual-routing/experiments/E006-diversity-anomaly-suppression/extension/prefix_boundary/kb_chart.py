"""P54 displays. Show all 192 prefixes with endpoint-inclusive h bins."""
from argparse import ArgumentParser
import csv
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib.ticker import PercentFormatter
import plots6 as s
from plots6 import plt
from common6 import R,require,digest,load,hashfile,sha

ROOT=R/'extension'/'prefix_boundary'
OUT=Path(__file__).parent/'results'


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
    z=np.full((2,15,192),np.nan)
    for j,(folder,file,stem,line,key)in enumerate([
        ('paired','action_summary','over_half_deployable',14,'minimum'),
        ('comparison','common_summary','joint_majority',39,'public_min')]):
        for x in rows(folder,file,stem):
            if int(x['line'])!=line:continue
            k,h=int(x['k']),int(x['h'])
            require(np.isnan(z[j,h,k-1]),'duplicate coordinates')
            z[j,h,k-1]=int(x[key])/20
    require(z[0,4,179]==60.45 and z[1,1,40]==54.15,'highlighted peaks')
    fig,axes=plt.subplots(3,1,figsize=(14.3,11.4),gridspec_kw=dict(height_ratios=(1.25,1,1)))
    fig.subplots_adjust(left=.079,right=.893,top=.843,bottom=.121,hspace=.55)
    s.heading(fig,'比较多少步，以及相差几格时才切换？','E006     /     P54      ·      两种视觉覆盖选择')
    a=axes[0]
    for c,key,name in [(s.BLUE,'primary_peak','主对照 24 项'),(s.TEAL,'public_peak','加六个固定动作')]:
        v=np.array([int(x[key])for x in keys])/20
        a.plot(np.arange(1,193),v,lw=1.6,color=c,label=name)
        i=np.argmax(v)
        a.scatter([i+1],[v[i]],s=42,color=c,zorder=4)
        a.text(i+1,v[i]+.75,'%d 步 · %.2f%%'%(i+1,v[i]),ha='center',fontsize=9.3,color=c)
    ticks=[1,15,24,41,48,64,80,96,112,128,144,160,180,192]
    a.set_title('每个前缀在全部 36 个背景、两个方向和所有换位门中的峰值',loc='left',fontsize=11.4,pad=11)
    a.set_xlim(.5,192.5)
    a.set_ylim(49.5,63.5)
    a.set_xticks(ticks)
    a.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    a.grid(axis='y')
    a.legend(ncol=2,loc='upper left',frameon=False,fontsize=9)
    a.set_ylabel('三库最低保持率')
    for j,(a,title,k,h,hi)in enumerate(zip(axes[1:],(
             'TM0177 · 风险门 1.30     分歧 ≥ h 时用 FO，胜 24 项',
             'TM0711 · 风险门 1.205     分歧 < h 时用 FO，加六个固定动作'),(180,41),(4,1),(61,54.5))):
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
    fig.text(.075,.041,'下两图固定低档 LR、分散侧 3×3 和 CP31 门 0.435696935861624。灰色为不完整或三库最低未过半，橙圈标出峰值。两幅色标范围不同。',fontsize=9.3,color=s.MUTE)
    return fig


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--verify',action='store_true')
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    s.configure()
    fig=chart()
    dest=R/'tmp'/'p54-comparison'if a.preview else OUT
    dest.mkdir(parents=True,exist_ok=True)
    buf=BytesIO()
    fig.savefig(buf,format='svg',metadata={'Date':None,'Creator':'VTC Research / E006'})
    f=dest/'comparison.svg'
    raw=buf.getvalue()
    if a.verify or f.exists():require(f.read_bytes()==raw,'P54 identical chart')
    else:
        with f.open('xb')as fp:fp.write(raw)
    if a.preview:fig.savefig(f.with_suffix('.png'),dpi=110)
    print('P54',sha(raw))
    plt.close(fig)
