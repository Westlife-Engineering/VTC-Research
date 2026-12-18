"""P29b exact threshold steps with paired reference success rates and simpler controls."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import csv
import numpy as np
from common6 import R,load,hashfile,sha,require
import plots6 as style
from plots6 import plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.lines import Line2D

OUT=Path(__file__).resolve().parent/'results'
CERT=R/'extension/lambda_levels/paired/accepted.json'
PREVIEW=R/'tmp/ll_chart'
CODES=('CP30','CP31','CP34','CP35')
SETS=('VisA','MVTec','KSDD2')
PAL=(style.INDIGO,style.TEAL,style.GOLD)


def read(k):
    require(hashfile(CERT)=='2696e5da4332a2f0d59466517150e51c95ac0de289c8584b7cca8a0d460dc00a','P29b receipt')
    path=OUT/'paired'/(k+'.csv')
    entry=load(CERT)['tables'][k+'.csv']
    require(hashfile(path)==entry['sha256'] and path.stat().st_size==entry['bytes'],'CSV identity')
    with path.open()as stream:
        rows=list(csv.DictReader(stream))
    require(len(rows)==entry['rows'],'rows')
    return rows


def generate():
    style.configure()
    data=read('overview')
    policies=read('policies')
    fixed=next(v for v in policies if v['pattern']=='288')
    fig=plt.figure(figsize=(13,8.05))
    fig.text(.078,.938,'Three weight levels improve the weakest dataset',fontsize=19,fontweight='bold',color=style.INK)
    fig.text(.078,.893,'Paired draws beating all 24 controls  (%)     /     2,000 refits per threshold     /     Risk gate MS0297 ≥ 1.32',
             fontsize=11,color=style.MUTE)
    for j,code in enumerate(CODES):
        ax=fig.add_axes([.08+.47*(j%2),.533-.356*(j//2),.387,.224])
        rows=[r for r in data if r['cell']=='H05-'+code and r['scope']=='inside']
        pos=np.array([float(r['left'])for r in rows]+[float(rows[-1]['right'])])
        center=next(float(r['t'])for r in rows if int(r['center']))
        require((np.diff(pos)>0).all()and all(int(r['full'])for r in rows),'continuous cells')
        ax.set_title(f"{code}    /    {len(rows)} states",loc='left',color=style.INK,fontweight='bold',fontsize=12,pad=9)
        ax.axvline(center,ls=':',lw=1.4,color=style.MUTE)
        for d,c in zip(SETS,PAL,strict=True):
            key=d+'_best24'
            a=np.array([int(z[key])for z in rows])/20
            ax.stairs(a,pos,color=c,lw=1.9,baseline=None)
            ax.axhline(int(fixed[key])/20,color=c,lw=1.25,ls='--',alpha=.84)
        ax.set(xlim=(pos[0],pos[-1]),ylim=(10,90),yticks=[20,40,60,80])
        ax.set_xticks(np.linspace(pos[0],pos[-1],4))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.5f'))
        ax.set_ylabel('Success (%)')
        ax.grid(axis='y',alpha=.22)
    legend=[Line2D([0],[0],color=c,lw=2,label=d)for d,c in zip(SETS,PAL,strict=True)]
    legend.extend([Line2D([0],[0],color=style.INK,lw=1.4,ls=ls,label=v)for ls,v in
                  [('-','λ = 2 / 4 / 8'),('--','λ = 2 / 8 / 8'),(':','Midpoint')]])
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.505,.058),ncol=6,frameon=False,
               fontsize=10,handlelength=2.5,columnspacing=2.3)
    fig.text(.08,.028,'Horizontal axis shows concentration thresholds. The three weights apply to low risk, concentrated high risk and diffuse high risk.',
             fontsize=9.5,color=style.MUTE)
    return fig


def save(preview,verify):
    fig=generate()
    buf=BytesIO()
    fig.savefig(buf,format='svg',metadata={'Date':None,'Title':'P29b | Weight levels','Creator':'VTC Research / E006'})
    svg=buf.getvalue()
    dest=(PREVIEW if preview else OUT)/'levels.svg'
    if preview:
        PREVIEW.mkdir(exist_ok=True,parents=True)
        fig.savefig(PREVIEW/'levels.png',dpi=125)
        dest.write_bytes(svg)
    elif verify or dest.exists():
        require(dest.read_bytes()==svg,'figure mismatch')
    else:
        with dest.open('xb')as stream:
            stream.write(svg)
    print(dest,sha(svg))
    plt.close(fig)


if __name__=='__main__':
    arg=ArgumentParser()
    arg.add_argument('--preview',action='store_true')
    arg.add_argument('--verify',action='store_true')
    args=arg.parse_args()
    save(args.preview,args.verify)
