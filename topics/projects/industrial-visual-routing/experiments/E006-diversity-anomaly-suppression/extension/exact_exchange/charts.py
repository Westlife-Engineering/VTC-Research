"""Conditional response of the 150 expanded lambda directions to a single exchange."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import csv
import numpy as np
from common6 import R,load,hashfile,sha,require
import plots6 as style
from plots6 import plt

OUT=Path(__file__).resolve().parent/'results'
CERT=R/'extension/exact_exchange/tables.json'
PREVIEW=R/'tmp/ee_chart'
LEVELS=('1','2','4','8','exact')
LABELS=('No split','2 bins','4 bins','8 bins','Exact tie')


def read(k):
    require(hashfile(CERT)=='63fcfa854e11f524dc3084903cfd3da04e5f501d8ad0ecc37d97932e2e76f52b','P21f receipts')
    path=OUT/(k+'.csv')
    entry=load(CERT)['csv'][k+'.csv']
    require(hashfile(path)==entry['sha256'] and path.stat().st_size==entry['bytes'],'CSV signature')
    with path.open()as stream:
        rows=list(csv.DictReader(stream))
    require(len(rows)==entry['rows'],'rows')
    return rows


def generate():
    style.configure()
    data=read('groups')
    focus=read('exchanges/scale/exact/part_00')
    grid={(r['matching'],r['truth']):r for r in data if r['group']=='scale'and r['condition']=='joint'}
    fig=plt.figure(figsize=(13,7.8))
    fig.text(.071,.94,'One pair can change which scales pass',fontsize=20,fontweight='bold',color=style.INK)
    fig.text(.071,.896,'KSDD2    /    150 expanded weight switches    /    Swap one high and one low image of the same class',
             fontsize=11,color=style.MUTE)
    for j,(label,title,color)in enumerate(zip(('normal','other'),('Normal images','Other anomalies'),
                                          (style.INDIGO,style.TEAL),strict=True)):
        ax=fig.add_axes([.075+.49*j,.57,.39,.222])
        ax.set_title(title,loc='left',fontsize=13,fontweight='bold',color=style.INK,pad=11)
        ax.axhline(21,lw=1,ls='--',color=style.GOLD)
        for i,level in enumerate(LEVELS):
            r=grid[level,label]
            lo,m,hi=map(float,(r['minimum'],r['mean'],r['maximum']))
            ax.vlines(i,lo,hi,color=color,lw=2.5)
            ax.scatter(i,m,color=color,s=34,zorder=3)
        ax.set_xticks(range(5),[f"{t}\n{int(grid[k,label]['exchanges']):,} pairs"for t,k in zip(LABELS,LEVELS)])
        ax.set(xlim=(-.45,4.45),ylim=(0,36),yticks=[0,10,21,30])
        ax.set_ylabel('Passing directions')
        ax.grid(axis='y',alpha=.22)
    ax=fig.add_axes([.075,.153,.882,.235])
    ax.set_title('All 26 exchanges of other anomalies with identical AP192 scores',loc='left',fontsize=13,
                 fontweight='bold',color=style.INK,pad=10)
    rows=sorted((r for r in focus if r['truth']=='other'),key=lambda r:int(r['joint']))
    x=np.arange(len(rows))
    y=np.asarray([int(r['joint']) for r in rows])
    require(len(rows)==26 and y.min()==2 and y.max()==28,'exact conditional support')
    ax.axhline(21,lw=1,ls='--',color=style.GOLD)
    ax.vlines(x,21,y,color=style.TEAL,lw=2.1)
    ax.scatter(x,y,color=style.TEAL,s=28)
    ax.set_xticks(x,[r['original_high']+'\n'+r['original_low']for r in rows],fontsize=8)
    ax.set(xlim=(-.7,len(rows)-.3),ylim=(0,31),yticks=[0,10,21,30])
    ax.set_ylabel('Passing directions')
    ax.grid(axis='y',alpha=.22)
    fig.text(.075,.052,'Top panels show means and full ranges. Dashed line marks the original 21. Bottom labels give high and low image indices.',
             fontsize=10,color=style.MUTE)
    return fig


def save(preview,verify):
    fig=generate()
    buf=BytesIO()
    fig.savefig(buf,format='svg',metadata={'Date':None,'Title':'P21f | Matched exchanges','Creator':'VTC Research / E006'})
    svg=buf.getvalue()
    dest=(PREVIEW if preview else OUT)/'exchange.svg'
    if preview:
        PREVIEW.mkdir(exist_ok=True,parents=True)
        fig.savefig(PREVIEW/'exchange.png',dpi=125)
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
