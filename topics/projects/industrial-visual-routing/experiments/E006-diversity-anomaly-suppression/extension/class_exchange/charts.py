"""Draw paired risk and precision contrasts from P28e signed tables."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import csv
import numpy as np
from common6 import R,load,hashfile,sha,require
import plots6 as style
from plots6 import plt

OUT=Path(__file__).resolve().parent/'results'
CERT=R/'extension/class_exchange/summary/accepted.json'
PREVIEW=R/'tmp/ce_chart'
RULES=('free','target','all','same_volume')
LABELS=('Free pairing','Fixed class sequence','Within class','Class released, matched count')
COLORS=(style.INDIGO,style.GOLD,style.TEAL,style.MUTE)
RANK=('all','two','four','eight','sixteen','thirtytwo','sixtyfour','equal')
DOSES=('1/8','1/4','1/2','all')


def table():
    require(hashfile(CERT)=='980f50c833748498e7c678a2ece8764060552202332f3ef79eefc91d874d0692','P28e seal')
    cert=load(CERT)['tables']['contrast_total']
    path=OUT/'contrast_total.csv'
    require(path.stat().st_size==cert['bytes']and hashfile(path)==cert['sha256'],'signed table')
    with path.open()as f:
        rows=list(csv.DictReader(f))
    index={(r['rule'],r['rank'],r['dose']):r for r in rows if r['left']=='near'and r['right']=='far'}
    require(len(rows)==cert['rows'] and len(index)==256 and all(r['draws']=='6643'for r in rows),'contrast ledger')
    return index


def generate(q):
    style.configure()
    fig=plt.figure(figsize=(13.5,7.7))
    fig.text(.069,.94,'Does risk proximity still help after fixing the class mix?',
           fontsize=20,color=style.INK,fontweight='bold',fontfamily='DejaVu Sans')
    fig.text(.069,.899,'KSDD2   /   Test exchanges within high risk   /   13 interval midpoints × 511 paired draws per condition',
           fontsize=11,color=style.MUTE)
    axes=[fig.add_axes([.072,.55,.395,.221]),fig.add_axes([.565,.55,.393,.221]),
          fig.add_axes([.072,.16,.395,.23]),fig.add_axes([.565,.16,.393,.23])]
    for j,ax in enumerate(axes):
        top=j<2
        col='ap' if j!=3 else 'distance_gap'
        x=np.arange(4 if top else 8)
        axis=[('all'if j==0 else 'equal',d)for d in DOSES] if top else [(k,'all')for k in RANK]
        title=['A   No G score bins','B   Identical G scores only','C   All feasible pairs, varying G score bins',
               'D   Risk distance gap at the same settings'][j]
        ax.set_title(title,loc='left',pad=10,fontsize=12,fontweight='bold',fontfamily='DejaVu Sans',color=style.INK)
        ax.axhline(0,color=style.MUTE,lw=.85)
        for m,r in enumerate(RULES):
            y=np.array([float(q[r,z,d][col])for z,d in axis])*(100 if col=='ap' else 1)
            ax.plot(x,y,color=COLORS[m],marker=['o','^','s','D'][m],ms=5.8,lw=2 if m!=3 else 1.4,
                label=LABELS[m],linestyle='--' if m==3 else '-',markerfacecolor='white'if m==3 else COLORS[m])
        ax.set_xticks(x,('1/8','1/4','1/2','All')if top else ('None','2','4','8','16','32','64','Equal'))
        ax.set_xlabel('Fraction of feasible pairs'if top else 'Number of G score bins',color=style.MUTE)
        ax.set_ylabel('AP, near − far (pp)' if col=='ap'else 'Mean distance, far − near',color=style.MUTE)
        if col=='ap':
            ax.set_ylim(-.85,3.45 if j!=1 else 2.04)
        else:
            ax.set_ylim(-.12,5.73)
        ax.grid(axis='y',color=style.GRIDLINE,lw=.6)
        ax.spines[['right','top']].set_visible(False)
        ax.spines[['left','bottom']].set_color(style.GRIDLINE)
        ax.tick_params(colors=style.MUTE,labelsize=9.7)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='center left',bbox_to_anchor=(.059,.85),
               ncol=4,fontsize=10.5,frameon=False,labelcolor=style.INK)
    fig.text(.072,.046,'G sends every high-risk image to U. “Equal” restricts exchanges to exact ties in G. '
             'Dose is rounded up within each block.',fontsize=10,color=style.MUTE)
    return fig


def save(preview,verify):
    fig=generate(table())
    stream=BytesIO()
    fig.savefig(stream,format='svg',metadata={'Date':None,'Title':'P28e | Conditional class exchanges',
            'Creator':'VTC Research / E006'})
    svg=stream.getvalue()
    path=(PREVIEW if preview else OUT)/'conditional.svg'
    if preview:
        PREVIEW.mkdir(exist_ok=True,parents=True)
        fig.savefig(PREVIEW/'conditional.png',dpi=130)
        path.write_bytes(svg)
    elif verify or path.exists():
        require(path.read_bytes()==svg,'figure replay')
    else:
        with path.open('xb')as fp:
            fp.write(svg)
    print(path,sha(svg),flush=True)
    plt.close(fig)


if __name__=='__main__':
    cli=ArgumentParser()
    g=cli.add_mutually_exclusive_group()
    g.add_argument('--preview',action='store_true')
    g.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    save(args.preview,args.verify)
