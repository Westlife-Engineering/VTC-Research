"""The same 500 contexts for each 3-weight assignment. All table reads are authenticated."""
from argparse import ArgumentParser
from io import BytesIO
from itertools import product
from pathlib import Path
import csv
import numpy as np
from common6 import R,load,hashfile,sha,require
import plots6 as style
from plots6 import plt

OUT=Path(__file__).resolve().parent/'results'
CERT=R/'extension/lambda_background/statistics/accepted.json'
PREVIEW=R/'tmp/lb_chart'


def fetch(name):
    require(hashfile(CERT)=='c3efc61d45c50c1f03dea1f235a7b7fc6fd0a359ba33e6129b43ba3839d5d681','input')
    receipt=load(CERT)['tables']
    path=OUT/'statistics'/(name+'.csv')
    require(hashfile(path)==receipt[path.name]['sha256'],'input CSV')
    with path.open() as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==receipt[path.name]['rows'],'table rows')
    return rows


def draw():
    style.configure()
    src=fetch('overview_summary')
    data={r['key']:r for r in src if r['group']=='lambda_pattern'}
    bg=fetch('main_summary')
    pairs=[next(v for v in bg if v['reference']==r and v['cell']==v['background']=='all')
           for r in ('228','288','all_B')]
    require(len(data)==27 and all(int(x['cases'])==500 for x in data.values()),'27 cells')
    fig=plt.figure(figsize=(13.1,10.2))
    fig.text(.074,.94,'All seven complete passes use weights 2 / 4 / 8',fontsize=18,
        color=style.INK,fontweight='bold')
    fig.text(.075,.904,'Each position covers 4 concentration cuts and 125 suppression combinations. All three datasets share one policy.',
        color=style.MUTE,fontsize=11)
    levels='248'
    for j,(key,title,cmap)in enumerate([('raw','Original passes per 500','Blues'),
        ('full','Passes after all checks per 500','Purples'),
        ('max_min_wins24','Best retention on the weakest dataset (%)','BuGn')]):
        ax=fig.add_axes([.10,.705-.215*j,.83,.127])
        matrix=np.array([float(data[l+u+b][key]) for u,l,b in product(levels,repeat=3)]).reshape(3,9)
        if j==2:
            matrix/=20
        ax.set_title(title,loc='left',fontweight='bold',fontsize=11.5,pad=7)
        ax.imshow(matrix,cmap=cmap,aspect='auto',vmin=0,vmax=matrix.max())
        ax.set_yticks(range(3),list(levels))
        ax.set_ylabel('U',rotation=0,labelpad=16,va='center')
        ax.set_xticks(range(9),[l+' / '+b for l,b in product(levels,repeat=2)])
        for i,k in np.ndindex(matrix.shape):
            v=matrix[i,k]
            ax.text(k,i,str(int(v))if j!=2 else f'{v:.2f}',color='white'if v>.58*matrix.max() else style.INK,
                    ha='center',va='center',fontsize=10,fontweight='bold'if v else 'normal')
        for x in (2.5,5.5):
            ax.axvline(x,color='white',lw=3)
        ax.grid(False)
        if j==2:
            ax.set_xlabel('Low-risk L / diffuse high-risk B',labelpad=6)
    ax=fig.add_axes([.074,.065,.868,.122])
    ax.axis('off')
    ax.set_title('Matched comparisons for 2 / 4 / 8     ·     500 per alternative',loc='left',
                  fontweight='bold',pad=10,fontsize=11.5)
    cols=('MVTec_raw_micro_more','MVTec_rounded_micro_more','MVTec_both_improve',
            'MVTec_both_no_screw_more','joint_pass')
    label=['Alternative','More micro','At 1/8','Both + FP held','Both w/o screw','All criteria']
    pos=[.015,.226,.403,.544,.74,.923]
    for i in range(4):
        y=.88-i*.26
        if i%2==0:
            ax.axhspan(y-.10,y+.1,color=style.LIGHT,zorder=-1)
        cells=label if i==0 else [['2 / 2 / 8','2 / 8 / 8','U set to B'][i-1],*[pairs[i-1][k]for k in cols]]
        for k,(x,v) in enumerate(zip(pos,cells,strict=True)):
            ax.text(x,y,v,fontsize=9.6,ha='center'if k else 'left',va='center',color=style.INK,
                    fontweight='bold' if not i or k==5 else 'normal')
    ax.set_ylim(0,1)
    fig.text(.075,.022,'U is the weight for concentrated high risk. The last column includes VisA retention and KSDD2 AP. Retention uses 2,000 paired draws.',
             color=style.MUTE,fontsize=9)
    return fig


def save(preview,verify):
    fig=draw()
    dest=(PREVIEW if preview else OUT)/'background.svg'
    buf=BytesIO()
    fig.savefig(buf,format='svg',metadata={'Date':None,'Title':'P29d | Matched backgrounds','Creator':'VTC Research / E006'})
    data=buf.getvalue()
    if preview:
        dest.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(dest.with_suffix('.png'),dpi=125)
        dest.write_bytes(data)
    elif verify or dest.exists():
        require(dest.read_bytes()==data,'changed SVG')
    else:
        with dest.open('xb')as f:
            f.write(data)
    print(dest,sha(data))
    plt.close(fig)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--preview',action='store_true')
    args=cli.parse_args()
    save(args.preview,args.verify)
