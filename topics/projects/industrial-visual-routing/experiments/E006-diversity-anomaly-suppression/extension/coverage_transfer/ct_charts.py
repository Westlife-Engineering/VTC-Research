"""P51 exact copies of the public summaries and cross-dataset diagnostics."""
from argparse import ArgumentParser
import csv
from io import BytesIO
from pathlib import Path
from matplotlib.ticker import PercentFormatter
import numpy as np
import plots6 as s
from plots6 import plt
from common6 import load,require,R,digest,hashfile,sha,run_dir

FOLDER=Path(__file__).resolve().parent/'results'


def tables(verify,preview):
    data={}
    for stage in ('P42','P47'):
        root=run_dir('coverage-transfer-'+stage.lower())
        m=load(root/'accepted.json')
        require(m['stamp']==digest({k:v for k,v in m.items()if k not in ('sealed','stamp')})
                and m['run']==root.name and m['spec']['stage']==stage,'P51 evidence')
        for name,info in m['files'].items():
            if not name.startswith('public/'):continue
            src=root/name
            raw=src.read_bytes()
            require(src.suffix=='.csv'and sha(raw)==info['sha256']and len(raw)==info['bytes'],'P51 source')
            if not preview:
                target=FOLDER/stage/src.name
                target.parent.mkdir(exist_ok=True,parents=True)
                if verify or target.exists():require(target.read_bytes()==raw,'P51 table')
                else:
                    with target.open('xb')as fp:fp.write(raw)
            with src.open()as fp:data[stage,src.stem]=list(csv.DictReader(fp))
    require(len(data)==24,'P51 report list')
    return data


def summary(data):
    fig,(a,b)=plt.subplots(1,2,figsize=(14.15,6.6),gridspec_kw=dict(width_ratios=[1.1,1]))
    fig.subplots_adjust(left=.10,right=.972,top=.75,bottom=.30,wspace=.25)
    s.heading(fig,'集中动作从秩覆盖改为原覆盖，三库的得失方向不同','E006     /     P51      ·      去除逐图分数重复后')
    rows=data['P47','joint']
    a.set_title('最低库胜次的变化，按原背景配对',loc='left',pad=16,fontsize=11.1)
    names=['LR   ·   3','LR   ·   5','FO   ·   3','FO   ·   5']
    for i,key in enumerate(('LR_3','LR_5','FO_3','FO_5')):
        row=next(x for x in rows if x['group']==key and x['unit']=='score_pairs'and
                 x['dataset']=='three_library_minimum')
        n=int(row['denominator'])
        left=0
        for j,(what,color,label) in enumerate((('down',s.ORANGE,'下降'),('same',s.GRIDLINE,'持平'),('up',s.TEAL,'上升'))):
            value=100*int(row[what])/n
            a.barh(i,value,left=left,color=color,height=.52,label=label if not i else None)
            left+=value
        a.text(121,i,f'{n:,}',ha='right',va='center',fontsize=9.5)
    a.set_ylim(3.6,-.7)
    a.set_yticks(range(4),names)
    a.set_xlim(0,123)
    a.set_xticks([0,25,50,75,100])
    a.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    a.grid(axis='x')
    a.legend(loc='lower left',bbox_to_anchor=(0,-.30),frameon=False,ncol=3,fontsize=9.1)
    b.set_title('只改一侧与两侧都改，平均张数差',loc='left',pad=16,fontsize=11.1)
    sub={(r['dataset'],r['cohort'],r['intervention']):float(r['mean'])for r in data['P47','alarms']
         if r['group']=='all'and r['unit']=='score_pairs'and not r['product']}
    for i,(k,t,c)in enumerate([('calibration_only','只改校准',s.BLUE),('test_only','只改测试',s.TEAL),('both','一起改',s.ORANGE)]):
        y=[sub[d,v,k] for d in ('VisA','MVTec')for v in ('micro','normal')]
        pos=np.arange(4)+(i-1)*.235
        b.bar(pos,y,width=.214,color=c,label=t)
        for x,v in zip(pos,y):
            b.text(x,v+(.14 if v>=0 else -.15),f'{v:.2f}',color=c,ha='center',
                   va='bottom'if v>=0 else 'top',fontsize=7.7)
    b.grid(axis='y')
    b.set_ylim(-2,6.6)
    b.axhline(0,color=s.INK,lw=.8)
    b.set_xticks(range(4),['VisA 检出','VisA 误报','MVTec 检出','MVTec 误报'],fontsize=9.4)
    b.legend(loc='lower left',bbox_to_anchor=(0,-.30),ncol=3,frameon=False,fontsize=9)
    fig.text(.05,.081,'左图为 P47 两个动作都完整通过的分数组，行名依次给低档抑制与覆盖、分散窗宽。右侧为每行三库合并后的不同分数对数量。',fontsize=9.2,color=s.MUTE)
    fig.text(.05,.042,'右图按单库原分对去重，VisA 78,390 对、MVTec 38,828 对。检出限微小异常，正向更好。正常误报负向更好。只改单侧仅供机制分析。',fontsize=9.2,color=s.MUTE)
    return fig


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--preview',action='store_true')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    out=R/'tmp/p51-charts'if a.preview else FOLDER
    out.mkdir(parents=True,exist_ok=True)
    s.configure()
    data=tables(a.verify,a.preview)
    fig=summary(data)
    f=out/'transfer.svg'
    buf=BytesIO()
    fig.savefig(buf,format='svg',metadata={'Date':None,'Creator':'VTC Research / E006'})
    raw=buf.getvalue()
    if a.verify or f.exists():require(f.read_bytes()==raw,'P51 chart')
    else:
        with f.open('xb')as fp:fp.write(raw)
    if a.preview:fig.savefig(f.with_suffix('.png'),dpi=116)
    print(len(data),sha(raw))
    plt.close(fig)
