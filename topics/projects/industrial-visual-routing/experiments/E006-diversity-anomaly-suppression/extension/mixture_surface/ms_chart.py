"""P44. Same-draw intersections for preselected surfaces and a support tradeoff."""
from argparse import ArgumentParser
from io import BytesIO
import csv
from pathlib import Path
from matplotlib.ticker import PercentFormatter
import numpy as np
import plots6 as s
from plots6 import plt
from common6 import R,hashfile,load,sha,require

ROOT=R/'extension'/'mixture_surface'
OUT=Path(__file__).parent/'results'


def read(stem):
    ref=load(ROOT/'intersection.json')['tables']['same_draw_'+stem]
    f=OUT/'paired'/('same_draw_'+stem+'.csv')
    require(hashfile(f)==ref['sha256'],'P44 saved table')
    with f.open()as fp:return list(csv.DictReader(fp))


def render():
    windows=[r for r in read('windows')if r['scope']=='continuous']
    require([r['window']for r in windows]==['TM0133','TM0148','TM0133+TM0148','TM0177-wide','TM0177-narrow'],'windows')
    rect=[r for r in read('rectangles')if r['scope']=='drop_both' and r['arm']=='RGD341' and r['method']=='cells']
    fig,(a,b)=plt.subplots(1,2,figsize=(15.0,7.05),gridspec_kw={'width_ratios':[1.23,1]})
    fig.subplots_adjust(left=.16,right=.967,top=.747,bottom=.23,wspace=.245)
    s.heading(fig,'风险门与集中度门同时变化，收益还能保留多少？','E006     /     P44      ·      固定动作 RGD341')
    a.set_title('所有实测位置在同一抽都要胜 24 项',loc='left',pad=13,fontsize=11.3)
    a.axvline(50,ls=':',lw=1.15,color=s.ORANGE)
    ys=np.arange(5)
    labels=['TM0133','TM0148','两组权重共同','TM0177 宽窗','TM0177 窄窗']
    for i,r in enumerate(windows):
        vals=np.array([float(r[k+'_same'])/20 for k in ('VisA','MVTec','KSDD2')])
        a.plot([vals.min(),vals.max()],[i,i],color='#c2ced5',lw=1.2)
        a.text(vals.min()-.97,i,'%.2f'%vals.min(),ha='right',va='center',color=s.INK,fontsize=9)
        for j,(d,c,marker)in enumerate(zip(('VisA','MVTec','KSDD2'),(s.BLUE,s.ORANGE,s.TEAL),('o','s','D'))):
            a.scatter([vals[j]],[i+.105*(j-1)],color=c,marker=marker,s=34,label=d if i==0 else None,zorder=3)
    a.set_yticks(ys,labels)
    a.set_xlim(42,76)
    a.set_ylim(4.46,-.46)
    a.grid(axis='x')
    a.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    a.set_xlabel('整窗同抽保持率',labelpad=8)
    a.legend(ncol=3,frameon=False,loc='upper left',bbox_to_anchor=(-.01,-.17),fontsize=9.4)
    b.set_title('逐点有强余量的最大同抽矩形',loc='left',pad=13,fontsize=11.3)
    for k,c in zip(('TM0133','TM0148','TM0177','TM0190','TM0448'),
                  ('#6463a4','#b27d16',s.BLUE,s.TEAL,'#b14360')):
        r=[x for x in rect if x['risk']==k]
        b.plot([int(v['over'])/20 for v in r],[int(v['cells'])for v in r],lw=1.9,
               color=c,marker='o',ms=4,label=k)
    b.set_yscale('log')
    b.grid(axis='y')
    b.set_xlabel('三库整窗保持率都要高于此值',labelpad=8)
    b.set_ylabel('矩形覆盖的原生位置数，对数轴')
    b.xaxis.set_major_formatter(PercentFormatter(100,decimals=1))
    b.legend(frameon=False,ncol=2,fontsize=8.7,loc='lower left')
    fig.text(.058,.041,'左图 CP31 覆盖 [0.435, 0.44] 全部 686 档。前两组风险门为 [1.255, 1.265]，TM0177 宽窗 [1.295, 1.305]、窄窗 [1.298, 1.301]。右图为另行搜索，面积按状态格计。',fontsize=9.3,color=s.MUTE)
    return fig


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--verify',action='store_true')
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    s.configure()
    fig=render()
    dest=R/'tmp'/'p44-comparison'if a.preview else OUT
    dest.mkdir(parents=True,exist_ok=True)
    buf=BytesIO()
    fig.savefig(buf,format='svg',metadata={'Date':None,'Creator':'VTC Research / E006'})
    f=dest/'comparison.svg'
    raw=buf.getvalue()
    if a.verify or f.exists():require(f.read_bytes()==raw,'P44 identical chart')
    else:
        with f.open('xb')as fp:fp.write(raw)
    if a.preview:fig.savefig(f.with_suffix('.png'),dpi=110)
    print('P44',sha(raw))
    plt.close(fig)
