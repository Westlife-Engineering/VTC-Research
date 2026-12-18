"""Compare strong interval support with the point-wise maxima of existing visual rules."""
import csv
from io import BytesIO
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from matplotlib.ticker import PercentFormatter
import comparison_plots as chart
from comparison_plots import s,plt,require,R,sha,digest,load,hashfile

LABELS={'P56':('policy_range','低侧与集中侧交叉'),'P57':('peak_balance','最高与次高两格的组合'),
        'P58':('linked_concentration','两条集中度门')}


def intervals(stage,folder):
    doc=load(R/'extension'/LABELS[stage][0]/'breadth.json')
    report=doc['report']
    require(doc['stamp']==digest(report) and report['stage']==stage,'width metadata')
    result=[]
    for name,proof in sorted(report['tables'].items()):
        f=folder/'breadth'/(name+'.csv')
        require(hashfile(f)==proof['sha256'],'width hash')
        with f.open()as stream:result.extend(csv.DictReader(stream))
    require(len(result)==report['rows'],'width coverage')
    return [v for v in result if v['found']=='1' and v['rule']=='minimum_width']


def plot(stage):
    chart.STUDIES[stage]=LABELS[stage]
    folder,rows=chart.read(stage)
    windows=intervals(stage,folder)
    fig,(a,b)=plt.subplots(1,2,figsize=(14.6,6.7),gridspec_kw={'width_ratios':(1.3,1)})
    fig.subplots_adjust(left=.095,right=.966,top=.745,bottom=.285,wspace=.25)
    s.heading(fig,'单点高分能否在更宽的范围内维持？','E006     /     '+stage+'     ·     '+LABELS[stage][1])
    sub=lambda group:[v for v in rows if v['family']==group]
    colors=(s.BLUE,s.TEAL)
    fields=('primary_peak','public_peak')
    tags=('原 24 项','另加六个静态动作')
    if stage=='P56':
        data=sub('line')
        require([int(x['value'])for x in data]==list(range(32)),'arm sequence')
        matrix=np.asarray([float(x['public_peak'])/20 if x['public_peak']else np.nan for x in data]).reshape(4,8)
        a.imshow(matrix,aspect='auto',vmin=46,vmax=60,cmap='BrBG')
        for (i,j),v in np.ndenumerate(matrix):
            a.text(j,i,'—' if np.isnan(v)else f'{v:.2f}',fontsize=8.2,ha='center',va='center',
                   color='white' if v>=56 or v<=49 else s.INK)
        a.set_xticks(range(8),['FR','FO','96 ≥3','180 ≥4','41 <1','170 ≥3','15 ≥1','154 ≥4'],fontsize=8.5,rotation=23,ha='right')
        a.set_yticks(range(4),['固定 LR','CP31','MS0297 ≥0','MS0297 ≥.75'],fontsize=9)
        a.set_title('公共比较的峰值（%）   ·   行为低侧规则，列为集中侧规则',loc='left',fontsize=11,pad=15)
    elif stage=='P57':
        f=folder/'paired'/'signals.csv'
        meta=load(R/'extension'/LABELS[stage][0]/'action_summary.json')
        require(meta['stamp']==digest(meta['report']) and hashfile(f)==meta['report']['tables']['signals']['sha256'],'risk formula')
        with f.open()as stream:risk=list(csv.DictReader(stream))[:360]
        data=sub('risk')[:360]
        require([v['arm']for v in risk]==[v['value']for v in data],'risk order')
        xs=sorted({float(v['a'])for v in risk})
        for k,field in enumerate(fields):
            ys=[max((float(item[field])/20 for item,v in zip(data,risk)
                     if float(v['a'])==x and item[field]),default=np.nan)for x in xs]
            a.plot(range(len(xs)),ys,lw=1.5,marker='o',ms=3.6,color=colors[k])
        a.set_xticks(range(len(xs)),[f'{x:g}'for x in xs],rotation=53,ha='right',fontsize=8.4)
        a.set_title('前二均值向最高格偏移的权重 a，各档在全部背景取峰值',loc='left',fontsize=10.9,pad=15)
    else:
        levels=('linked','low_fixed','high_fixed','LR','FO','reverse')
        data={x['value']:x for x in sub('kind')}
        for k,field in enumerate(fields):
            ys=[float(data[x][field])/20 if data[x][field] else np.nan for x in levels]
            a.plot(range(len(levels)),ys,lw=1.7,marker='o',ms=4.7,color=colors[k])
        a.set_xticks(range(len(levels)),['共享门','低门固定','高门固定','低侧恒 LR','低侧恒 FO','反向共享'],fontsize=9.2)
        a.set_title('各集中度规则的三库最低保持率峰值',loc='left',fontsize=11,pad=15)
    xs=(.005,.01,.02,.04,.06,.10)
    for k,mode in enumerate(('primary','public')):
        ys=[max((int(r['minimum'])/20 for r in windows if r['panel']==mode
                    and float(r['threshold'])==x),default=np.nan) for x in xs]
        b.plot(range(len(xs)),ys,lw=1.65,ms=4.8,marker='o',color=colors[k],label=tags[k])
        for j,v in enumerate(ys):
            if np.isfinite(v):
                b.text(j,v+(0.56 if k==0 else -.99),f'{v:.2f}',ha='center',color=colors[k],fontsize=8.4)
    b.set_title('整段同抽且单删有强余量的最优值',loc='left',fontsize=11,pad=15)
    b.set_xticks(range(len(xs)),['.005','.01','.02','.04','.06','.10'])
    b.set_xlabel(('风险门'if stage!='P58'else'集中度门')+'最小宽度',labelpad=9)
    b.set_xlim(-.3,len(xs)-.7)
    for ax in ([b] if stage=='P56'else[a,b]):
        ax.grid(axis='y')
        ax.set_ylim(47.5,65)
        ax.set_yticks((50,55,60,65))
        ax.axhline(50,lw=1,ls=':',color=s.ORANGE)
        ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        if ax==a and stage=='P57':
            ax.set_ylim(25,65)
            ax.set_yticks(range(25,66,5))
        if ax==a and stage=='P58':
            ax.set_ylim(45,65)
            ax.set_yticks(range(45,66,5))
    handles,labels=b.get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower left',bbox_to_anchor=(.062,.079),ncol=2,fontsize=9.6,frameon=False)
    note='三个 CP31 门在全部风险状态同时过半'if stage!='P58'else'各固定风险设置分别在整段 CP31 上同时过半'
    fig.text(.073,.045,'右图要求'+note+'，空位表示没有合格区间。每库 2,000 次，取三库最低值。点与范围分别选优。',fontsize=9.2,color=s.MUTE)
    return folder,fig


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage',choices=LABELS)
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--verify',action='store_true')
    a=cli.parse_args()
    s.configure()
    root,fig=plot(a.stage)
    out=R/'tmp'/(a.stage.lower()+'-comparison')if a.preview else root
    out.mkdir(parents=True,exist_ok=True)
    buf=BytesIO()
    fig.savefig(buf,format='svg',metadata={'Date':None,'Creator':'VTC Research / E006'})
    f=out/'comparison.svg'
    raw=buf.getvalue()
    if a.verify or f.exists():require(f.read_bytes()==raw,'comparison chart')
    else:
        with f.open('xb')as fp:fp.write(raw)
    if a.preview:fig.savefig(f.with_suffix('.png'),dpi=110)
    print(a.stage,sha(raw))
    plt.close(fig)
