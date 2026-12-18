"""Publish scale and matched-action curves from the P30 and P32 signed panels."""
from argparse import ArgumentParser
import csv
from pathlib import Path
from io import BytesIO
import numpy as np
import plots6 as style
from plots6 import plt
from common6 import R, hashfile, load, require, sha

FOLDER={'P30':'risk_blend','P32':'adaptive_coverage'}
CP=['CP30','CP31','CP34','CP35','CP47','CP48']
TITLES=['三层 24/96','三层 48/192','三层 3/576','三层 12/576','四层 12/576','四层 1/576']


def load_tables(stage):
    root=R/'extension'/FOLDER[stage]
    tables=load(root/'paired_summary.json')['tables']
    folder=Path(__file__).resolve().parents[1]/FOLDER[stage]/'results'
    if stage=='P32':
        tables.update(load(root/'matched.json')['tables'])
    def rows(name):
        path=folder/'paired'/(name+'.csv')
        require(hashfile(path)==tables[name]['sha256'],'signed table '+name)
        return list(csv.DictReader(path.open()))
    return rows,folder


def concentration(rows,folder):
    with (folder/'quantiles.csv').open()as f:
        index={(v['code'],v['threshold']):float(v['q'])for v in csv.DictReader(f)if v['rule']=='pooled'}
    xs=sorted(set(index.values()))
    require(len(xs)==35 and len(index)==210,'normal labels')
    fig,axes=plt.subplots(2,3,figsize=(13.25,7.2),sharey=True,sharex=True)
    fig.subplots_adjust(left=.067,right=.97,bottom=.186,top=.768,hspace=.43,wspace=.16)
    style.heading(fig,'按正常参考图确定第二道门限，过半位置分布在哪些分位？',
                  'E006   /   P32     ·     35 个正常图分位点 × 6 个集中度定义')
    data=rows('axes')
    for a,c,name in zip(axes.flat,CP,TITLES,strict=True):
        for j,(risk,color)in enumerate(zip(('MS0296','MS0297','MS0298','MS0566'),
                                           (style.INDIGO,style.TEAL,style.ORANGE,style.MUTE),strict=True)):
            group={index[c,v['value']]:float(v['best_min'])/20 if v['best_min']else np.nan
                     for v in data if v['rule']=='pooled' and v['cp']==c and v['risk']==risk}
            require(set(group)==set(xs),'pooled axis inputs')
            a.plot(xs,[group[x]for x in xs],label=risk,color=color,marker='.',ms=4,alpha=.92,lw=1.24)
        a.set_title(c+'     '+name,fontsize=10.6,loc='left',weight='bold',pad=9)
        a.axhline(50,color=style.MUTE,lw=.8,ls='--')
        a.set_ylim(0,56)
        a.set_xticks([0,.25,.50,.75,1.])
        a.set_yticks([0,20,40,50])
        a.grid(axis='y')
        a.tick_params(labelsize=8.5)
    fig.legend(*axes[0,0].get_legend_handles_labels(),bbox_to_anchor=(.97,.866),loc='upper right',ncol=4,frameon=False,fontsize=9.6)
    fig.text(.035,.076,'横轴为 876 张正常参考图的合并分位，纵轴为该格所有风险阈值与动作中，三库最低保持率的最高值（%）。虚线为 50%。',fontsize=9.2,color=style.MUTE)
    fig.text(.035,.036,'无完整通过者留空。连线仅表示相邻实测点。原有单独门限及两端退化对照另见 axes.csv。',fontsize=9.2,color=style.MUTE)
    return fig


def matched(rows,folder):
    fig,axes=plt.subplots(1,2,figsize=(12,5.45),sharey=True)
    fig.subplots_adjust(left=.13,right=.935,bottom=.229,top=.73,wspace=.15)
    style.heading(fig,'固定风险、两道门和其他动作，分散支能否互换？',
                  'E006   /   P32     ·     只在原过半位置作配对替换')
    for a,(group,title) in zip(axes,[('suppression','只改抑制或覆盖的 320 处'),('A5_side_3','使用 3×3 窗口的 936 处')],strict=True):
        data=[r for r in rows('matched')if r['group']==group]
        labels=['退回低风险','关抑制','固定 · 原覆盖','固定 · 秩覆盖','线性 · 原覆盖','线性 · 秩覆盖','ST','3×3 窗口','D3 配额']
        require(len(data)==len(labels),'B comparison rows')
        a.set_yticks(range(len(labels)),labels)
        for j,(name,clr)in enumerate((('raw','#cedde8'),('spare_iso_omit',style.BLUE),('over_half',style.TEAL))):
            p=[100*int(x[name])/int(x['n']) for x in data]
            a.barh(np.arange(len(data)),p,height=.62-j*.12,color=clr,
                   label=('原样胜 24','完整通过','三库过半')[j])
            if j==2:
                for i,r in enumerate(data):
                    if int(r[name]):a.text(p[i]+1.5,i,r[name],fontsize=9.2,va='center',weight='bold',color=style.TEAL,
                        bbox=dict(facecolor='white',edgecolor='none',pad=1.2))
        a.set_ylim(len(data)-.5,-.55)
        a.set_xlim(0,113)
        a.set_title(title,fontsize=11,loc='left',weight='bold',pad=10)
        a.set_xticks([0,25,50,75,100])
        a.grid(axis='x')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='upper right',frameon=False,bbox_to_anchor=(.96,.88))
    fig.text(.035,.094,'横轴为该列位置中替换后通过的比例（%）。绿色数字为过半的实际位置数。各列先按原方案筛选，不能用于比较两个动作的无条件均值。',fontsize=9.1,color=style.MUTE)
    fig.text(.035,.041,'左列中退回低风险和固定原覆盖一致。只改抑制的方案和 3×3 在对方过半的门上均未复现三库过半。',fontsize=9.1,color=style.MUTE)
    return fig


def blend(rows,folder):
    fig,(a,b)=plt.subplots(2,1,figsize=(13.2,6.5),sharex=True,gridspec_kw={'height_ratios':[1.55,1.]})
    fig.subplots_adjust(left=.08,right=.97,bottom=.236,top=.76,hspace=.135)
    style.heading(fig,'混合系数横跨正负两侧，收益集中在哪些量级？',
                  'E006   /   P30     ·     真实变点上的双动作比较')
    data=[r for r in rows('panels')if r['factor']=='axis_value']
    values=sorted(data,key=lambda x:float(x['value']))
    x=np.arange(len(values))
    names=[]
    for r in values:
        v=float(r['value'])
        if v==0:names.append('0')
        else:
            p=int(np.log2(abs(v)))
            names.append(('−'if v<0 else '+')+('1'if not p else '2^'+str(p)))
    a.plot(x,[float(r['best_min'])/20 if r['best_min']else np.nan for r in values],
           color=style.TEAL,marker='o',ms=5,lw=1.8,label='最高')
    a.plot(x,[float(r['median_min'])/20 if r['median_min']else np.nan for r in values],
           color=style.BLUE,marker='o',ms=3,lw=1.25,label='中位数')
    a.legend(loc='upper right',ncol=2,frameon=False,bbox_to_anchor=(1,1.23))
    a.set_ylim(0,54)
    a.set_ylabel('最低保持率（%）')
    a.axhline(50,color=style.ORANGE,lw=1.1,ls='--')
    counts=[int(r['positions'])for r in values]
    b.bar(x,counts,width=.72,color=[style.INDIGO if v['value']=='0.0'else style.BLUE for v in values])
    b.set_ylabel('完整通过位置数')
    b.set_xticks(x,names,rotation=44,ha='right',fontsize=8.5)
    for ax in (a,b):
        ax.axvline(13,color=style.MUTE,ls=':',lw=.95)
        ax.grid(axis='y')
        ax.set_xlim(-.7,len(values)-.3)
    fig.text(.033,.078,'横轴为浓度权重 α，正负两侧按已测绝对值排序。系数为零时是纯风险，重复组合数少于其他组。纯浓度的两种定义都没有完整通过位置。',fontsize=9.2,color=style.MUTE)
    fig.text(.033,.037,'三库分别同抽胜过 24 项，再取三库最小。空白表示该权重下没有完整通过位置，不能当作保持率为零。',fontsize=9.2,color=style.MUTE)
    return fig


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=FOLDER)
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--verify',action='store_true')
    opt=parser.parse_args()
    rows,folder=load_tables(opt.stage)
    out=(R/'tmp'/(opt.stage.lower()+'-axis-charts')if opt.preview else folder)
    out.mkdir(exist_ok=True,parents=True)
    style.configure()
    for draw in ((blend,)if opt.stage=='P30'else (concentration,matched)):
        fig=draw(rows,folder)
        buff=BytesIO()
        fig.savefig(buff,format='svg',metadata={'Date':None,'Creator':'VTC Research / E006'})
        raw=buff.getvalue()
        dest=out/(draw.__name__+'.svg')
        if opt.verify or dest.exists()and not opt.preview:
            require(dest.read_bytes()==raw,'axis plot changed')
        else:
            dest.write_bytes(raw)
        if opt.preview:fig.savefig(dest.with_suffix('.png'),dpi=110)
        print(opt.stage,draw.__name__,sha(raw))
        plt.close(fig)
