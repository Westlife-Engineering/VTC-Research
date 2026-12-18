"""Two comparison panels per fixed-threshold visual switching experiment."""
from argparse import ArgumentParser
from io import BytesIO
import comparison_plots as chart
from comparison_plots import s,plt,require,R,sha
import numpy as np

STUDIES={'P52':('coverage_choice','集中侧的覆盖选择','feature'),
         'P53':('normal_switch','低风险动作替换','feature'),
         'P55':('joint_switch','高低风险条件交叉','policy')}
NAMES={'P52':['固定','前 24 格','前 96 格','前 192 格','近邻距离','邻域密度','全图距离','交换距离'],
       'P53':['固定','MS0297','TM0177','TM0711','CP31'],
       'P55':['都固定','仅 U 变化','仅 L 变化','两侧变化']}


def overview(stage):
    chart.STUDIES[stage]=STUDIES[stage][:2]
    root,rows=chart.read(stage)
    names=NAMES[stage]
    feat=STUDIES[stage][2]
    def group(k):return [r for r in rows if r['family']==k]
    r=group(feat)
    expect={'P52':'fixed swap_24 swap_96 swap_192 delta_nn_mean delta_density_r2 delta_cover_mean exchange_distance',
            'P53':'fixed MS0297 TM0177 TM0711 CP31','P55':'fixed U L both'}
    require([x['value']for x in r]==expect[stage].split(),'signed feature order')
    fig,(left,right)=plt.subplots(1,2,figsize=(14.2,6.65),gridspec_kw=dict(width_ratios=[1.35,1]))
    fig.subplots_adjust(left=.066,right=.972,top=.742,bottom=.285,wspace=.25)
    s.heading(fig,'同一张图上的条件选择，在哪些设置下有效？','E006     /     '+stage+'      ·      '+STUDIES[stage][1])
    signals=group('risk')
    chart.peaks(left,signals,[x['value']for x in signals],'主风险信号的峰值',42)
    chart.peaks(right,r,names,'不同条件的峰值',34)
    for ax in (left,right):
        ax.set_ylim(40.,64.)
        ax.set_yticks((40,45,50,55,60))
    left.set_ylabel('三库最低保持率',labelpad=7)
    h,l=left.get_legend_handles_labels()
    fig.legend(h,l,loc='lower left',bbox_to_anchor=(.053,.083),ncol=2,fontsize=9.6,frameon=False)
    fig.text(.066,.049,'同一库同一次重校准必须同时胜过整组。两条线分别取 45 个实测门和已列动作的最高值。不同条件的搜索量不同，图中各点均为同批开发结果。',fontsize=9.1,color=s.MUTE)
    return root,fig


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=STUDIES)
    p.add_argument('--preview',action='store_true')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    s.configure()
    root,fig=overview(a.stage)
    out=R/'tmp'/(a.stage.lower()+'-comparison')if a.preview else root
    out.mkdir(parents=True,exist_ok=True)
    buf=BytesIO()
    fig.savefig(buf,format='svg',metadata={'Date':None,'Creator':'VTC Research / E006'})
    f=out/'comparison.svg'
    raw=buf.getvalue()
    if a.verify or f.exists():require(f.read_bytes()==raw,'switch chart')
    else:
        with f.open('xb')as fp:fp.write(raw)
    if a.preview:fig.savefig(f.with_suffix('.png'),dpi=110)
    print(a.stage,sha(raw))
    plt.close(fig)
