"""Draw a factual research map and comparable point summaries from the released tables."""
import argparse
from pathlib import Path
import numpy as np
import plots6 as s
from plots6 import plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from compare_results import X,OV,rows,table,scopes

# Schematic links group the questions. Publication order and available evidence are in REVIEW.md.
NODES = [
 ('source',1,0,'E006   ·   64 项','D、A、λ、β、C 能各自改善吗','单轴有局部收益，转向条件交互','../REPORT.md'),
 ('base',0,1,'F155   ·   P5 / 10 / 16','交叉五项，补充压缩对照','固定一套参数难以兼顾三库','challengers/RESULTS.md'),
 ('early',1,1,'P1–4 / 6–9 / 11–15 / 18–21','哪些图值得换公式','分开看风险、选格、回答与校准','conditional/RESULTS.md'),
 ('gpu',2,1,'P17 / 19 / 25','改位置、空间覆盖，扩展 λ','低侧集中于 2，高侧仍未见上界','residual_scale/RESULTS.md'),
 ('first',0,2,'P22–24','把 12 项对照扩至 24 项','只切 λ 可赢，删产品后不稳','gate_limits/RESULTS.md'),
 ('screen',1,2,'P26–28 / 30 / 32','检查高风险图的集中程度','相同风险下，区分集中与分散','concentration/RESULTS.md'),
 ('tri',2,2,'P29 / 31 / 33','从两动作改成三个动作','逐库过半，P31 有 878 处，P33 有 20 处','risk_crossing/RESULTS.md'),
 ('check',0,3,'P46 / 51','加入 6 个固定动作再比较','早期双门峰值跌到 49.00%','fixed_static/RESULTS.md'),
 ('mix',1,3,'P39 / 42–45','最高几格怎样加权','前二与前三混合，产生新峰','tail_mixture/RESULTS.md'),
 ('width',2,3,'P34 / 35 / 37 / 40','同时移动风险门和集中度门','检查峰值、连续区间与固定动作','threshold_surface/RESULTS.md'),
 ('act',0,4,'P47–50 / 53','改变低侧动作和异常权重','低风险也能从切换中获益','normal_switch/RESULTS.md'),
 ('switch',1,4,'P52 / 54 / 55 / 56','比较集中侧两套选序','早切与晚切的强弱随低侧改变','joint_switch/RESULTS.md'),
 ('peak',2,4,'P50 / 57','重新分配最高两格的权重','提高第二格权重后，公共峰 60.45%','peak_balance/RESULTS.md'),
 ('freq',0,5,'P59 / 60','换背景，保持切换频率再重排','112 组中有 76 组胜过重排中位','matched_exchange/RESULTS.md'),
 ('merge',1,5,'P61   ·   两条分支合流','次高格优先 × 两侧选择 × 前缀','24 项峰 64.55%   ·   公共峰 62.25%','peak_prefix/RESULTS.md'),
 ('stress',2,5,'P58 / 62 / 63','共用门、第三格、错开门','部分窗更宽，个别收益受单图影响','third_peak/RESULTS.md'),
]
EDGES = [
 ('source','base','fixed'),('source','early','main'),('source','gpu','side'),
 ('base','first','fixed'),('early','screen','main'),('first','screen','fixed'),
 ('screen','tri','main'),('tri','width','main'),('width','mix','main'),('mix','check','fixed'),
 ('check','act','fixed'),('mix','switch','main'),('act','switch','fixed'),
 ('mix','peak','side'),('switch','freq','side'),('switch','merge','main'),('peak','merge','main'),
 ('peak','stress','side'),
]
# Conceptual transitions. They do not imply a time ordering of parallel jobs.
TRANSITIONS = [
 ('D1 的两档仍少于 AP192 的 299 张','五项交叉后能否共赢','../REPORT.md','FACTOR_RESULTS.md'),
 ('各库优势来自不同端点','固定一次回答，能否按图选择','OVERVIEW.md','adaptive/RESULTS.md'),
 ('保留更多面积仍可能漏报','怎样直接测换格、覆盖与大权重','../REPORT.md','site_intervention/RESULTS.md'),
 ('新基线分别压低误报和提高检出','同一配置能否同时赢 24 项','challengers/RESULTS.md','pressure/RESULTS.md'),
 ('同档内排序与全库排序可以反向','改用哪些风险统计和门限','high_side/RESULTS.md','risk_panorama/RESULTS.md'),
 ('过 24 项的 81279 处只有 13984 处过 12 读法','扩大端点能否保住删产品结果','gate_precision/RESULTS.md','host_frontier/RESULTS.md'),
 ('集中度改路后固定阈值的 VisA 检出未升','能否单给分散图一种动作','tail_reassignment/RESULTS.md','three_actions/RESULTS.md'),
 ('P31 有一段 150 个状态逐点过半','两门同动能保留多大范围','risk_crossing/RESULTS.md','threshold_surface/RESULTS.md'),
 ('前两格占优，单用前三格较弱','前两格与前三格加权会怎样','signal_range/RESULTS.md','tail_mixture/RESULTS.md'),
 ('加上各自的固定动作后多数优选换了背景','固定六个公共对手后是否还赢','mixture_pressure/RESULTS.md','fixed_static/RESULTS.md'),
 ('低侧 X_RO_2_LR 成为难过的误报对照','低侧固定替换还是按图切换','fixed_static/RESULTS.md','normal_switch/RESULTS.md'),
 ('集中侧改用原覆盖时三个库有相反变化','两种选格顺序的分歧能否指示换路','coverage_transfer/RESULTS.md','coverage_choice/RESULTS.md'),
 ('低侧条件和集中侧切换各有收益','两侧同时打开会相加还是抵消','normal_switch/RESULTS.md','joint_switch/RESULTS.md'),
 ('加入宽尾后主峰未提高','改变最高两格彼此的权重能否提高','tail_width/RESULTS.md','peak_balance/RESULTS.md'),
 ('早段与晚段切换各有不同背景','只保持换路数量能否重现收益','prefix_boundary/RESULTS.md','matched_exchange/RESULTS.md'),
 ('公共峰可维持 36 个相邻状态','前缀和低侧条件能否迁移到新权重','policy_range/RESULTS.md','peak_prefix/RESULTS.md'),
 ('次高格优先的公共峰达到 60.45%','与选序分歧结合后有无相邻稳定点','peak_balance/RESULTS.md','peak_prefix/RESULTS.md'),
 ('两个格子的相对权重和背景项影响门宽','第三格或两门错开能否拓宽可用区','peak_balance/RESULTS.md','third_peak/RESULTS.md'),
]
C={'main':s.TEAL,'fixed':s.INDIGO,'side':s.MUTE}
def heading(fig,sub,main):
    fig.text(.038,.959,sub,fontsize=10.8,color=s.TEAL,va='top',weight='bold')
    fig.text(.038,.923,main,fontsize=18.2,va='top',weight='bold')


def flow():
    fig=plt.figure(figsize=(13.8,10.1))
    ax=fig.add_axes([.025,.08,.95,.785],xlim=(0,3),ylim=(5.46,-.48))
    ax.axis('off')
    heading(fig,'E006     /     研究路线      ·      连接的是实验问题，轮次可并行','五项公式的交叉实验，最后汇到按图选择的三个分支')
    ax.text(.06,0,r'$D + \lambda\,[A-\beta C]_+$',ha='left',va='bottom',fontsize=21,weight='bold',color=s.INDIGO)
    ax.text(.06,.11,'多样性、异常度、权重、抑制、覆盖',va='top',fontsize=11,color=s.MUTE)
    for i,(tag,desc) in enumerate([('main','主问题'),('fixed','对照与回查'),('side','并行诊断')]):
        x,y=2.29,-.27+.26*i
        ax.plot([x,x+.12],[y,y],color=C[tag],lw=2.0,ls='--' if tag=='side'else '-')
        ax.text(x+.16,y,desc,va='center',fontsize=11,color=s.MUTE)
    pts={k:(x+.5,y)for k,x,y,*_ in NODES}
    w,h=.438,.367
    for a,b,c in EDGES:
        x,y=pts[a];u,v=pts[b]
        if y==v:
            dx=w*np.sign(u-x)
            start,end=(x+dx,y),(u-dx,v)
        elif x==u:
            start,end=(x,y+h),(u,v-h)
        else:
            start,end=(x+np.sign(u-x)*.34,y+h),(u-np.sign(u-x)*.34,v-h)
        z=FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=12.5,color=C[c],shrinkA=1,shrinkB=1,
                          lw=1.6,linestyle='--' if c=='side' else '-',zorder=1)
        ax.add_patch(z)
    for k,x0,y,label,headline,sub,source in NODES:
        assert (X/source).is_file(),source
        x=x0+.5
        color={'source':s.INDIGO,'merge':s.TEAL}.get(k,s.INDIGO if x0==0 else s.MUTE if k in ('stress','gpu') else s.TEAL)
        highlight=k=='merge'
        bg=s.TEAL if highlight else '#f1f3fb' if color==s.INDIGO else s.SEA if color==s.TEAL else s.LIGHT
        ax.add_patch(FancyBboxPatch((x-w,y-h),2*w,2*h,boxstyle='round,pad=.009,rounding_size=.04',
                        lw=1,facecolor=bg,edgecolor=color if k in ('source','merge')else 'none',zorder=2))
        for offset,text,fs,fg,bold in [(-.214,label,10.7,color,True),(0,headline,12.1,s.INK,True),(.208,sub,10.5,s.MUTE,False)]:
            ax.text(x,y+offset,text,fontsize=fs,fontweight='bold' if bold else 'normal',
                    color='white' if highlight else fg,ha='center',va='center')
    fig.text(.038,.037,'峰值为每库各做 2,000 次成对重抽后，三库中最低的同时胜出比例。公共对照为原 24 项加 6 个固定动作。',fontsize=11,color=s.MUTE)
    return fig


def peaks():
    data=rows(OV/'panels.csv')
    expect,_=scopes()
    assert [{k:str(v)for k,v in a.items()} for a in expect]==data
    fig=plt.figure(figsize=(12.8,9.5))
    heading(fig,'E006     /     相同对照下的 16 组读数      ·      三库取最低值','加入六个固定动作后，哪些方向仍能逐库过半？')
    ax=fig.add_axes([.295,.15,.495,.676],xlim=(46.8,66.1),ylim=(15.7,-.7))
    y=np.arange(len(data))
    ax.set_yticks([])
    ax.set_xticks([48,50,52,54,56,58,60,62,64,66])
    ax.grid(axis='x')
    ax.axvline(50,ls='--',color=s.ORANGE,lw=1.45)
    ax.set_xlabel('各自搜索域内的峰值（%）',labelpad=8,fontsize=11.2)
    ax.axhline(1.5,lw=1,color=s.GRIDLINE,xmin=-.52,xmax=1.38,clip_on=False)
    for yy,r in zip(y,data):
        p,q=(int(r[t+'_peak'])/20 for t in ('primary','public'))
        assert q<=p
        a=r['stage']=='P61'
        if a:ax.axhspan(yy-.47,yy+.47,xmin=-.52,xmax=1.38,color=s.SEA,zorder=-5,clip_on=False)
        ax.plot([q,p],[yy,yy],lw=2.2,color='#a8bac7',zorder=2)
        ax.scatter([p],[yy],s=70,c=s.INDIGO,zorder=3,edgecolors='white')
        ax.scatter([q],[yy],s=84,c=s.TEAL,zorder=3,marker='D',edgecolors='white')
        for x,t,fg,al in [(-.514,r['stage'],s.TEAL if a else s.MUTE,'left'),
                          (-.327,r['question'],s.INK,'left'),(1.145,f'{p:.2f}',s.INDIGO,'right'),
                          (1.34,f'{q:.2f}',s.TEAL,'right')]:
            ax.text(x,yy,t,transform=ax.get_yaxis_transform(),va='center',ha=al,color=fg,
                    fontsize=11.1,weight='bold' if a else 'normal',clip_on=False)
    for x,label,c,al in [(-.514,'轮次',s.MUTE,'left'),(-.327,'变化项',s.MUTE,'left'),
                         (1.145,'原 24',s.INDIGO,'right'),(1.34,'24 + 6',s.TEAL,'right')]:
        ax.text(x,1.025,label,ha=al,va='bottom',color=c,transform=ax.transAxes,weight='bold',fontsize=11.5)
    for x,label,c,shape in [(.14,'原 24 个对照',s.INDIGO,'o'),(.55,'增加 6 个静态动作',s.TEAL,'D')]:
        ax.scatter(x,1.035,transform=ax.transAxes,s=74,c=c,marker=shape,clip_on=False)
        ax.text(x+.035,1.035,label,transform=ax.transAxes,va='center',color=c,fontsize=11.5)
    fig.text(.038,.055,'每库 2,000 抽。两端独立取峰，可能来自不同设置。上两行仅对既有入围者复核。其余各行的搜索域和密度不同。',color=s.MUTE,fontsize=10.9)
    fig.text(.038,.03,'虚线表示 50%。图中比较同样的胜出条件，无法用相邻行的差值归因单个因素。',color=s.MUTE,fontsize=10.9)
    return fig


def paired():
    data=rows(OV/'choice/paired.csv')
    trials=[('VisA','micro','VisA    ·   微小检出',1),('MVTec','micro','MVTec  ·   微小检出',1),
            ('VisA','fp','VisA    ·   误报减少',-1),('MVTec','fp','MVTec  ·   误报减少',-1),
            ('VisA','AUROC','VisA    ·   AUROC',100),('MVTec','AUROC','MVTec  ·   AUROC',100),
            ('KSDD2','AP','KSDD2  ·   AP',100)]
    fig=plt.figure(figsize=(12.8,7.8))
    heading(fig,'E006     /     P61   ·   160510      /      共用同一抽的校准图和测试图重算差值','对 AP192 的收益清楚，换成每抽最强对照后有些区间跨过零')
    fig.text(.036,.827,'右侧为改善。上四行单位为图像张数，下三行为百分点。误报轴取反，横线为 95% 配对分位区间。',color=s.MUTE,fontsize=11)
    for i,(d,m,label,factor) in enumerate(trials):
        ax=fig.add_axes([.25,.673-i*.093,.425,.072],xlim=((-18,73) if i<4 else (-3,13)),ylim=(-.62,1.62))
        ax.axvline(0,color='#839aaa',lw=1.2)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.text(-.497,.5,label,va='center',color=s.INK,fontsize=11.6,transform=ax.transAxes)
        for j,(tag,c) in enumerate([('AP192',s.INDIGO),('max30',s.TEAL)]):
            r,=[r for r in data if r['position']=='160510' and r['dataset']==d and r['metric']==m and r['baseline']==tag]
            lo,hi=sorted([float(r[k])*factor for k in ('low','high')])
            delta=float(r['delta'])*factor
            ax.plot([lo,hi],[1-j]*2,lw=2.15,color=c,solid_capstyle='round')
            ax.scatter(delta,1-j,color=c,s=70,marker='D' if j else 'o',edgecolors='white',zorder=3)
            fmt='.2f' if i>=4 else '.1f'
            val=f'{delta:+{fmt}}  [{lo or 0.:{fmt}}, {hi or 0.:{fmt}}]'
            ax.text(1.09,1-j,val,color=c,fontsize=11.5,va='center',transform=ax.get_yaxis_transform())
        if i in (3,6):
            ax.set_xticks([-10,0,10,20,30,40,50,60,70] if i==3 else [-2,0,2,4,6,8,10,12])
            ax.tick_params(axis='x',labelsize=9,pad=2)
        elif i<6:
            ax.axhline(-.87,clip_on=False,color=s.GRIDLINE,lw=.5,xmin=-.49,xmax=1.65)
    fig.text(.035,.765,'对照',fontsize=10.8,weight='bold',color=s.MUTE)
    fig.text(.096,.765,'●   AP192',fontsize=10.8,color=s.INDIGO)
    fig.text(.25,.765,'◆   24 + 6 各指标逐抽最优',fontsize=10.8,color=s.TEAL)
    fig.text(.713,.765,'观测差值  [区间下端，区间上端]',fontsize=10.8,color=s.MUTE)
    fig.text(.035,.043,'区间只描述已选设置和现有图像。逐抽最优对照可随指标和抽样变化，重抽未消除测试集上的选点偏差。',fontsize=10.7,color=s.MUTE)
    return fig


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--preview',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    out=a.preview or OV
    out.mkdir(parents=True,exist_ok=True)
    table(out/'nodes.csv',[dict(zip(('key','col','row','stages','question','finding','source'),r)) for r in NODES],a.verify)
    links=[dict(zip(('from','to','kind','observed','question','evidence','test'),r+t))
           for r,t in zip(EDGES,TRANSITIONS,strict=True)]
    for row in links:
        for field in ('evidence','test'):
            if not (X/row[field]).is_file():raise ValueError(row)
    table(out/'edges.csv',links,a.verify)
    s.configure()
    s.FIGS=out
    for tag,builder,title in [('map',flow,'从公式单项到按图选择'),('peaks',peaks,'统一对照下的两种峰值'),
                              ('intervals',paired,'P61 相对两种对照的配对区间')]:
        print(tag,s.display(builder(),tag,title,verify=a.verify,preview=a.preview))
if __name__=='__main__':
    main()

