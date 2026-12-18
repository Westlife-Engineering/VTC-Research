"""Threshold profiles from product randomization to the observed G-U difference."""
import argparse
from pathlib import Path
import plots6 as style
from plots6 import Line2D, np, plt, csv_rows, require, R
OUT=Path(__file__).resolve().parent/'results'
COLORS=(style.ORANGE,style.INDIGO,style.TEAL,style.INK)
LABELS=('同频随机','恢复二分类数量','再恢复异常子类数量','恢复原分配')


def plot():
    data=[r for r in csv_rows(OUT/'thresholds.csv') if r['kind']=='actual']
    cats=list(dict.fromkeys(r['category'] for r in data))
    fig,axs=plt.subplots(3,3,figsize=(14.5,10.8),sharex=True)
    fig.subplots_adjust(left=.076,right=.98,top=.815,bottom=.115,wspace=.185,hspace=.3)
    style.heading(fig,'恢复正常与异常的触发数量后，部分产品的排序优劣已反转',
                  'E006     /     P14c     /     异图胜率 G 减均值 U     /     AUROC 差，百分点     /     同一阈值对 8 种风险等权')
    for j,(ax,cat) in enumerate(zip(axs.flat,cats,strict=True)):
        line=[r for r in data if r['category']==cat]
        require(len(line)==33,'incomplete')
        x=np.arange(len(line))
        ax.axhline(0,c=style.MUTE,lw=.9)
        ax.axvspan(10.73,25.27,color=style.SEA,zorder=-4)
        ax.set_title(cat,loc='left',fontsize=11)
        ax.grid(axis='y')
        values=np.zeros_like(x,dtype=float)
        for k,s in enumerate(('random_product','mean_class','mean_subtype','mean_within')):
            values+=np.array([float(r['auroc_'+s])*100 for r in line])
            ax.plot(x,values.copy(),lw=[1.45,2.3,1.6,1.3][k],linestyle=['-','-','--','-'][k],c=COLORS[k])
        require(np.allclose(values,[float(r['auroc_native_observed'])*100 for r in line],atol=1.e-10,rtol=0),
                'broken sum')
        ax.set_xlim(-.4,32.4)
        ticks=[0,4,7,11,15,19,25,29,32]
        ax.set_xticks(ticks,[f"{float(line[t]['t']):g}" for t in ticks])
        if j%3==0:
            ax.set_ylabel('AUROC 差')
    fig.legend(handles=[Line2D([],[],lw=1.9,c=c,label=t,ls='--' if i==2 else '-')
                    for i,(c,t) in enumerate(zip(COLORS,LABELS))],loc='center',ncol=4,frameon=False,
               bbox_to_anchor=(.5,.879))
    fig.text(.035,.055,'横轴按 33 个阈值档等距绘制，绿色区域为 1 ≤ t ≤ 3。各产品分别定纵轴。第二、三条线可能重合。0 线以上表示 G 的 AUROC 更高。',fontsize=10,color=style.MUTE)
    fig.text(.035,.023,'仅用于解释既有测试分数。恢复类别触发数量的对照用到测试真值，不能用于预测。前两个产品来自 VisA，其余来自 MVTec AD。',fontsize=10,color=style.MUTE)
    return fig


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--verify',action='store_true')
    a.add_argument('--preview',action='store_true')
    q=a.parse_args()
    style.configure()
    style.FIGS=OUT/'figures'
    print(style.display(plot(),'by_class','E006 P14c G-U',q.verify,R/'tmp/label_diagnostic' if q.preview else None))
