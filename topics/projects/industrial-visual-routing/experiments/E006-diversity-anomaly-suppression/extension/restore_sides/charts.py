"""Compare two independent restorations on a common scale, with exchange support."""
import argparse
from pathlib import Path
import plots6 as style
from plots6 import Line2D, np, plt, csv_rows, require, R

OUT=Path(__file__).resolve().parent/'results'
NAMES=('subtype', 'p3_2', 'p3_4', 'p3_8', 'p3_16', 'p3_32')
COLOR=(style.TEAL,style.INDIGO,style.MUTE)


def plot():
    rows=[r for r in csv_rows(OUT/'by_product.csv')
          if r['changed']=='1' and r['window']=='center' and r['kind']=='actual']
    switch={(r['category'],r['stratum']):r for r in csv_rows(OUT/'exchangeability.csv')
            if r['window']=='center'}
    cats=list(dict.fromkeys(r['category'] for r in rows))
    fig,axes=plt.subplots(3,3,figsize=(14.3,10.7),sharey=True)
    fig.subplots_adjust(left=.073,right=.979,top=.819,bottom=.118,wspace=.135,hspace=.378)
    style.heading(fig,'恢复异常图与正常图的选择，六个产品给出相反方向',
         'E006     /     P14e     /     真实回答     /     G 减 U     /     中心 120 点等权，AUROC 变化（百分点）')
    fig.legend(handles=[Line2D([],[],lw=2,c=c,label=z,ls='--' if i==2 else '-',
                   marker='o' if i<2 else None,markersize=5) for i,(c,z) in enumerate(zip(COLOR,
                      ('异常侧贡献','正常侧贡献','总变化')))],loc='center',ncol=3,frameon=False,bbox_to_anchor=(.49,.88))
    for j,(ax,cat) in enumerate(zip(axes.flat,cats,strict=True)):
        data=[r for r in rows if r['category']==cat]
        require(tuple(r['stratum'] for r in data)==NAMES,'wrong bins')
        x=np.arange(6)
        ax.set_title(cat,loc='left',fontsize=11.4)
        ax.axhline(0,color=style.MUTE,lw=.9)
        ax.set_xticks(x,['仅类别','2','4','8','16','32'])
        ax.set_ylim(-.78,.805)
        ax.set_xlim(-.33,5.25)
        ax.set_yticks([-.6,-.3,0,.3,.6])
        ax.grid(axis='y')
        for i,key in enumerate(('anomaly_mean','normal_mean','total')):
            y=100*np.array([float(v[key]) for v in data])
            ax.plot(x,y,lw=1.8 if i<2 else 1.2,c=COLOR[i],ls='--' if i==2 else '-',zorder=3-i)
            if i<2:
                rate=[float(switch[cat,b][key.split('_')[0]+'_expected_switch']) for b in NAMES]
                ax.scatter(x,y,s=300*np.array(rate),edgecolor='white',linewidth=.53,c=COLOR[i],zorder=5)
        if j%3==0:
            ax.set_ylabel('AUROC 变化')
    fig.text(.036,.055,'首档只固定正常、微小异常与其他异常的高档数，后五档叠加 P3 风险分层。圆点面积正比于该侧的期望换档率。两侧贡献为两种恢复次序的均值。',fontsize=10,color=style.MUTE)
    fig.text(.036,.022,'各产品共用纵轴。高低端点相同的 19 个产品差值为零。分组使用已见测试标签，点数和分层数不能当作独立样本量。',fontsize=10,color=style.MUTE)
    return fig


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--verify',action='store_true')
    a.add_argument('--preview',action='store_true')
    q=a.parse_args()
    style.configure()
    style.FIGS=OUT/'figures'
    print(style.display(plot(),'sides','E006 P14e sides',q.verify,R/'tmp/restore_sides' if q.preview else None))
