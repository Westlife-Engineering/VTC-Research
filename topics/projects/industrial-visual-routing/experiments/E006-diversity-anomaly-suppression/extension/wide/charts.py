"""P10. Development quality versus actual changes to the 192 selected rows."""
from pathlib import Path
import argparse

import plots6 as st
from plots6 import R,plt,csv_rows,require,np,Line2D

OUT=Path(__file__).resolve().parent/'results'
DESIGN=[('D1','残差近邻数'),('A1','距离近邻数'),('lambda','异常权重 λ'),
        ('fixed','固定 β'),('linear','线性 β 终值')]


def short(r):
    if r['value']=='pure_A':
        return '纯 A'
    if r['value']=='global_mean':
        return '全库'
    x=float(r['value'])
    for k in (256,16,8,4,2):
        if x==1/k:
            return f'1/{k}'
    return f'{x:g}'


def draw(rows):
    fig,axs=plt.subplots(5,3,figsize=(16.8,14.8))
    fig.subplots_adjust(left=.094,right=.978,top=.872,bottom=.073,wspace=.21,hspace=.68)
    st.heading(fig,'把参数推至远端，语言读出和保留集合是否同时趋稳',
        'E006     /     P10       ·       KSDD2 开发集 631 张       ·       192 行，单次原始回答')
    style=[('既有读出',st.TEAL,'o'),('本轮新增',st.ORANGE,'o'),('相对前一档换格',st.INDIGO,'s'),
           ('相对末档换格',st.PURPLE,'D')]
    fig.legend(handles=[Line2D([],[],marker=m,color=c,lw=0 if j<2 else 1.5,ms=5,label=n)
        for j,(n,c,m) in enumerate(style)],ncol=4,frameon=False,loc='center',bbox_to_anchor=(.5,.918))
    for i,(axis,label) in enumerate(DESIGN):
        for j,(metric,title) in enumerate([('ap','AP  /  %'),('auroc','AUROC  /  %'),('ap','平均换格数  /  192')]):
            ax=axs[i,j]
            data=sorted([v for v in rows if v['axis']==axis and v['metric']==metric],key=lambda r:int(r['index']))
            idx=np.arange(len(data))
            require(len(data)>6 and [int(v['index']) for v in data]==idx.tolist(),'incomplete support')
            ax.grid(axis='y')
            ax.set_axisbelow(True)
            if j<2:
                y=100*np.array([float(r['observed']) for r in data])
                ax.axhspan(y.max()-.5,y.max(),color='#d9eee9',zorder=-2)
                ax.axhline(y[0]-100*float(data[0]['vs_ST']),ls='--',lw=1,color=st.MUTE)
                ax.plot(idx,y,color=st.INK,lw=1.3)
                for new,color in [('new',st.ORANGE),('old',st.TEAL)]:
                    mask=np.array([r['source']==new for r in data])
                    ax.scatter(idx[mask],y[mask],s=23,c=color,zorder=3)
            else:
                for h,col,m in [('previous',st.INDIGO,'s'),('last',st.PURPLE,'D')]:
                    ax.plot(idx,[float(r['changed_cells_'+h]) for r in data],marker=m,color=col,lw=1.65,ms=3.)
            if not j:
                ax.set_ylabel(label,labelpad=9)
            if not i:
                ax.set_title(title,fontsize=12,pad=11)
            ax.margins(y=.13,x=.03)
            ticks=list(range(0,len(data),2 if len(data)>13 else 1))
            if ticks[-1]!=len(data)-1:
                ticks.append(len(data)-1)
            ax.set_xticks(ticks,[short(data[t]) for t in ticks],rotation=43,fontsize=8,ha='right')
    fig.text(.064,.017,'横轴按实测点等距排列。淡绿带为距本轴最高值 0.5 个百分点内，虚线为 ST。首档对自身换格为零。全库均值和纯 A 单独列为末端参照。',color=st.MUTE)
    return fig


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--preview',action='store_true')
    args=ap.parse_args()
    rows=csv_rows(OUT/'curves.csv')
    require(sum(1 for r in rows if r['source']=='new')==96,'wrong number of arms')
    st.configure()
    st.FIGS=OUT/'figures'
    print(st.display(draw(rows),'wide','E006 P10 curves',args.verify,R/'tmp/wide' if args.preview else None))
