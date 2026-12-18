"""P21 static signed decomposition and direction-transfer charts."""
from pathlib import Path
import argparse
import plots6 as ft
from plots6 import plt,np,csv_rows,hashfile,R,require,Patch,Line2D
from common6 import load,ROOT

OUT=Path(__file__).resolve().parent/'results'
DATA=OUT/'overview'
DS=('VisA','MVTec','KSDD2')
COLOR=(ft.TEAL,ft.ORANGE,ft.INDIGO)
ARM=('CT4144','CT4153','CT4234','CT4411','CT4515','CT4530','SC1497','SC1769','SC1821','SC2083')


def chart_data(ds):
    meta=load(OUT/'stats'/ds/'accepted.json')
    rec=meta['arrays']['contrasts.npy']
    require(hashfile(ROOT/rec['path'])==rec['sha256'],'interval receipt')
    a=meta['axes']
    m=a['metric'].index('ap' if ds=='KSDD2' else 'micro_tp')
    kinds=[a['contrast'].index(k) for k in ('normal','other','W-L')]
    ids={k:i for i,k in enumerate(a['switch'])}
    xx=np.load(ROOT/rec['path'],mmap_mode='r',allow_pickle=False)[m,kinds]
    return xx*(100. if ds=='KSDD2' else 1.),ids


def contribution():
    fig,axes=plt.subplots(1,3,figsize=(13.6,7.6))
    fig.subplots_adjust(top=.786,left=.109,right=.98,bottom=.137,wspace=.155)
    ft.heading(fig,'同样增加微小检出，正常回答均值能解释多少？','E006    /    P21      固定门控    ·    相对固定低端的变化')
    y=np.arange(len(ARM))
    for j,d in enumerate(DS):
        ax=axes[j]
        vals,ix=chart_data(d)
        p=vals[:,[ix[k] for k in ARM]]
        for a in range(0,len(y),2):
            ax.axhspan(a-.48,a+.48,color='#f4f7f9',zorder=0)
        ax.axvline(0,color='#889da9',lw=.85,zorder=1)
        for i,c in enumerate(COLOR):
            q=p[i]
            z=y+(i-1)*.229
            ax.hlines(z,q[:,1],q[:,2],colors=c,lw=1.25)
            ax.scatter(q[:,0],z,c=c,s=21,edgecolors='white',linewidths=.4,zorder=4)
        ax.set_yticks(y,ARM if j==0 else ['']*len(y),fontsize=10)
        ax.set_ylim(len(y)-.45,-.53)
        ax.set_title(d+'   ·   '+('AP 变化（百分点）' if j==2 else '微小检出变化（张）'),pad=12,fontsize=11)
        ax.grid(axis='x')
    fig.legend(handles=[Line2D([],[],marker='o',lw=1,color=c,label=k)for k,c in
                zip(('正常均值贡献','其余贡献','真实切换总变化'),COLOR,strict=True)],
               frameon=False,ncol=3,loc='upper right',bbox_to_anchor=(.984,.871))
    fig.text(.032,.038,'短线给出逐项 95% 区间。两项贡献用两种加入顺序等权计算，点估计之和等于总变化。区间不能相加。三库横轴独立。',color=ft.MUTE)
    return fig


def transfer():
    fig,ax=plt.subplots(1,3,figsize=(13.3,6.6))
    fig.subplots_adjust(top=.753,left=.16,right=.98,bottom=.155,wspace=.17)
    ft.heading(fig,'用 KSDD2 正常图选择切换方向','E006    /    P21      正反配对    ·    将正常均值较高的端点放在高风险分支')
    rows=csv_rows(DATA/'prediction.csv')
    names=['full','P4.grid','P4.D','P4.A','P4.lambda','P4.beta','P4.C','P4.activation','P8.risk','P8.spread']
    labels=['全部去重','五项网格','只改 D','只改 A','只改 λ','只改 β','只改 C','启用或关闭','单轴 · 风险','单轴 · 离散度']
    for k,d in enumerate(DS):
        group={r['group']:r for r in rows if r['dataset']==d and float(r['K_epsilon'])==0}
        t=ax[k]
        for i,n in enumerate(names):
            r=group[n]
            z=int(r['assigned'])
            values=(int(r['wins']),int(r['incomparable_or_tied']),int(r['losses']))
            require(sum(values)==z and z,'pairs')
            offset=0.
            for j,(a,col) in enumerate(zip(values,(ft.TEAL,'#e2e9ee',ft.ORANGE),strict=True)):
                width=a*100/z
                t.barh(i,width,left=offset,color=col,height=.68)
                if width>11.5:
                    t.text(offset+width/2,i,f'{width:.0f}',color=ft.INK if j==1 else 'white',
                           fontsize=9,ha='center',va='center')
                offset+=width
        t.set_yticks(range(len(names)),[v+'  '+group[n]['assigned'] for n,v in zip(names,labels,strict=True)] if k==0 else ['']*len(names))
        t.set_xticks([0,25,50,75,100],['0','25','50','75','100%'])
        t.set_ylim(len(names)-.43,-.6)
        t.set_xlim(0,100)
        t.set_title(d+('   ·   同产品 AP' if k==2 else '   ·   三项共同条件'),fontsize=11,pad=13)
    fig.legend(handles=[Patch(fc=c,label=s)for s,c in [('预测方向胜',ft.TEAL),('互有得失或持平','#e2e9ee'),('反向胜',ft.ORANGE)]],
        frameon=False,ncol=3,loc='upper right',bbox_to_anchor=(.984,.86))
    fig.text(.032,.043,'行名旁为可定向的有向对组数。正反共用门限，含所有可配对的边界对照。部分行交叠。KSDD2 与正常参考同产品，跨库迁移看左两列。',color=ft.MUTE)
    return fig


def weight():
    fig,ax=plt.subplots(1,3,figsize=(13.2,5.6))
    fig.subplots_adjust(top=.716,left=.07,right=.978,bottom=.22,wspace=.184)
    ft.heading(fig,'低端固定为通用多样性，高端逐步增加异常权重','E006    /    P21      原始多样性与异常项    ·    不启用覆盖抑制')
    rows=sorted((r for r in csv_rows(DATA/'switches.csv') if r['p8_axis']=='lambda'and
        r['gate']=='risk' and r['low']=='V'),key=lambda r:float(r['end']))
    x=np.arange(len(rows))
    for k,d in enumerate(DS):
        t=ax[k]
        vals,ix=chart_data(d)
        p=vals[:,[ix[r['arm']]for r in rows]]
        t.axhline(0,lw=.9,color=ft.MUTE)
        for m,c in enumerate(COLOR):
            raw=p[m]
            t.plot(x,raw[:,0],c=c,lw=1.8,marker='o',markersize=4)
            if m==1:
                h=(raw[:,3]>0)
                t.scatter(x[h],raw[h,0],s=62,facecolors='none',edgecolors=c,zorder=3)
        t.set_title(d+'   ·   '+('AP 变化（百分点）'if k==2 else '微小检出变化（张）'),pad=12,fontsize=11)
        t.set_xticks(x,[f"{float(r['end']):g}"for r in rows],rotation=40,ha='right',fontsize=8)
        t.grid(axis='y')
    fig.legend(handles=[Line2D([],[],marker='o',lw=1,color=c,label=k)for k,c in
            zip(('正常均值贡献','其余贡献','真实切换总变化'),COLOR,strict=True)],
            frameon=False,ncol=3,loc='upper right',bbox_to_anchor=(.984,.835))
    fig.text(.032,.044,'横轴为高端 λ，按实测档位等距排列。橙圈表示该库该指标的其余贡献在全体可算切换的同时区间内仍为正。低端 λ = 0。',color=ft.MUTE)
    return fig


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    ft.configure()
    ft.FIGS=OUT/'figures'
    for fn in (contribution,transfer,weight):
        print(ft.display(fn(),fn.__name__,'E006 P21 '+fn.__name__,a.verify,R/'tmp/centering' if a.preview else None))
