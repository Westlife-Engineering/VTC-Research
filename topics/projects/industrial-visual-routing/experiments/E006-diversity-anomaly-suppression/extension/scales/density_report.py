"""Read all signed neighbour traces. Keep the varying bank width explicit."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import plots6 as style
from plots6 import plt,np,Line2D
from common6 import R,run_dir,require,load,hashfile,digest
from analysis6 import checked_csv

OUT=Path(__file__).resolve().parent/'results'
FAMILY=('A1','D1')


def data():
    folder=run_dir('normal-neighbor-density')
    rec=load(folder/'accepted.json')
    require(rec['evidence_sha256']==digest({k:v for k,v in rec.items() if k not in ('sealed','evidence_sha256')})
            and rec['shared_rows']==17752 and not rec['shared_order_mismatches'],'density receipt')
    for k,r in rec['raw'].items():
        require(hashfile(folder/(k+'.csv'))==r['sha256'],'source table')
    joined=defaultdict(list)
    with (folder/'scan.csv').open() as f:
        for r in csv.DictReader(f):
            joined[r['family'],r['id']].append([int(r[k]) for k in
                   ['n_bank','neighbors','endpoint_different_cells','endpoint_same_order','st_different_cells']])
    require(len(joined)==1752,'density scope')
    all_levels=defaultdict(list)
    details=defaultdict(list)
    for (family,_),rows in joined.items():
        x=np.asarray(rows)
        n=x[0,0]
        k=x[:,1]
        left=x[:,2]
        require(np.all(np.diff(k)>0) and (x[:,0]==n).all() and k[-1]==n and
                not left[-1] and x[-1,3] and n in (6336,17856),'invalid trajectory')
        last=lambda mask: int(k[np.flatnonzero(mask)[-1]+1]) if mask.any() else int(k[0])
        first_set=last(left!=0)
        first_order=last(x[:,3]==0)
        details[family,n].append([n-first_set,n-first_order,int((np.diff(left)>0).sum()),
            int(((left==0)&(k<first_set)).any()),int(((x[:,3]==1)&(k<first_order)).any())])
        for i,(_,v,dist,same,st) in enumerate(x):
            terms=[dist,same,int(dist==0),st,int(v>=first_set),int(v>=first_order)]
            for axis,z in [('count',v),('missing',n-v),('fraction_32',round(v*32/n))]:
                if axis=='fraction_32' and (z<1 or v!=n*z//32):
                    continue
                all_levels[family,axis,z].append(terms)
    summary=[]
    for (family,axis,v),values in sorted(all_levels.items()):
        if len(values)!=876:
            continue
        arr=np.asarray(values)
        summary.append(dict(family=family,axis=axis,value=v,images=len(arr),from_full=arr[:,0].mean(),
                  same_order=arr[:,1].sum(),same_set=arr[:,2].sum(),from_st=arr[:,3].mean(),
                  suffix_set=arr[:,4].sum(),suffix_order=arr[:,5].sum()))
    stats=[]
    for (family,n),values in sorted(details.items()):
        a=np.asarray(values)
        stats.append(dict(family=family,n=int(n),images=len(a),set_p50=np.median(a[:,0]),
             order_p50=np.median(a[:,1]),any_distance_rise=int((a[:,2]>0).sum()),
             rise_p50=np.median(a[:,2]),set_left_after_arrival=int(a[:,3].sum()),
             order_left_after_arrival=int(a[:,4].sum())))
    return summary,stats


def draw(tab):
    fig,axs=plt.subplots(1,3,figsize=(14.,5.95))
    fig.subplots_adjust(left=.062,right=.97,top=.71,bottom=.253,wspace=.29)
    style.heading(fig,'平均距离与残差方向，扩大近邻数后的选格路径不同',
        'E006     /     P8     /     同产品逐图留一，876 张正常参考图     /     192 行')
    palette=[('A1',style.BLUE,'平均距离 A1'),('D1',style.ORANGE,'残差方向 D1')]
    fig.legend(handles=[Line2D([],[],color=c,lw=2,marker='o',ms=4,label=s) for _,c,s in palette]+
        [Line2D([],[],color=style.INK,ls='--',label='右图虚线为同次序')],
        frameon=False,ncol=3,loc='center',bbox_to_anchor=(.5,.796))
    for f,col,_ in palette:
        for j,axis in enumerate(['count','fraction_32','missing']):
            ax=axs[j]
            items=[r for r in tab if r['family']==f and r['axis']==axis and
                   (axis!='missing' or r['value']<=128)]
            x=[r['value'] for r in items]
            y=[r[['from_st','from_full','same_set'][j]] for r in items]
            ax.plot(x,y,c=col,lw=2,marker='o',ms=3)
            if j==2:
                ax.plot(x,[r['same_order'] for r in items],c=col,ls='--',lw=1.7)
    for j,ax in enumerate(axs):
        ax.grid(axis='y')
        ax.set_title(['与 ST 不同的格数','与用完全部近邻时不同的格数','与用完全部近邻时相同的图数'][j],fontsize=11.5,pad=10)
        ax.set_xlabel(['近邻数 k','k 占可用库宽 N 的比例','还差 N − k 个近邻'][j],labelpad=7)
        ax.set_ylim(bottom=0)
    axs[0].set_xscale('log',base=2)
    ticks=[1,4,16,64,256,1024,4096]
    axs[0].set_xticks(ticks,[str(k) for k in ticks])
    axs[1].set_xticks([1,8,16,24,32],['1/32','1/4','1/2','3/4','1'])
    axs[2].set_xscale('symlog',base=2,linthresh=1)
    ticks=[0,1,2,4,8,16,32,64,128]
    axs[2].set_xticks(ticks,[str(k) for k in ticks])
    axs[2].set_xlim(160,-.1)
    axs[2].minorticks_off()
    fig.text(.032,.102,'仅比较两种库宽均覆盖的档位。12 张 toothbrush 图的库宽 N 为 6,336，其余 864 张为 17,856。格数按图平均，每图只计入一次。',fontsize=10,color=style.MUTE)
    fig.text(.032,.046,'同次序要求每一步选中相同的格。同集合只要求 192 个行号相同。连线连接已扫描的点，不代表未测整数或语言性能。',fontsize=10,color=style.MUTE)
    return fig


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--preview',action='store_true')
    arg=cli.parse_args()
    style.configure()
    style.FIGS=OUT/'figures'
    tab,stats=data()
    if not arg.preview:
        print(checked_csv(OUT/'density_pooled.csv',tab,arg.verify))
        print(checked_csv(OUT/'density_reversal.csv',stats,arg.verify))
    print(*stats,sep='\n')
    print(style.display(draw(tab),'density','E006 P8',arg.verify,R/'tmp/scales' if arg.preview else None))
