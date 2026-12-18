"""P63 compare full rectangles and paired reversals."""
from argparse import ArgumentParser
from io import BytesIO
import csv
from pathlib import Path
import numpy as np
import plots6 as s
from plots6 import plt
from common6 import R,load,hashfile,sha,digest,require

OUT=Path(__file__).parent/'results'
def chart():
    receipt=load(R/'extension/separate_gates/summary.json')
    rep=receipt['report']
    f=OUT/'criterion.csv'
    require(receipt['stamp']==digest(rep) and hashfile(f)==rep['tables']['criterion']['sha256'],'P63 criteria')
    with f.open()as stream:rows=list(csv.DictReader(stream))
    fig,axes=plt.subplots(1,2,figsize=(14,6.55))
    fig.subplots_adjust(left=.135,right=.97,top=.72,bottom=.26,wspace=.18)
    s.heading(fig,'把两张边界图恢复为中央门动作，错开两门的优势还在吗？','E006     /     P63     ·     两个风险背景全窗同抽取交')
    for j,(a,panel)in enumerate(zip(axes,('primary','public'))):
        z=np.array([[int(r[k])/20 for k in ('AA','AB','BA','BB','all')] for r in rows if r['panel']==panel])
        a.set_title(('原 24 项','加六个固定动作')[j]+'    ·    三库最低保持率（%）',fontsize=11.6,loc='left',pad=13)
        a.imshow(z,vmin=45,vmax=59,cmap='BrBG',aspect='auto')
        a.set_xticks(range(5),['AA','AB','BA','BB','全范围'])
        if j==0:a.set_yticks(range(4),['原分派','恢复低侧一图','恢复高侧一图','两图都恢复'])
        else:a.set_yticks([])
        from matplotlib.patches import Rectangle
        for (u,v),x in np.ndenumerate(z):
            a.text(v,u,f'{x:.2f}',fontsize=11,ha='center',va='center',color=s.INK if 48<x<55 else 'white')
            if x==z[u,:4].max():
                a.add_patch(Rectangle((v-.48,u-.48),.96,.96,linewidth=2,edgecolor=s.ORANGE,facecolor='none'))
    fig.text(.085,.135,'首字母为低侧窗，次字母为高侧窗。A 为 [0.433, 0.438]，B 为 [0.435, 0.440]。橙框为每行最优。',fontsize=10.5,color=s.INK)
    fig.text(.085,.071,'全范围为 [0.433, 0.440] 的两门直积。固定恢复仅用于诊断，每库 2,000 次重抽，边界图都在 MVTec。',fontsize=9.5,color=s.MUTE)
    return fig


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('--preview',action='store_true')
    a.add_argument('--verify',action='store_true')
    arg=a.parse_args()
    s.configure()
    fig=chart()
    dest=R/'tmp/p63-comparison' if arg.preview else OUT
    dest.mkdir(parents=True,exist_ok=True)
    buf=BytesIO()
    fig.savefig(buf,format='svg',metadata={'Date':None,'Creator':'VTC Research / E006'})
    f=dest/'comparison.svg'
    raw=buf.getvalue()
    if arg.verify or f.exists():require(f.read_bytes()==raw,'P63 identical chart')
    else:
        with f.open('xb')as fp:fp.write(raw)
    if arg.preview:fig.savefig(f.with_suffix('.png'),dpi=110)
    print('P63',sha(raw))
    plt.close(fig)
