"""DINO60c1. Original sensor axes and support, without model outputs for selection."""
import numpy as np
from common import expired,save
from crossdata.records import LOCK,V03,samples
from roles.data import load_rgb
from scorecard import parents,read,table
from shiftlight.score import load
from vten.maskaudit import masks

P="sheet_metal"
H,W=1056,4224
SHAPES={"square":(56,56),"native":(28,112),"reverse":(112,28)}

def bins(truth,nh,nw):
    y,x=np.divmod(truth,W)
    return ((2*y+1)*nh//(2*H))*nw+(2*x+1)*nw//(2*W)

def axis(truth):
    y,x=np.divmod(truth,W)
    xy=np.stack([x,y],1).astype(float)
    vals,vec=np.linalg.eigh(np.cov(xy.T,bias=True))
    dx,dy=vec[:,1]
    s=np.abs(vec).sum(0)
    spread=np.ptp(xy@vec,axis=0)+s
    return dict(area=len(x),units=len(x)*3136/(H*W),box_h=np.ptp(y)+1,box_w=np.ptp(x)+1,
                angle=np.rad2deg(np.arctan2(abs(dy),abs(dx))),length=spread[1],thickness=spread[0],
                axis_ratio=np.sqrt((vals[1]+1/12)/(vals[0]+1/12)))

def main():
    v03,job,geo=parents()[:3]
    assert v03==V03 and read(job)["manifest"]==read(geo)["manifest"]==LOCK
    d=load(geo,P)
    refs,rows=samples(P)
    for row in refs+rows:
        expired()
        assert load_rgb(row).size==(W,H)
    assert (int(d["height"]),int(d["width"]),int(d["k"]))==(H,W,8712)
    take=d["take"]
    assert take.shape==(19,6) and sorted(take.ravel())==list(range(114))
    assert np.array_equal(take[:,0],np.nonzero(d["lights"]=="regular")[0]) or set(take[:,0])==set(np.nonzero(d["lights"]=="regular")[0])
    ax=[];geometry=[]
    for j,order in enumerate(take):
        if not d["y"][order[0]]:
            continue
        reg=masks(rows[16+order[0]])
        for i in order:
            truth=masks(rows[16+i])
            key=dict(scene=j,light=d["lights"][i],tiny=int(d["tiny"][i]))
            ax.append(dict(**key,same=int(np.array_equal(reg,truth)),**axis(truth)))
            for mode,(nh,nw) in SHAPES.items():
                a=np.bincount(bins(truth,nh,nw),minlength=3136)
                b=np.bincount(bins(truth,nh//2,nw//2),minlength=784)
                geometry.append(dict(**key,mode=mode,ph=H/nh,pw=W/nw,patches=(a>0).sum(),
                    cells=(b>0).sum(),patch_peak=a.max()/len(truth),cell_peak=b.max()/len(truth)))
    table("axes.csv",ax);table("footprint.csv",geometry)
    save("summary.json",dict(manifest=LOCK,source=job,geo=geo,height=H,width=W,shapes=SHAPES,
        verified=len(refs+rows),n=len(take),tiny=int(d["tiny"][take[:,0]].sum()),positive=len(ax)//6))

if __name__=="__main__":
    main()
