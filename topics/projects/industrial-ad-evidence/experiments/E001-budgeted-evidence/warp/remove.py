"""Z06. Exact union of true-position cells across three grids in source coordinates."""
from math import comb
import numpy as np
from common import expired,save
from scorecard import dump_metrics,metric,parents,read,table
from warp.raster import cells
from warp.score import load,project,labels,samples,P,D

ARMS=("uniform","stable","opposite")


def material(g,rows):
    # Build a piecewise-constant overlay of all 14x14 partitions.
    geometry={k:cells(g[k]) for k in ARMS}
    edges=[np.unique(np.concatenate([a[i] for a,_ in geometry.values()])) for i in range(2)]
    area=np.outer(*[np.diff(v) for v in edges]).ravel()
    assert abs(area.sum()-1)<1e-12
    hit=np.zeros((len(rows),len(area)),bool)
    ownership={};full={}
    for k in ARMS:
        b,total=geometry[k]
        ids=[np.searchsorted(e,ticks[:-1],side="right")-1 for e,ticks in zip(b,edges)]
        ix=(14*ids[0][:,None]+ids[1][None,:]).ravel()
        assert abs(np.bincount(ix,weights=area,minlength=196)-total).max()<1e-12
        _,counts,_,_=project(rows,g[k])
        hit |= (counts>0)[:,ix]
        ownership[k]=ix
        full[k]=counts>0
    common=hit@area
    assert common.min()>0 and common.max()<.99
    inside={}
    for k,ix in ownership.items():
        shared=np.stack([np.bincount(ix,weights=area*mask,minlength=196) for mask in hit])
        total=geometry[k][1]
        assert abs(shared.sum(1)-common).max()<1e-12
        assert abs((shared-total)[full[k]]).max()<1e-12
        inside[k]=total,shared
    return common,inside


def exterior(x,weights):
    order=np.argsort(-x,axis=1,kind="stable")
    ranked=weights[:,order]
    before=np.cumsum(ranked,axis=-1)-ranked
    take=np.clip(.01-before,0,ranked)
    assert abs(take.sum(-1)-.01).max()<1e-11
    return (take*np.take_along_axis(x,order,axis=1)).sum(-1).T/.01


def metrics(a,b,m):
    # queries x masks, negatives x masks
    tbl=np.array([comb(j,m)/comb(len(b),m) for j in range(len(b)+1)])
    value=tbl[(a[:,None,:]>b[None,:,:]).sum(1)]
    diag=value.diagonal()
    expected=(value.sum(1)-diag)/(len(diag)-1)
    return diag.mean(),expected.mean()


def main():
    z05,z03,geometry,*runs=parents()
    assert read(z05)["parent"]==z03 and read(z03)["inputs"]==runs
    grids=read(geometry,"grid.json")
    records=[];drops=[];footprints=[]
    cache={run:load(run,geometry)[2] for run in runs}
    for p in P:
        _,rows=samples(p)
        pos,neg,tiny=labels(rows)
        t=pos[tiny]
        g={k:np.array(grids[p][k]) for k in ARMS}
        a,inside=material(g,[rows[i] for i in t])
        footprints.append(dict(product=p,n=len(a),mean=a.mean(),min=a.min(),max=a.max()))
        for run in runs:
            expired()
            model=read(run)["model"]
            maps=cache[run]
            original=read(z03,f"{model}-{p}.json")["scores"]
            minus={}
            for k in ARMS:
                x=maps[p,k][:,D.index(20)].astype(float)
                area,shared=inside[k]
                full=np.array(original[f"20.area.{k}"])
                assert abs(exterior(x,area[None,:])[:,0]-full).max()<1e-10
                whole=np.broadcast_to(full[:,None],(len(full),len(t)))
                inner=(x@shared.T)/a
                left=exterior(x,np.maximum(0,area-shared))
                for mode,q,r in [("full",whole,whole),("outside",left,left),("inside",inner,inner),
                                 ("omit_pos",left,whole),("omit_neg",whole,left)]:
                    for m in (1,4,14):
                        own,other=metrics(q[t],r[neg],m)
                        records.append(dict(model=model,product=p,arm=k,mode=mode,m=m,own=own,other=other,specific=own-other))
                win=full[t,None]>full[neg]
                counts=win.sum(1)
                tbl=np.array([comb(i,14)/comb(len(neg)-1,14) for i in range(len(neg))])
                minus[k]=tbl[counts[:,None]-win.astype(int)].mean(0)
            for k in ARMS[1:]:
                v=minus[k]-minus["uniform"]
                drops.append(dict(model=model,product=p,arm=k,n=len(v),minimum=v.min(),mean=v.mean(),
                                  maximum=v.max(),positive=int(sum(v>1e-12))))
    totals=[]
    index={(v["model"],v["product"],v["arm"],v["mode"],v["m"]):v for v in records}
    for model in ("7B","3B"):
        for k in ARMS:
            for mode in ("full","outside","inside","omit_pos","omit_neg"):
                for m in (1,4,14):
                    d=dict(model=model,arm=k,mode=mode,m=m)
                    for label in ("own","other","specific"):
                        def values(key):
                            return np.array([index[model,p,key,mode,m][label] for p in P])
                        val=values(k)
                        diff=val-values("uniform")
                        d[label]=val.mean()
                        d["delta_"+label]=diff.mean()
                        if label=="own":
                            off=(diff.sum()-diff)/5
                            d.update(positive=int(sum(diff>1e-12)),drop_min=off.min(),drop_max=off.max())
                    totals.append(d)
                    if m==14:
                        print(model,k,mode,*(round(d[j],4) for j in ("own","other","delta_own","delta_other")))
    table("z06-product.csv",records)
    table("z06-total.csv",totals)
    table("z06-delete.csv",drops)
    table("z06-area.csv",footprints)
    dump_metrics([metric("Z06","six-dev",d["model"]+"."+d["arm"],"exterior_m14",d["own"],"fraction","z06-total.csv")
                  for d in totals if d["mode"]=="outside" and d["m"]==14])
    save("summary.json",dict(parent=z05,inputs=runs,products=P,tiny=213,arms=ARMS,depth=20,
                             mask="Union of source cells occupied in any of the three grids, exact overlap",
                             caveat="Retrospective only. Global attention has already mixed pixels."))


if __name__=="__main__":
    main()
