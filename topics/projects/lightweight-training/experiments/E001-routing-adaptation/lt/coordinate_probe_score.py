"""Paired, product-resampled analysis of frozen full-frame coordinate readouts."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import coordinate_probe as probe, coordinate_probe_replay as replay
from .locks import digest

DRAWS=10000


def metrics(raw,n,inner):
    """One scalar per image per metric. H16 is scored per subpatch, without pooling."""
    pos=probe.coordinates(n)
    m=pos["inner"] if inner else np.ones(n*n,bool)
    count=raw.shape[2]//(n*n)
    assert raw.shape[1:]==(2,n*n*count,4 if count==4 else 2) and count in (1,4)
    use=np.repeat(m,count)
    coords={k:np.repeat(x[m],count,axis=0) for k,x in pos.items() if k!="inner"}
    oriented=np.tile([[-1,-1],[1,-1],[-1,1],[1,1]],(int(m.sum()),1))
    def measure(p):
        xy=p[:,:,:2]
        mean=lambda a:a.mean((1,2))
        v={}
        for key in ("G","L","R","swap"):
            t=coords[key]
            v[key+"_mse"]=mean((xy-t)**2)
            v[key+"_mae"]=mean(abs(xy-t))
            if key in ("G","L"):
                v[key+"_quad"]=((xy*t)>0).all(2).mean(1)
                for j,axis in enumerate("xy"):
                    v[key+"_dir_"+axis]=(xy[:,:,j]*t[:,j]>0).mean(1)
        v["prefer_G"]=v["L_mse"]-v["G_mse"]
        v["prefer_block"]=v["swap_mse"]-v["G_mse"]
        for key in ("B","L"):
            t=coords[key]
            coef=(xy*t).mean(1)/np.mean(t*t,0)
            v[key+"_slope"]=coef.mean(1)
            for j,axis in enumerate("xy"):
                v[key+"_slope_"+axis]=coef[:,j]
        v["bias"]=mean(xy)
        v["bias_x"],v["bias_y"]=xy.mean(1).T
        if count==4:
            v["child_quad"]=((p[:,:,2:]*oriented)>0).all(2).mean(1)
            v["child_axes"]=mean(p[:,:,2:]*oriented>0)
        return v
    a,b=[measure(raw[:,i,use,:]) for i in (0,1)]
    d=raw[:,1,use,:2]-raw[:,0,use,:2]
    shift=coords["L"]-coords["G"]
    change=dict(paired_mse=(d*d).mean((1,2)),
                folded_shift=(d*shift).mean((1,2))/np.mean(shift**2),
                closer_to_L=((d*shift)>0).mean((1,2)))
    return a,b,change


def estimates(values,keep,pid,w):
    """Cluster pairs of whole and tile measurements by product, keeping the workpiece denominator."""
    counts=np.bincount(pid[keep],minlength=w.shape[1])
    denom=w@counts
    assert (denom>0).all()
    sums=np.column_stack([np.bincount(pid[keep],v[keep],minlength=len(counts)) for v in values])
    return w@sums/denom[:,None]


def main(out):
    probe.cpu()
    lock=json.loads((out/"replay.json").read_text())
    assert lock["source"]==digest(Path(replay.__file__)) and lock["audit"]==replay.SUMMARY
    assert lock["train"]==digest(out/"train.json")
    assert all(digest(out/f)==sha for f,sha in lock["outputs"].items())
    rows=[json.loads(line) for line in (out/"queries.jsonl").read_text().splitlines()]
    groups,pid=np.unique([r["category"] for r in rows],return_inverse=True)
    assert len(groups)==24 and len(rows)==384
    masks={"all":np.ones(len(rows),bool)}
    for col in ("panel","state","fold","category"):
        for val in sorted({r[col] for r in rows}):
            masks[str(val) if col!="fold" else f"fold{val}"]=np.array([r[col]==val for r in rows])
    w=np.random.default_rng(probe.SEED).multinomial(24,np.full(24,1/24),size=DRAWS)
    w=np.vstack([np.ones(24,dtype=int),w])
    summary={}
    table=[]
    paired=[]
    with np.load(out/"coords.npz",allow_pickle=False) as arrays:
        for key in ("z","pool","h16"):
            raw=arrays[key]
            assert len(raw)==384 and np.isfinite(raw).all()
            for inner in (False,True):
                a,b,change=metrics(raw,8 if key=="pool" else 16,inner)
                for group,keep in masks.items():
                    prefix=dict(feature=key,interior=inner,group=group,n=int(keep.sum()))
                    av,bv=[{k:x[keep].mean() for k,x in d.items()} for d in (a,b)]
                    values={**{k:b[k]-a[k] for k in a},**change}
                    ci={}
                    if group in ("all","normal"):
                        draws=estimates(list(values.values()),keep,pid,w)
                        ci=dict(zip(values,np.percentile(draws[1:],[2.5,97.5],axis=0).T.tolist()))
                    for k,x in values.items():
                        table.append(dict(**prefix,metric=k,whole=av.get(k),tile=bv.get(k),
                                          delta_or_paired=x[keep].mean(),lo=ci.get(k,[None,None])[0],
                                          hi=ci.get(k,[None,None])[1]))
                    if group=="all":
                        paired.append(dict(**prefix,**{k:x.mean() for k,x in change.items()}))
                        if not inner:
                            summary[key]=dict(whole=av,tile=bv,paired=paired[-1],ci=ci)
    with (out/"metrics.csv").open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    result=dict(replay=digest(out/"replay.json"),source=digest(Path(__file__)),draws=DRAWS,
                seed=probe.SEED,metrics=digest(out/"metrics.csv"),results=summary)
    with (out/"summary.json").open("x") as stream:
        print(json.dumps(result,indent=2,allow_nan=False),file=stream)
    for k,s in summary.items():
        for mode in ("whole","tile"):
            print(k,mode,{m:round(v,4) for m,v in s[mode].items() if not m.endswith(("_x","_y","mae"))})
        print(k,s["paired"])


if __name__=="__main__":
    import sys
    main(Path(sys.argv[1]))
