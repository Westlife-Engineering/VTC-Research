"""P20. Depth, reference count and matched evidence on a shared 392 grid."""
from itertools import product
import csv
import numpy as np
from common import expired,save,paired,read_jsonl,parent_file,sha
from contrast.score import P,NAMES,load as m02
from evidence.verify import mask_cells,groups
from scale.audit import record,macro,effect,pooled
from scale.score import alerts
from scorecard import parents,read,table,metric,dump_metrics
from vision.analyze import reduce

DEPTHS=tuple(range(1,25))
MODELS=("3B","7B")


def load(run):
    cfg=read(run,"design.json")
    p,m=cfg["product"],cfg["model"]
    assert cfg["taps"]==list(DEPTHS) and m in MODELS
    rows,h,g,ref=groups(p)
    assert cfg["refs"]==[r["id"] for r in ref]
    logs=read_jsonl(parent_file(run,"predictions.jsonl"))
    paired(logs,rows+h)
    a=np.load(parent_file(run,"distance.npy"),mmap_mode="r",allow_pickle=False)
    assert a.shape==(len(logs),24,196,4,8) and np.isfinite(a).all()
    assert all(sha(b.tobytes())==r["sha"] for b,r in zip(a,logs,strict=True))
    return p,m,rows,h,g,a,cfg


def local(a,g,n,counts):
    """Oracle check at the same positions, performed only after all measurements."""
    pos=g["pos"]
    t=g["tiny"][pos]
    tiny=pos[t]
    allowed=counts[t]>0
    who=g["tiny"][g["ix"]]
    v=g["ix"][who];aux=n+np.flatnonzero(who)
    ix=np.searchsorted(tiny,v)
    assert np.array_equal(tiny[ix],v)
    d={}
    for key,regions in [("inside",allowed),("outside",~allowed)]:
        result=np.stack([reduce(a[:,r],min(2,int(r.sum()))) for r in regions])
        nz=result[:,g["neg"]]
        score=result[np.arange(len(tiny)),tiny]
        delta=score[ix]-result[ix,aux]
        d[key+"_m14"]=alerts(score[:,None]>nz,14).mean()
        d[key+"_win"]=int((delta>0).sum())
        d[key+"_tie"]=int((delta==0).sum())
    return d


def main():
    idx={}
    for r in parents()[:12]:
        s=read(r)
        idx.setdefault(s["model"],{})[s["product"]]=r
    q=[];pairs=[];checked=0
    for m,p in product(MODELS,P):
        expired()
        run=idx[m][p]
        name,model,rows,h,g,dist,cfg=load(run)
        ctrl=m02(cfg["source"])
        assert (p,m)==(name,model) and ctrl[:5]==(p,392,m,rows,h)
        n=len(rows)
        counts=mask_cells([rows[i] for i in g["pos"]],14)
        for refs in (1,2,4,8):
            mat=dist[...,:refs].min(-1).max(-1)
            if refs>1:
                assert np.all(mat<=prev)
            prev=mat
            stored={}
            for depth in DEPTHS:
                arm=f"{m}.r{refs}.b{depth}"
                z=mat[:,depth-1]
                if refs==8 and f"b{depth}" in NAMES:
                    assert np.array_equal(z,ctrl[6][:,NAMES.index(f"b{depth}")])
                    checked+=1
                d,v=record(p,392,rows,g,counts,z,arm,2,model=m,refs=refs,depth=depth)
                if refs==8:
                    d.update(**local(z,g,n,counts))
                    d["control_peak"]=reduce(z[g["neg"]],2).max()
                stored[depth]=d,v
                q.append(d)
                if depth>1:
                    pairs.append(dict(product=p,model=m,refs=refs,depth=depth,left=depth-1,right=depth,**effect(stored[depth-1],(d,v))))
    assert checked==96
    results=[];shifts=[];metrics=[]
    for m,ref,k in product(MODELS,(1,2,4,8),DEPTHS):
        def pick(entries):
            return [r for r in entries if (r["model"],r["refs"],r["depth"])==(m,ref,k)]
        part=pick(q)
        d=macro(part,"arm model refs depth".split())
        if ref==8:
            for key in ("inside_m14","outside_m14","control_peak"):
                d[key]=np.mean([r[key] for r in part])
            for key in ("inside_win","inside_tie","outside_win","outside_tie"):
                d[key]=sum(r[key] for r in part)
            print(d["arm"],*(round(d[key],4) for key in "m14 tiny_roc05 m14_hit win tiny_hit inside_m14 outside_m14".split()))
            metrics.append(metric("P20","six-dev",d["arm"],"m14_tiny",d["m14"],"fraction","macro.csv"))
        if k>1:
            shifts.append(pooled(pick(pairs),"model refs depth left right".split()))
        results.append(d)
    table("macro.csv",results)
    table("product.csv",q)
    table("shifts.csv",shifts)
    table("paired.csv",pairs)
    dump_metrics(metrics)
    save("summary.json",dict(index=idx,products=P,n=506,matched=172,matched_tiny=145,checks=checked,depths=DEPTHS,
        reference="Take the first 1/2/4/8 in frozen extra order, nearest within each query patch then max over patches.",
        inside="Same-mask score restricted to annotated cells and same positions on normals or paired auxiliary. Oracle only.",
        outside="Discard all cells touching the annotation, same locations for controls. Encoded information may be nonlocal."))


if __name__=="__main__":
    main()
