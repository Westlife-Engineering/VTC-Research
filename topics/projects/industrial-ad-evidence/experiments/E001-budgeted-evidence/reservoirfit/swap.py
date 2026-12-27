"""DINO29e4c. Orthogonal, paired choices of normalization and threshold donors."""
from collections import defaultdict
from itertools import product
import csv
import numpy as np
from common import expired,save,parent_file,sha
from contrast.score import P
from scorecard import parents,read,table,dump_metrics,metric
from reservoirfit.compare import assets,STAGES,REPEAT

METHODS=("bound","mean","784")
GOALS=("tp","micro","fp","calls","cut","on_high","on_bound","at5")
DELTA=("micro","tp","fp","calls","on_high","on_bound","at5","macro","abs_fp","equal_products")


def match(dev,y,tiny,target):
    """Canonical empirical cutoff for both arms at the same per-product FP count.

    Always take the most permissive strict score cutoff with the specified
    number of FPs. For unattainable counts interpolate whole ties by switching
    between the boundary score and the next smaller distinct normal score.
    """
    neg=dev[:,~y]
    scores=np.sort(neg,axis=1)[:,::-1]
    count=len(dev)
    target=np.broadcast_to(target,(count,))
    assert ((target>=0)&(target<=neg.shape[1])).all()
    scores=np.column_stack([scores,np.full(count,-np.inf)])
    t=scores[np.arange(count),target.astype(int)]
    low=(neg>t[:,None]).sum(1)
    high=(neg>=t[:,None]).sum(1)
    threshold=scores[np.arange(count),high]
    assert (low<=target).all() and (high>=target).all()
    mix=(target-low)/np.maximum(1,high-low)
    a=(dev>t[:,None]); b=(dev>threshold[:,None])
    np.testing.assert_allclose((1-mix)*(a&~y).sum(1)+mix*(b&~y).sum(1),target,atol=1.e-10)
    return (1-mix)*(a&tiny).sum(1)+mix*(b&tiny).sum(1)


def one(raw,m,y,tiny):
    n=64-m
    groups=dict(T=slice(n,n+16),B=slice(n-16,n))
    if m<=32:
        groups["C"]=slice(n-32,n-16)
    assert len(set(j for i in groups.values() for j in range(i.start,i.stop)))==16*len(groups)
    result={}
    for norm,idx in groups.items():
        train=raw[:,idx]
        z=(raw-train.mean(1,keepdims=True))/train.std(1,keepdims=True)
        x,h=z[:,:,0],z[:,:,-1]
        mean=(x+h)/2
        fs={"784":h,"mean":mean,"bound":np.clip(mean,x-1.5,x+1.5)}
        for source,part in groups.items():
            base={}
            for arm in METHODS:
                s=fs[arm]
                cut=s[:,part].max(1)
                dev=s[:,n+16:]
                flags=dev>cut[:,None]
                calls=np.full(flags.shape,arm=="mean")
                if arm=="bound":
                    f=x[:,n+16:]
                    calls=(f-1.5<=cut[:,None])&(cut[:,None]<f+1.5)
                    assert np.array_equal(np.where(calls,flags,f>cut[:,None]),flags)
                if arm=="784":
                    assert np.array_equal(flags,raw[:,n+16:,-1]>raw[:,part,-1].max(1)[:,None])
                base[arm]=dict(tp=(flags&y).sum(1),micro=(flags&tiny).sum(1),
                               fp=(flags&~y).sum(1),calls=calls.sum(1),cut=cut)
            for arm in METHODS:
                s=fs[arm][:,n+16:]
                d=base[arm]
                d.update(on_high=match(s,y,tiny,base["784"]["fp"]),
                         on_bound=match(s,y,tiny,base["bound"]["fp"]),at5=match(s,y,tiny,.05*(~y).sum()))
                result[norm+source,arm]=d
    return result


def changes(block,tiny):
    q,h=block["bound"],block["784"]
    out={k:(q[k]-h[k]).sum(0) for k in GOALS if k!="cut"}
    out["macro"]=((q["micro"]-h["micro"])/tiny[:,None]).mean(0)
    out["abs_fp"]=np.abs(q["fp"]-h["fp"]).sum(0)
    out["equal_products"]=(q["fp"]==h["fp"]).sum(0)
    return out


def pooled(m,tag,blocks,den,local):
    d=changes(blocks,den)
    o=dict(m=m,role=tag)
    for key,v in d.items():
        z=v[1:]
        o[key]=z.mean()
        o[key+"_sd"]=z.std()
        o[key+"_original"]=v[0]
    u=d["fp"][1:]
    o.update(exact_total=(u==0).mean(),close_total=(np.abs(u)<=1).mean(),
             equal_all=(d["abs_fp"][1:]==0).mean(),avg_abs_total=np.abs(u).mean(),
             wins_at_close=((d["micro"][1:]>0)&(np.abs(u)<=1)).mean(),
             strict_win=((d["micro"][1:]>0)&(u<=0)).mean())
    for arm,s in blocks.items():
        for name in GOALS:
            if name=="cut":
                continue
            o[arm+"_"+name]=s[name][:,1:].sum(0).mean()
        o[arm+"_macro"]=(s["micro"][:,1:]/den[:,None]).mean()
    for i,p in enumerate(P):
        q=dict(m=m,role=tag,product=p)
        for arm,s in blocks.items():
            q.update({arm+"_"+key:v[i,1:].mean() for key,v in s.items()})
        for val in ("micro","fp","on_high","on_bound","at5"):
            q[val]=q["bound_"+val]-q["784_"+val]
        local.append(q)
    return o,d


def factors(m,d,pair):
    a,b=pair
    out=dict(m=m,pair=pair)
    for key in DELTA:
        aa,ab,ba,bb=[d[i+j][key] for i,j in product(pair,pair)]
        contrast={"self":.5*(aa+bb),"cross":.5*(ab+ba),
                  "reuse":.5*(aa+bb-ab-ba),
                  "normalize":.5*(aa+ab-ba-bb),"threshold":.5*(aa+ba-ab-bb)}
        np.testing.assert_allclose(contrast["normalize"]+contrast["threshold"],aa-bb,atol=1.e-12)
        np.testing.assert_allclose(contrast["threshold"]+contrast["reuse"],aa-ab,atol=1.e-12)
        for tag,v in contrast.items():
            out[key+"_"+tag]=v[1:].mean()
            out[key+"_"+tag+"_sd"]=v[1:].std()
    return out


def test_ties():
    y=np.array([False]*4+[True]*4)
    scores=np.array([[5.,4.,4.,1.,6.,5.,4.,0.]])
    for value,gold in ((0,1.),(1,2.),(2,2.5),(3,3.),(4,4.),(.5,1.5)):
        assert match(scores,y,y,value)[0]==gold


def main():
    test_ties()
    prior,pool,first,last,check=parents()[:5]
    assert read(prior)["pool"]==pool and sha(parent_file(pool,"pool.jsonl").read_bytes())==read(pool)["sha256"]
    with parent_file(check,"gap.csv").open() as f:
        refs={(int(r["m"]),r["policy"]):r for r in csv.DictReader(f)}
    raw=[assets(p,prior,[first,last]) for p in P]
    den=np.array([t.sum() for _,y,t in raw])
    all_rows=[]; local=[]; effects=[]
    for m in STAGES:
        expired()
        panels=[one(s[m],m,y,tiny) for s,y,tiny in raw]
        deltas={}
        for tag in sorted({tag for tag,_ in panels[0]}):
            blocks={arm:{k:np.stack([panel[tag,arm][k] for panel in panels]) for k in GOALS} for arm in METHODS}
            row,deltas[tag]=pooled(m,tag,blocks,den,local)
            if tag in ("TT","TB"):
                ref=refs[m,"self" if tag=="TT" else "common16"]
                for k in ("micro","fp","tp","micro_original","fp_original","tp_original"):
                    assert abs(row[k]-float(ref[k]))<1.e-10
            all_rows.append(row)
        for pair in ("TB","BC","TC") if m<=32 else ("TB",):
            effects.append(factors(m,deltas,pair))
    table("swap.csv",all_rows)
    table("swap_by.csv",local)
    table("effects.csv",effects)
    dump_metrics([metric("DINO29e4c","six-dev",str(r["m"])+"."+r["role"],"micro_gap",r["micro"],
                         "count","swap.csv") for r in all_rows])
    save("summary.json",dict(blocks=[first,last],parent=check,roles="First normalization, second threshold. T original, B last 16, C penultimate 16.",
          sign="Bound minus 784. abs_fp is sum of per-product absolute differences. close_total within one count.",
          match="Diagnostic only. Both arms rethresholded at common FP count per product from raw high, bound or 5% of normals. Canonical lowest strict cutoff; whole ties mixed.",
          checks="Ties, exact FP, 784 scale invariance, T-self and T-B recovered. 256 shuffles per product; original separate."))


if __name__=="__main__":
    main()
