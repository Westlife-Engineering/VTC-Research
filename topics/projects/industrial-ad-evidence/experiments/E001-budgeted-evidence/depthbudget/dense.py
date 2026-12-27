"""D36a. Score the same-grid stopping decisions, with fixed cross-layer hypotheses."""
import numpy as np
from common import OUT,expired,parent_file,save
from evidence.verify import groups
from contrast.score import P
from smalltower.score import load,TAPS,SUPPORT
from phasegrid.score import split
from peakspace.peaks import select
from smalltower.curve import SIZES
from smalltower.pairs import cutoff_law
from scorecard import read,parents,table,roc_weights

RULES=("mean","r05","r15","veto","rescue")


def evaluate(x,y,mode):
    z=.5*(x+y)
    if mode=="mean":
        return z
    if mode=="veto":
        return np.minimum(x,z)
    if mode=="rescue":
        return np.maximum(x,z)
    radius={"r05":.5,"r15":1.5}[mode]
    return np.minimum(x+radius,np.maximum(x-radius,z))


def need(x,t,mode):
    if mode=="mean":
        return np.ones(np.broadcast_shapes(np.shape(x),np.shape(t)),bool)
    if mode=="veto":
        return x>t
    if mode=="rescue":
        return x<=t
    r={"r05":.5,"r15":1.5}[mode]
    return (x-r<=t)&(x+r>t)


def score(p,rows,dev,neg,tiny,side,key,depth,mode,x,y,seed):
    s=x if mode=="only" else evaluate(x,y,mode)
    cut=max(s[:16])
    vals,mass=cutoff_law(s[neg])
    thr=np.r_[cut,vals][:,None]
    alert=s>thr
    query=need(x,thr,mode) if mode!="only" else np.zeros_like(alert)
    assert np.array_equal(np.where(query,s>thr,x>thr),alert)
    if mode!="only":
        assert np.array_equal(np.where(query,(x+y)*.5>thr,x>thr),alert)
    first=x>cut
    late=y>max(y[:16])
    flag=alert[0]
    positive=dev[~np.isin(dev,neg)]
    phase=first.copy()
    total=[]
    count=query[0,dev].sum()
    for order in seed:
        use=order[:count]
        phase[dev]=first[dev]
        phase[use]=flag[use]
        total.append((phase[tiny].sum(),phase[neg].sum()))
    sh=np.mean(total,axis=0)
    roi=roc_weights(s,neg)
    both=lambda z,j:mass@z[1:,j].mean(1)
    return dict(product=p,side=side,key=key,depth=depth,mode=mode,fp=flag[neg].sum(),micro=flag[tiny].sum(),
          tp=flag[positive].sum(),calls=count,normal=query[0,neg].sum(),short_positive=(flag[dev]&~query[0,dev]).sum(),
          add=((~first&flag)[tiny]).sum(),lost=((first&~flag)[tiny]).sum(),
          add12=((~late&flag)[tiny]).sum(),lost12=((late&~flag)[tiny]).sum(),
          shuffled=sh[0],shuffle_fp=sh[1],m14=both(alert,tiny),m14_calls=both(query,dev),
          roc05=roi[tiny].mean(),m14_normal=both(query,neg))


def main():
    curve,job,prior=parents()[:3]
    assert read(prior)["source"]==curve
    all_views=read(curve)["index"]
    groupsum=[];col=[]
    for no,p in enumerate(P):
        rows,h,g,refs=groups(p)
        ids=[r["id"] for r in rows+h]
        dev=np.arange(16,len(rows))
        tiny=np.array([i for i in dev if rows[i]["label"] and rows[i]["tiny"]])
        neg=np.array([i for i in dev if not rows[i]["label"]])
        seed=np.random.default_rng(36000+no).random((256,len(dev))).argsort(1)+16
        out=dict(ids=ids[:len(rows)])
        with np.load(parent_file(read(job)["fixed"],p+".npz")) as data:
            for side in SIZES:
                expired()
                run=all_views[p][str(side)]
                cfg=read(run,"design.json")
                assert cfg["ids"]==ids and cfg["refs"]==[r["id"] for r in refs]
                field=load(run,"half",side)[:len(rows),:,SUPPORT.index("global")]
                for key in (("g2","far32") if side>=588 else ("g2",)):
                    scores={}
                    for j,depth in enumerate(TAPS):
                        raster=split(field[:,j],side)
                        sel=select(raster,side//14,key)
                        tag=f"{side}.{key}.{depth}"
                        a=sel.score
                        z=(a-a[:16].mean())/a[:16].std()
                        out[tag+".raw"]=a
                        out[tag+".ix"]=sel.positions
                        scores[depth]=z
                        if depth==12:
                            base=str(side)+"b12"+("f" if key=="far32" else "")
                            np.testing.assert_array_equal(data[base+".score"][:len(rows)],z)
                    for depth in TAPS:
                        for mode in (("only",*RULES) if depth!=12 else ("only",)):
                            col.append(score(p,rows,dev,neg,tiny,side,key,depth,mode,scores[depth],scores[12],seed))
        np.savez(OUT/(p+".npz"),**out)
        print(p,len(col),flush=True)
    for key in dict.fromkeys((v["side"],v["key"],v["depth"],v["mode"]) for v in col):
        r=[v for v in col if (v["side"],v["key"],v["depth"],v["mode"])==key]
        assert len(r)==6
        d={k:r[0][k] for k in ("side","key","depth","mode")}
        for k in r[0]:
            if k!="product" and k not in d:
                op=np.mean if k.startswith("m14") or k=="roc05" else np.sum
                d[k]=op([v[k] for v in r])
        groupsum.append(d)
    table("summary.csv",groupsum)
    table("by.csv",col)
    save("summary.json",dict(curve=curve,job=job,n=506,arms=len(groupsum),sizes=SIZES,depths=TAPS,random=256))
if __name__=="__main__":
    main()
