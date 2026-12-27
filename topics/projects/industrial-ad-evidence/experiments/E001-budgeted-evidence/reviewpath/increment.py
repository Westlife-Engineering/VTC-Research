"""DINO34c. Match each materialized result to the same center-only observation.

A phase-wise comparison includes GPU and host drift. Repeated isolated
materialization uses the same compiled CPU loop, without read or alarm cost.
"""
import csv,time
from collections import defaultdict
import numpy as np
from common import expired,parent_file,save
from contrast.score import P
from mapfusion.subpixel import SUB
from reviewpath.cpu import Review
from scorecard import parents,read,table,metric,dump_metrics

REPEATS=2000


def records(job):
    info=read(job)
    assert info["events"]==35376 and "ordered pixel" in info["note"]
    d=defaultdict(list)
    with parent_file(job,"all.csv").open() as f:
        for r in csv.DictReader(f):
            d[r["arm"]].append(r)
    assert all(len(v)==506 for v in d.values()) and len(d)==33
    n=int(d["s280.center"][0]["size"])
    return n,d


def describe(n,name,first,last,a,b,boot,keys):
    for left,right in zip(a,b,strict=True):
        for k in ("id","product","called","alert","c1","c2","side","patches","full_queries","size","dots"):
            assert left[k]==right[k]
    alert=np.array([int(x["alert"]) for x in a],bool)
    axis=np.array([int(x["axis"]) for x in b],bool)
    assert all(int(r["pixels"])==2048*int(r["alert"]) for r in b)
    ms=lambda v:np.array([[float(r[k]) for k in ("forward","reverse")] for r in v])
    delta=ms(b)-ms(a)
    avg=delta.mean(1)
    out=[]
    for label,ix in dict(all=np.ones(len(a),bool),positive=alert,negative=~alert,
                         axis=axis,circle=alert&~axis).items():
        if not ix.any():
            continue
        num=boot@ix.astype(float)
        dist=(boot@(ix*avg))[num>0]/num[num>0]
        lo,hi=np.percentile(dist,[2.5,97.5])
        out.append(dict(size=n,arm=name,ref=first,out=last,group=label,items=ix.sum(),
                 ms=avg[ix].mean(),md=np.median(avg[ix]),lo=lo,hi=hi,
                 forward=delta[ix,0].mean(),reverse=delta[ix,1].mean(),
                 tail=np.percentile(ms(b)[ix],95)-np.percentile(ms(a)[ix],95)))
    if last=="inverse" and first=="center":
        for r in b:
            if int(r["alert"]):
                key=int(r["side"])//14*SUB,int(r["c1"]),int(r["c2"]),int(r["axis"])
                keys.add(key)
    return out


def isolated(engine,keys):
    rng=np.random.default_rng(34006)
    samples=[]
    for i in range(5):
        for j in rng.permutation(len(keys)):
            n,c1,c2,axis=keys[j]
            order=("circle","axis") if axis else ("circle",)
            if i%2:
                order=order[::-1]
            for shape in order:
                t=time.perf_counter_ns()
                a=engine((c1,c2),n,shape)
                elapsed=(time.perf_counter_ns()-t)/1e6
                if i:
                    samples.append(dict(n=n,shape=shape,far=axis,index=int(j),iteration=i,ms=elapsed))
                assert len(a)==2048
        expired()
    summary=[]
    for n in sorted({r["n"] for r in samples}):
        for shape,axis in (("circle",0),("circle",1),("axis",1)):
            ms=np.array([r["ms"] for r in samples if r["n"]==n and r["shape"]==shape and r["far"]==axis])
            if len(ms):
                summary.append(dict(side=n//SUB*14,shape=shape,far=axis,pairs=len(ms)//4,n=len(ms),
                   ms=ms.mean(),p50=np.median(ms),p95=np.percentile(ms,95),p99=np.percentile(ms,99)))
    return samples,summary


def main():
    engine=Review()
    jobs=parents()[:3]
    rows=[]
    keys=set()
    for size,job in zip((8,32,64),jobs,strict=True):
        n,data=records(job)
        assert n==size
        products=np.array([r["product"] for r in data["s280.center"]])
        rng=np.random.default_rng(34005)
        boot=np.zeros((REPEATS,506))
        for p in P:
            ix=np.where(products==p)[0]
            boot[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=REPEATS)
        assert (boot.sum(1)==506).all()
        for arm in data:
            if not arm.endswith(".inverse"):
                continue
            expired()
            base=arm.removesuffix(".inverse")
            for first,last in (("center","circle"),("center","inverse"),("circle","inverse")):
                a=base+"."+first
                b=base+"."+last
                if a in data and b in data:
                    rows+=describe(size,base,first,last,data[a],data[b],boot,keys)
        print(size,len(rows),len(keys),flush=True)
    samples,cost=isolated(engine,sorted(keys))
    table("paired.csv",rows)
    table("isolated.csv",cost)
    table("samples.csv",samples)
    dump_metrics([metric("DINO34c","six-dev",str(r["size"])+"."+r["arm"],"positive_ms",r["ms"],"ms","paired.csv")
                 for r in rows if r["group"]=="positive" and r["ref"]=="center" and r["out"]=="inverse"])
    save("summary.json",dict(jobs=jobs,engine=engine.meta,keys=len(keys),repeats=REPEATS,
         method="Positive denotes alert, negative denotes no alert. Same product and item, both orders. Bootstrap by item within six fixed products, excludes drift.",
         isolated="Unique centers over matched center arms on alerts. Four shuffled repeats after one warm pass. Isolated CPU call excluding branch choice."))


if __name__=="__main__":
    main()
