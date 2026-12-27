"""L06. Verify every recorded query and timing scope, aggregate paired wall measurements."""
import numpy as np
from common import EXPAND,PRODUCTS,parent_file,product_rows,paired,read_jsonl,save
from scorecard import parents,read,table

HOT="heat.9.23.mix@672"
DENSE="dense.9.23.mix@672"


def one(run,ctrl,full):
    s=read(run)
    p=s["product"]
    meta=read(run,"config.json")
    uuid=meta["hardware"]["uuid"]
    plan=read(run,"plan.json")
    obs=read(run,"occupancy.json")["samples"]
    assert s["exclusive"] and obs and all(not z["foreign"] and z["state"].split(",")[0]==uuid for z in obs)
    rows=product_rows(p,"manifest" if p in PRODUCTS else "extension",roles=("dev",))["dev"]
    ids=[r["id"] for r in rows]
    arms=plan["arms"]
    assert len(ids)==s["objects"] and ids==plan["query_ids"] and plan["warmup"]==10 and plan["batch"]==1
    old=read(full,p+".json")
    lookup={}
    for a in arms:
        name,side=a.split("@")
        if side=="672":
            lookup[a]=dict(zip(old["ids"],old["values"][name.replace("dense","heat")],strict=True))
        else:
            src=ctrl[p][side]
            pred=read(src,f"predictions-{side}.json")
            paired([r for r in pred if r["role"]=="dev"],rows)
            lookup[a]={r["id"]:r["score"] for r in pred}
    logs=read_jsonl(parent_file(run,"latency.jsonl"))
    assert [(r["phase"],r["arm"],r["id"]) for r in logs]==[
        (phase,a,i) for phase in ("warmup","forward","reverse")
        for a in (arms[::-1] if phase=="reverse" else arms)
        for i in (ids[:10] if phase=="warmup" else ids[::-1] if phase=="reverse" else ids)]
    same=0
    err=0.
    dense={}
    for x in logs:
        a=x["arm"]
        side=int(a.split("@")[1])
        n=(side//28)**2
        assert x["product"]==p and x["side"]==side and x["n"]==n
        assert x["references"]==8 and x["k"]==0 and x["lm_depth"]==0 and x["top"]==round(n/100)
        assert x["patch_blocks"]==(16*2304+7*576 if a==HOT else 23*n*4)
        d=abs(x["score"]-lookup[a][x["id"]])
        assert d<1e-10
        same+=int(d==0)
        err=max(err,d)
        if a in (HOT,DENSE):
            assert dense.setdefault(x["id"],x["score"])==x["score"]
    profile={}
    for arm in arms:
        ms=np.array([x["ms"] for x in logs if x["arm"]==arm and x["phase"]!="warmup"])
        assert len(ms)==len(ids)*2 and np.isfinite(ms).all()
        assert s["arms"][arm]["mean_ms"]==ms.mean() and s["arms"][arm]["p95_ms"]==np.percentile(ms,95)
        profile[arm]=np.stack([ms[:len(ids)],ms[len(ids):][::-1]])
    report=dict(run=run,product=p,uuid=uuid,n=len(ids),checks=len(logs),exact=same,err=err,observations=len(obs))
    return p,profile,report


def main():
    source,*runs=parents()
    cfg=read(source)
    by={}; checks=[]
    for run in runs:
        p,profile,info=one(run,cfg["index"],cfg["actual"])
        assert p not in by
        by[p]=profile
        checks.append(info)
    assert set(by)==set(PRODUCTS+EXPAND) and sum(r["n"] for r in checks)==506
    return report_times(by,checks,HOT,source)


def report_times(by,checks,key,source):
    table("verification.csv",checks)
    overall=[]; paired_rows=[]
    for arm in next(iter(by.values())):
        ms=np.concatenate([v[arm] for v in by.values()],axis=1)
        overall.append(dict(arm=arm,objects=ms.shape[1],calls=ms.size,total_ms=float(ms.sum()),
                            mean_ms=float(ms.mean()),p50_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95))))
        prng=np.random.default_rng(5521)
        samples=[]
        diffs=[]
        for p,measured in by.items():
            delta=measured[key]-measured[arm]
            obj=delta.mean(0)
            samples.append(prng.choice(obj,size=(5000,len(obj)),replace=True).sum(1))
            diffs.append(delta)
            paired_rows.append(dict(product=p,base=arm,n=len(obj),faster=int((obj<0).sum()),delta_ms=float(obj.mean()),
                                    forward=float(delta[0].mean()),reverse=float(delta[1].mean())))
        delta=np.concatenate(diffs,axis=1)
        obj=delta.mean(0)
        lo,hi=np.quantile(np.sum(samples,axis=0)/len(obj),[.025,.975])
        paired_rows.append(dict(product="all",base=arm,n=len(obj),faster=int((obj<0).sum()),delta_ms=float(obj.mean()),
                                forward=float(delta[0].mean()),reverse=float(delta[1].mean()),lo=float(lo),hi=float(hi)))
    table("overall.csv",overall)
    table("time_deltas.csv",paired_rows)
    save("summary.json",dict(requests=sum(x["checks"] for x in checks),exact=sum(x["exact"] for x in checks),
                             n=506,routes=overall,source=source,profile="paired products; not a single-GPU throughput estimate"))


if __name__=="__main__":
    main()
