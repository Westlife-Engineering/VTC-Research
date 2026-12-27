"""M05. Pair every timed decision with the original counterfactual prediction."""
import numpy as np
from common import parent_file,read_jsonl,save,expired,sha
from contrast.cascade import inputs
from contrast.runtime import P,plans,name
from evidence.utility import aggregate,evaluate
from scorecard import dump_metrics,metric,parents,read,table
from timing import stat


def routes(specs,data):
    for a,b,rule in specs:
        arm=name((a,b,rule))
        x=np.array(data["z"][a])
        go=np.zeros(len(x),bool)
        z=x
        if b is not None:
            go[:]=True
            if rule=="band":
                go=abs(x-max(x[:16]))<=1
                assert np.flatnonzero(go).tolist()==data["plans"][a+"+"+b]["actions"]
            z=np.where(go,(x+np.asarray(data["z"][b]))*.5,x)
        yield arm,z,go,x


def intervals(dev,obs,base,arm,seed=704,reps=4096):
    def lookup(k):
        return np.array([[obs[r["id"],k,stage]["ms"] for stage in ("forward","reverse")] for r in dev])
    # Resample product and label strata separately, keep forward and reverse paired.
    a,b=lookup(base),lookup(arm)
    delta=b-a
    groups={}
    for j,r in enumerate(dev):
        groups.setdefault((r["product"],int(r["label"]),bool(r["tiny"])),[]).append(j)
    rng=np.random.default_rng(seed)
    ix=np.hstack([rng.choice(q,(reps,len(q))) for q in groups.values()])
    sd=delta.mean(1)[ix].mean(1)
    d95=np.percentile(b[ix],95,axis=(1,2))-np.percentile(a[ix],95,axis=(1,2))
    lo,hi=np.quantile(sd,[.025,.975])
    l95,h95=np.quantile(d95,[.025,.975])
    return dict(base=base,arm=arm,n=len(dev),mean_delta=delta.mean(),mean_lo=lo,mean_hi=hi,
                p95_delta=np.percentile(b,95)-np.percentile(a,95),p95_lo=l95,p95_hi=h95,
                mean_faster=int((delta.mean(1)<0).sum()),mean_slower=int((delta.mean(1)>0).sum()))


def main():
    run,root=parents()[:2]
    config=read(run,"config.json")
    info=read(run,"protocol.json")
    measured=read(run)
    assert config["hardware"]["uuid"]==config["env"]["CUDA_VISIBLE_DEVICES"]
    assert "," not in config["hardware"]["uuid"]
    check=read(run,"occupancy.json")["samples"]
    assert check and all(not q.get("error") and not q.get("foreign") for q in check)
    assert info["mode"]=="measure" and info["root"]==root
    specs=list(plans())
    arms=[name(t) for t in specs]
    assert info["arms"]==[list(k) for k in specs] and info["warm"]==10
    samples=read_jsonl(parent_file(run,"latency.jsonl"))
    idx=read(read(root)["sources"][0])["index"]
    data=[];dev=[];obs={};offset=0;maxerr=0.
    for p in P:
        expired()
        d,zmap=inputs(idx,p)
        target=read(root,p+".json")
        assert [r["id"] for r in d.rows+d.hidden]==target["ids"]
        assert all(np.array_equal(zmap[k],v) for k,v in target["z"].items())
        rows=sorted(d.rows[d.dev],key=lambda r:sha(("M05/856/"+r["id"]).encode()))
        dev.extend(rows)
        ids={q["id"]:j for j,q in enumerate(d.rows)}
        expected={}
        for key,z,go,x in routes(specs,target):
            data.append(evaluate(d,z,go,x,key))
            expected[key]=z,go,max(z[:16])
        for stage in ("warm","forward","reverse"):
            ordered=rows[:10] if stage=="warm" else (rows[::-1] if stage=="reverse" else rows)
            for arm in (arms[::-1] if stage=="reverse" else arms):
                z,go,c=expected[arm]
                records=samples[offset:offset+len(ordered)]
                offset+=len(ordered)
                for r,s in zip(ordered,records,strict=True):
                    j=ids[r["id"]]
                    assert (s["id"],s["arm"],s["stage"],s["product"])==(r["id"],arm,stage,p)
                    assert s["k"]==0 and 0<s["ms"]<1800*1000 and 0<s["peak_mib"]<12*1024
                    err=abs(s["score"]-z[j])
                    assert err==s["error"] and err<1.e-11
                    assert s["second"]==go[j] and s["alert"]==(z[j]>c)
                    maxerr=max(maxerr,err)
                    key=(s["id"],arm,stage)
                    assert key not in obs
                    obs[key]=s
    assert len(dev)==506 and offset==len(samples)==len(arms)*(2*506+6*10)==len(obs)
    total=aggregate(data)
    rows=[];timed={}
    for arm in arms:
        agg=next(q for q in total if q["arm"]==arm)
        for group,part in [("dev",dev),("normal",[r for r in dev if not r["label"]]),
                           ("positive",[r for r in dev if r["label"]]),("tiny",[r for r in dev if r["tiny"]]),
                           *((p,[r for r in dev if r["product"]==p]) for p in P)]:
            curr=[obs[r["id"],arm,st] for r in part for st in ("forward","reverse")]
            times=[r["ms"] for r in curr]
            flags=[r["second"] for r in curr]
            val=dict(arm=arm,part=group,**stat(times),peak_mib=max(v["peak_mib"] for v in curr),
                     used_second=sum(flags)//2,alerts=sum(v["alert"] for v in curr)//2,
                     forward_ms=np.mean(times[0::2]),reverse_ms=np.mean(times[1::2]))
            if group=="dev":
                assert sum(flags)==2*agg["calls"]
                assert abs(val["mean_ms"]-measured["arms"][arm]["mean_ms"])<1.e-9
                timed[arm]=val
            if group in ("positive","normal","tiny"):
                assert val["alerts"]==agg[{"positive":"tp","normal":"fp","tiny":"micro"}[group]]
            rows.append(val)
    baselines=[k for k in arms if "+" not in k]
    pairs=[];items=[];merged=[]
    for arm in arms:
        d=timed[arm]
        q=next(s for s in total if s["arm"]==arm)
        s={**d,**q}
        assert s["n"]==172
        s["pairs"]=s.pop("n")
        s["requests"]=d["n"]
        s["normal_ms"]=next(v["mean_ms"] for v in rows if v["part"]=="normal" and v["arm"]==arm)
        merged.append(s)
        print(arm,*(round(s[k],4) for k in "mean_ms p95_ms normal_ms used_second macro_tiny micro fp".split()))
        for key,unit in (("mean_ms","ms"),("p95_ms","ms"),("macro_tiny","fraction")):
            items.append(metric("M05","six-dev",arm,key,d[key] if key in d else q[key],unit,"all.csv"))
        if arm.endswith("/band"):
            neighbors=[min(baselines,key=lambda k:abs(timed[k]["mean_ms"]-d["mean_ms"]))]
            a,b=arm.split("/")[0].split("+")
            for base in dict.fromkeys([a,b,arm.removesuffix("/band")+"/always",*neighbors]):
                if base in arms:
                    pairs.append(intervals(dev,obs,base,arm))
    table("all.csv",merged)
    table("timing.csv",rows)
    table("products.csv",data)
    table("paired.csv",pairs)
    dump_metrics(items)
    save("summary.json",dict(source=run,hardware=config["hardware"],n=len(obs),warm=900,
                             matched_queries=506,max_error=maxerr,occupancy_samples=len(check),
                             coverage="every forward, reverse, warm request matched and verified",
                             uncertainty="paired resampling by product and label incl tiny, 4096 seed 704, conditional",
                             peak="both visual towers and all 8 block banks co-resident for one product"))


if __name__=="__main__":
    main()
