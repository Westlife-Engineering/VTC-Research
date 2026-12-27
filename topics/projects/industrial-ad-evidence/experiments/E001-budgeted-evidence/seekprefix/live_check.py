"""D61d validate the actual observation transcript against both unlabelled and labelled parents."""
from collections import defaultdict
import numpy as np
from accelerated.verify import exclusive
from common import expired,parent_file,read_jsonl,save
from contrast.score import P
from evidence.verify import groups
from scorecard import parents,read,table
from seekprefix.blocks import NAMES
from smalltower.stream import cycle


def metrics(name,arm,events):
    def field(k):
        return np.asarray([v[k] for v in events])
    def rate(z):
        assert z[::2].tolist()==z[1::2].tolist()
        return z[::2].sum()
    ms=field("ms")
    observer=field("sensor_ms")
    sup=field("supplement_ms")
    pos,tiny=field("positive"),field("tiny")
    normal=~pos
    extra=field("extra")
    alert=field("flag")
    early=field("early")
    seen=field("area")
    found=field("found")
    assert (seen[~alert]==0).all() and (seen[alert&normal]==2048).all()
    used=sup>0
    assert ((ms-observer-sup)>0).all()
    p=field("product")
    mix=np.zeros(len(events))
    for q in set(p):
        for m,w in ((pos,.01),(normal,.99)):
            idx=(p==q)&m
            mix[idx]=w/idx.sum()/len(set(p))
    return dict(product=name,arm=arm,n=len(events)//2,alerts=rate(alert),fp=rate(alert&normal),
                calls=rate(field("called")),early=rate(early),extra=rate(extra),extra_fp=rate(extra&normal),
                found=rate(found),tiny=rate(found&tiny),area=rate(seen),paid=rate(alert&~found),
                ms=ms.mean(),p50=np.median(ms),p95=np.quantile(ms,.95),worst=ms.max(),
                forward=ms[::2].mean(),reverse=ms[1::2].mean(),cpu=field("cpu_ms").mean(),
                observer=observer.mean(),net=(ms-observer).mean(),
                supplement=sup[used].mean() if used.any() else None,
                extra_p95=np.quantile(ms[extra],.95) if extra.any() else None,
                positive_ms=ms[pos].mean(),normal_ms=ms[normal].mean(),
                fp_ms=ms[alert&normal].mean() if (alert&normal).any() else None,
                peak=field("peak_mib").max(),reserved=field("reserved_mib").max(),
                equal01_ms=mix@ms,equal01_area=mix@seen,equal01_fp=mix[normal]@seen[normal],
                pooled01_ms=.99*ms[normal].mean()+.01*ms[pos].mean(),
                pooled01_area=.99*seen[normal].mean()+.01*seen[pos].mean())


def main():
    live,summary,grid,lock,old=parents()[:5]
    uuid,checks=exclusive(live)
    cfg=read(live)
    arms=tuple(cfg["arms"])
    events=read_jsonl(parent_file(live,"latency.jsonl"))
    assert len(events)==1072*len(arms)==cfg["checks"]
    info=read(lock,"ids.json")
    ix={v["id"]:j for j,v in enumerate(info)}
    with np.load(parent_file(grid,"grid.npz")) as f:
        tiles=f["tile"]
    with np.load(parent_file(summary,"responses.npz")) as f:
        votes=f["tile"]
    recorded={(v["id"],v["phase"],v["arm"]):v for v in read_jsonl(parent_file(old,"latency.jsonl"))
              if v["arm"] in ("mixed","high11")}
    ordered=defaultdict(list)
    by=[];off=0;max_diff=0.
    memory=[]
    for p in P:
        expired()
        rows=groups(p)[0][16:]
        meta=read(live,p+".json")
        ref=read(old,p+".json")
        memory.append(dict(product=p,base=meta["base"],d39=ref["base"]))
        assert meta["ids"]==ref["ids"] and meta["refs"]==ref["refs"]
        for k,z in meta["train"].items():
            np.testing.assert_allclose(z,ref["train"][k],rtol=0,atol=3.e-6)
        for phase,order,indices in cycle(rows,arms,p):
            for arm in order:
                for i in indices:
                    v=events[off];off+=1
                    item=rows[i]
                    id=item["id"]
                    assert (p,phase,arm,i,id)==(v["product"],v["phase"],v["arm"],v["index"],v["id"])
                    j=ix[id]
                    a=NAMES.index("zoom" if arm in ("prepaid","zoom","zoom32") else arm.removesuffix("32"))
                    goal=32 if arm.endswith("32") else 1
                    r=np.flatnonzero(votes[j,a].cumsum()>=goal)
                    n=int(r[0]+1) if len(r) else (32 if info[j]["flag"] else 0)
                    assert v["found"]==bool(len(r)) and v["seen"]==tiles[j,a,:n].tolist()
                    assert v["flag"]==info[j]["flag"] and v["early"]==info[j]["early"]
                    early=v["early"]
                    expect=early and (arm in ("prepaid","high11") or (arm.startswith("zoom") and n>8))
                    assert expect==v["extra"]
                    assert bool(v["supplement_ms"])==(expect and arm!="high11")
                    base=recorded[id,phase,"mixed"]
                    high=recorded[id,phase,"high11"]
                    refv=high if expect else base
                    if early and arm in ("zoom","zoom32","prepaid"):
                        assert v["low"]==base["sha"]
                    else:
                        assert v["low"] is None
                    for k in ("first","far","req","early","called","extra","flag","work","rd","report","shape","center","sha"):
                        assert v[k]==refv[k],(arm,id,k,v[k],refv[k])
                    err=max(abs(v[k]-refv[k]) for k in ("head","cut"))
                    if v["tail"] is not None:
                        err=max(err,float(np.abs(np.array(v["tail"])-refv["tail"]).max()))
                    assert err<2.e-4
                    max_diff=max(max_diff,err)
                    if phase!="warm":
                        ordered[arm].append(dict(v,positive=bool(item["label"]),tiny=bool(item["tiny"]),area=64*n))
    assert off==len(events)
    allrows=[]
    for arm in arms:
        seq=sorted(ordered[arm],key=lambda v:(v["id"],v["phase"]))
        assert len(seq)==1012 and all(x["id"]==y["id"] for x,y in zip(seq[::2],seq[1::2]))
        rec=metrics("all",arm,seq)
        assert rec["alerts"]==237 and rec["fp"]==16 and rec["early"]==168
        allrows.append(rec)
        for p in P:
            by.append(metrics(p,arm,[v for v in seq if v["product"]==p]))
    if len(parents())>6:
        original=parents()[6]
        assert exclusive(original)
        initial=read_jsonl(parent_file(original,"latency.jsonl"))
        for r in memory:
            r["initial"]=read(original,r["product"]+".json")["base"]
        assert np.ptp([r["base"] for r in memory])<1.
        assert len(events)==len(initial)
        for v,z in zip(events,initial):
            for k in ("phase","arm","id","product","seen","found","flag","sha","extra","low","called","first"):
                assert v[k]==z[k]
        table("memory.csv",memory)
        costs=[]
        for run,log in (("initial",initial),("corrected",events)):
            index={(v["arm"],v["phase"],v["id"]):v for v in log}
            labels={x["id"]:x["positive"] for x in ordered["mixed"]}
            for head,action in (("mixed","zoom"),("mixed32","zoom32")):
                for phase in ("both","forward","reverse"):
                    a=[v for v in log if v["arm"]==head and v["phase"]!="warm" and phase in ("both",v["phase"])]
                    b=[index[action,v["phase"],v["id"]] for v in a]
                    pos=np.array([labels[v["id"]] for v in a])
                    name=np.array([v["product"] for v in a])
                    times=np.array([y["ms"]-x["ms"] for x,y in zip(a,b)])
                    steps=np.array([len(x["seen"])-len(y["seen"]) for x,y in zip(a,b)])
                    assert np.all(steps[~pos]==0)
                    for mode in ("dev","pool01","equal01"):
                        weights=np.zeros(len(pos))
                        if mode=="dev":
                            weights[:]=1/len(pos)
                        else:
                            parts=[name==q for q in P] if mode=="equal01" else [np.ones(len(pos),bool)]
                            for group in parts:
                                for mask,mass in ((pos,.01),(~pos,.99)):
                                    weights[mask&group]=mass/(mask&group).sum()/len(parts)
                        price=times@weights
                        saved=steps@weights
                        assert saved>0 and np.isclose(weights.sum(),1.)
                        costs.append(dict(run=run,goal=32 if action.endswith("32") else 1,phase=phase,mode=mode,
                                          delta_ms=price,saved_blocks=saved,break_even_ms=price/saved))
        table("cost.csv",costs)
    table("live.csv",allrows)
    table("strata.csv",by)
    save("summary.json",dict(inputs=parents(),uuid=uuid,samples=checks,events=off,max_score_err=max_diff,
                              items=506,arms=arms))


if __name__=="__main__":
    main()
