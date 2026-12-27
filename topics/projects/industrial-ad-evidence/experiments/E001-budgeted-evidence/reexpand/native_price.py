"""DINO77c. Choose time neighbors using the new service traces, ignoring prediction values."""
import numpy as np
from accelerated.verify import exclusive
from common import parent_file,read_jsonl,save
from contrast.score import P
from frontier.mixture import mixture_nearest,quantile
from reexpand.native_live import plan,schedule
from scorecard import read,parents,table
from smalltower.stream import cycle

SELECT=("both","forward","reverse")


def replay(events,off,dev,keys,p):
    mapping={}
    start=off
    for phase,arms,indices in schedule(dev,tuple(keys),p):
        for k in arms:
            for i in indices:
                v=events[off]
                off+=1
                assert (v["product"],v["id"],v["arm"],v["phase"],v["index"])==(p,dev[i]["id"],k,phase,i)
                assert (phase,k,i) not in mapping
                mapping[phase,k,i]=v
    block=[mapping[phase,k,i] for phase,arms,items in cycle(dev,keys,p) for k in arms for i in items]
    assert off-start==len(block)==len(mapping)
    return block


def costs(run,info):
    keys=info["keys"]
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["events"]==len(keys)*1072
    times=np.full((len(keys),506,2),np.nan)
    off=0
    j=0
    for p in P:
        dev=[{"id":x} for x in read(run,p+".json")["ids"]]
        block=replay(events,off,dev,keys,p)
        off+=len(block)
        for v in block:
            if v["phase"]!="warm":
                t=(keys.index(v["arm"]),j+v["index"],int(v["phase"]=="reverse"))
                assert np.isnan(times[t])
                times[t]=v["ms"]
        j+=len(dev)
    assert j==506 and off==len(events) and np.isfinite(times).all() and np.all(times>0)
    return times


def options(routes,price):
    for i,r in enumerate(routes):
        if not r.begin:
            continue
        for family in ("same","all"):
            ix=np.array([j for j,a in enumerate(routes) if not a.begin and (family=="all" or a.link==r.link)])
            t=price[ix]
            k=ix[np.argmin(np.abs(t-price[i]))]
            yield i,family,"near",np.eye(len(routes))[k]
            mix=mixture_nearest(t,price[i])
            if mix is not None:
                weights=np.zeros(len(routes))
                weights[ix]=mix
                yield i,family,"mix",weights


def describe(work,weights):
    ix=weights>0
    x=work[ix]
    w=np.broadcast_to(weights[ix,None,None]/(work.shape[1]*work.shape[2]),x.shape)
    return dict(mean_ms=(x*w).sum(),p95_ms=quantile(x.ravel(),w.ravel()),over16=(w*(x>16)).sum(),
                forward=weights@work[:,:,0].mean(1),reverse=weights@work[:,:,1].mean(1))


def compare(routes,work):
    costs={"both":work.mean((1,2)),"forward":work[:,:,0].mean(1),"reverse":work[:,:,1].mean(1)}
    prices=[dict(arm=r.name,native=int(not r.begin),depth=max(r.link),fields=len(r.link),
                 **describe(work,w)) for r,w in zip(routes,np.eye(len(routes)),strict=True)]
    choices=[]
    for sel in SELECT:
        t=costs[sel]
        for i,family,rule,w in options(routes,t):
            assert all(not routes[j].begin for j in np.flatnonzero(w))
            if rule=="mix":
                assert np.isclose(t@w,t[i])
            choices.append(dict(selector=sel,arm=routes[i].name,family=family,choice=rule,target_ms=t[i],
                    chosen_ms=t@w,**describe(work,w),
                    names="|".join(routes[j].name for j in np.flatnonzero(w)),
                    weights="|".join(str(v) for v in w[w>0])))
    return prices,choices


def main():
    run=parents()[0]
    uuid,n=exclusive(run)
    info=read(run)
    assert not info["probe"] and info["seed"]==7703 and info["batch"]==1
    routes=list(plan(info["jobs"]))
    assert info["keys"]==[r.name for r in routes]
    work=costs(run,info)
    prices,choices=compare(routes,work)
    table("prices.csv",prices)
    table("neighbors.csv",choices)
    save("summary.json",dict(source=run,uuid=uuid,observed=n,arms=info["keys"],plans=len(choices),
        design="Within readout or all native. Times only. Primary selector both. Opposite order is a sensitivity. "
               "Choose a whole arm independently before processing each item. No score or latency interpolation."))


if __name__=="__main__":
    main()
