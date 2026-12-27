"""C15. Check balanced requests and paired differences, retaining per-phase measurements."""
import numpy as np
from common import read_jsonl,parent_file,save,expired
from scorecard import read,parents,table
from evidence.verify import groups
from semanticpair.score_box import P


def audit(job):
    cfg=read(job)
    events=read_jsonl(parent_file(job,"timing.jsonl"))
    assert not cfg["pilot"] and len(events)==cfg["checks"]
    occ=read(job,"occupancy.json")["samples"]
    assert len(occ)>1 and not any(x.get("foreign") or x.get("error") for x in occ)
    cards={x["state"].split(",")[0] for x in occ}
    assert len(cards)==1
    arms=list(cfg["arms"])
    items=[]
    for p in P:
        for r in groups(p)[0][16:]:
            items.append((r["id"],p,r["label"],r["tiny"]))
    assert len(items)==506
    pairs={}
    for r in events:
        if r["phase"]=="fit":
            continue
        assert r["phase"] in ("forward","reverse")
        key=(r["id"],r["arm"],r["phase"])
        assert key not in pairs
        pairs[key]=r
    assert len(pairs)==506*2*len(arms)
    times={}
    lat=[]
    for k in arms:
        batch=[]
        for uid,p,_,_ in items:
            a,b=(pairs[uid,k,phase] for phase in ("forward","reverse"))
            assert a["product"]==b["product"]==p
            assert all(a.get(f)==b.get(f) for f in ("positions","score","alert","rect","tau","total","work","rounds"))
            batch.append((a,b))
        t=np.array([[q["ms"] for q in pair] for pair in batch])
        times[k]=t.mean(1)
        for s in ("all",*P):
            ix=[i for i,(_,p,_,_) in enumerate(items) if s in (p,"all")]
            v=t[ix]
            m=[batch[i][0] for i in ix]
            lat.append(dict(product=s,arm=k,n=len(ix),mean=v.mean(),forward=v[:,0].mean(),reverse=v[:,1].mean(),
                    p95=np.percentile(v,95),work=np.mean([q["work"] for q in m]),
                    max_work=max(q["work"] for q in m),rounds=np.mean([len(q["rounds"]) for q in m])))
    rng=np.random.default_rng(15043)
    strata=np.array([p+str(y)+str(t) for u,p,y,t in items])
    boot=np.column_stack([rng.choice(np.flatnonzero(strata==s),size=(4096,(strata==s).sum())) for s in np.unique(strata)])
    report=[]
    for k in arms:
        expired()
        for b in arms:
            if b==k:
                continue
            diff=times[k]-times[b]
            lo,hi=np.percentile(diff[boot].mean(1),[2.5,97.5])
            report.append(dict(arm=k,base=b,mean=diff.mean(),lo=lo,hi=hi,faster=(diff<0).sum()))
    table("paired.csv",report)
    table("phase.csv",lat)
    return dict(source=job,card=cards.pop(),samples=len(occ),bootstrap=4096,n=len(items),arms=arms)

if __name__=="__main__":
    save("summary.json",audit(parents()[0]))
