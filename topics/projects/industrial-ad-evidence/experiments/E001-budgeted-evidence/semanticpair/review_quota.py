"""C16b. Freeze equal per-product review counts, then compare against outcomes."""
from collections import defaultdict
import numpy as np
from common import OUT,sha,read_jsonl,parent_file,expired,save
from scorecard import read,parents,table
from semanticpair.review import AREAS,VIEWS,points
from semanticpair.score_box import P

R=4096


def rankers(q,area):
    low=q["output"][VIEWS[0]]
    t=low["report"][str(area)]
    pos=points(np.array(low["centers"]["VH"]),low["n"])
    vh=np.linalg.norm(pos[0]-pos[1])
    inc=sum(t["contains"])
    return dict(raw=q["distance"],corrected=vh,close=-q["distance"],apart=not t["fit"],
                compact=t["margin"],spread=-t["margin"],missed=2-inc,shift=abs(vh-q["distance"]))


def quotas(rows):
    early=np.array([r["early"] for r in rows])
    p=np.array([r["product"] for r in rows])
    far=np.array([r["far"] for r in rows])
    key=np.array([sha(("C16b-v1/"+r["id"]).encode()) for r in rows])
    settings=defaultdict(lambda:np.zeros(len(rows),bool))
    for area in AREAS:
        for prod in P:
            ix=np.flatnonzero(early&(p==prod))
            n=int(far[ix].sum())
            info=[rankers(rows[i],area) for i in ix]
            for name in info[0]:
                scores=np.array([v[name] for v in info],float)
                top=ix[np.lexsort((key[ix],-scores))[:n]]
                settings[area,name][top]=True
        assert np.array_equal(settings[area,"raw"],far)
    assert all(a.sum()==53 and not np.any(a&~early) for a in settings.values())
    return settings


def randomize(rng,eligible,p,action):
    out=np.zeros((R,len(p)),bool)
    for prod in P:
        ix=np.flatnonzero(eligible&(p==prod))
        n=int(action[ix].sum())
        if n:
            take=ix[np.argsort(rng.random((R,len(ix))),axis=1)[:,:n]]
            out[np.arange(R)[:,None],take]=True
    return out


def main():
    source,job=parents()[:2]
    assert read(job)["source"]==source
    records=read_jsonl(parent_file(source,"predictions.jsonl"))
    plan=quotas(records)
    ids=[r["id"] for r in records]
    np.savez_compressed(OUT/"actions.npz",ids=ids,**{str(a)+"."+k:v for (a,k),v in plan.items()})
    # No labels or areas before this point.
    f=np.load(parent_file(job,"counts.npz"),allow_pickle=False)
    assert list(f["ids"])==ids
    p,early,tiny,need,far=(f[k] for k in ("products","early","tiny","need","far"))
    rng=np.random.default_rng(1616)
    size=f["size"]
    hits=f["hits"]
    report=[]
    for (area,k),take in plan.items():
        expired()
        j=AREAS.index(area)
        for scope,eligible in (("all",early),("tiny",early&tiny)):
            null=randomize(rng,eligible,p,take)
            for arm in ("twin","zero","p25","one","far_one"):
                idx=list(f["arms"]).index(arm)
                low=hits[:,0,j,idx]
                high=hits[:,1,j,idx]
                for outcome,a,b in (("half",2*low>=size,2*high>=size),("cover",low/size,high/size)):
                    d=(b.astype(float)-a)*early
                    start=np.where(need,b,a).sum()
                    got=start+d[take].sum()
                    dist=start+(null*d[None]).sum(1)
                    report.append(dict(area=area,ranker=k,scope=scope,arm=arm,outcome=outcome,extra=take.sum(),
                        overlap=(far&take).sum(),micro=(tiny&take).sum(),start=start,value=got,null=dist.mean(),
                        lo=np.quantile(dist,.025),hi=np.quantile(dist,.975),atleast=(dist>=got-1.e-12).sum()))
    table("quota.csv",report)
    save("summary.json",dict(source=source,job=job,draws=R,n=len(plan),seed=1616,
        note="Batch quota. Exact same within-product assigned total. Tiny-only reassignment is post-hoc."))
if __name__=="__main__":
    main()
