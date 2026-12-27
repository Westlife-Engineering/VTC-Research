"""C14d. Freeze low-view decisions, then measure paired outcomes offline."""
import numpy as np
from common import OUT,save,parent_file,read_jsonl,sha
from scorecard import read,parents,table,metric,dump_metrics
from semanticpair.score_box import P
from semanticpair.dino_box import SIDES,peak_menu

R=4096
LOW="D336"
HIGH="D784"


def plan(obs):
    # Input subset available from an exact two-peak report.
    ids=[r["id"] for r in obs]
    products=np.array([r["product"] for r in obs])
    first=[r["maps"][LOW] for r in obs]
    alerts=np.array([r["alert"] for r in first],dtype=bool)
    score=np.array([r["score"] for r in first])
    threshold=np.array([r["threshold"] for r in first])
    assert np.array_equal(score>threshold,alerts)
    pts=np.array([r["points"] for r in first])
    distance=np.linalg.norm(pts[:,0]-pts[:,1],axis=1)
    assert (distance>32).all()
    rnd=np.array([sha(("C14d/shuffle/"+u).encode()) for u in ids])
    policies={}
    reference={}
    for s in SIDES:
        absent=np.array([not peak_menu(x,s)[3] for x in pts])
        for domain,take in (("all",np.ones(len(obs),bool)),("alerts",alerts)):
            v={f"distance{n}":take&(distance>n) for n in (64,100,146)}
            v.update(apart=take&absent,never=np.zeros_like(take),always=take)
            quota=np.zeros_like(take)
            weak=np.zeros_like(take)
            for p in P:
                ix=np.flatnonzero((products==p)&take)
                n=int(v["distance100"][ix].sum())
                quota[ix[np.argsort(rnd[ix])[:n]]]=True
                weak[ix[np.lexsort((rnd[ix],score[ix]))[:n]]]=True
            v.update(permuted=quota,weak=weak)
            assert not any((m&~take).any() for m in v.values())
            policies[s,domain]=v
            for key,mask in v.items():
                reference[f"{s}.{domain}.{key}"]=mask
    np.savez_compressed(OUT/"calls.npz",**reference,ids=np.array(ids),distance=distance,
                         score=score,cut=threshold,alerts=alerts)
    return products,alerts,policies


def random_masks(p,take,calls):
    rng=np.random.default_rng(14041)
    a=np.zeros((R,len(p)),dtype=bool)
    for product in P:
        ix=np.flatnonzero(take&(p==product))
        n=int(calls[ix].sum())
        if n:
            order=np.argsort(rng.random((R,len(ix))),axis=1)
            a[np.arange(R)[:,None],ix[order[:,:n]]]=True
        assert (a[:,ix].sum(1)==n).all()
    return a


def main():
    report=parents()[0]
    source=read(report)["source"]
    obs=read_jsonl(parent_file(source,"predictions.jsonl"))
    p,alerts,policies=plan(obs)
    assert len(obs)==506
    # Only now align precomputed outcomes. Ground truth never enters plan().
    items=np.load(parent_file(report,"items.npz"),allow_pickle=False)
    refs={r["id"]:i for i,r in enumerate(obs)}
    ix=np.array([refs[uid] for uid in items["ids"]])
    assert len(ix)==275 and len(set(ix))==275
    labels=np.zeros(len(p),bool)
    labels[ix]=True
    tiny=np.zeros_like(labels)
    tiny[ix]=items["tiny"]
    assert tiny.sum()==213 and (tiny&alerts).sum()==131 and (~labels&alerts).sum()==3
    dense=items["cov"]
    def coverage(name,s,arm):
        z=np.zeros(len(p))
        z[ix]=dense[:,list(items["models"]).index(name),list(items["sides"]).index(s),list(items["arms"]).index(arm)]
        return z
    rows=[]
    by=[]
    random=[]
    for (s,domain),policy in policies.items():
        full=coverage(HIGH,s,"AD")
        take=policy["always"]
        calls=policy["distance100"]
        rand=random_masks(p,take,calls)
        for source_low in ("safe","AD"):
            current=coverage(LOW,s,source_low)
            d=full-current
            benefit=(full>.5).astype(int)-(current>.5)
            base=dict(side=s,domain=domain,low=source_low)
            for pool,positives in (("tiny",tiny),("large",labels&~tiny),("all",labels)):
                shown=take&positives
                cutoff=positives.sum()
                assert shown.sum()>0
                h=dict(**base,pool=pool,n=int(cutoff),shown=int(shown.sum()))
                for name,mask in policy.items():
                    z=np.where(mask,full,current)
                    q=z[shown]
                    active=shown&mask
                    rows.append(dict(**h,arm=name,calls=int(mask.sum()),normal_calls=int((mask&~labels).sum()),
                        positive_calls=int(active.sum()),alerts=int((alerts&positives).sum()),
                        low_full=int(take.sum()) if source_low=="AD" else 0,high_full=int(mask.sum()),
                        half=int((q>.5).sum()),hit=int((q>0).sum()),mean=q.mean(),overall=q.sum()/cutoff,
                        alert_half=int((alerts&positives&(z>.5)).sum()),alert_hit=int((alerts&positives&(z>0)).sum()),
                        gain=int((benefit[active]>0).sum()),loss=int((benefit[active]<0).sum()),
                        delta=d[active].sum()/cutoff))
                    if pool=="tiny":
                        for product in P:
                            show=shown&(p==product)
                            active=show&mask
                            by.append(dict(**base,arm=name,product=product,shown=int(show.sum()),
                                calls=int((mask&(p==product)).sum()),tiny_calls=int(active.sum()),
                                gain=int((benefit[active]>0).sum()),loss=int((benefit[active]<0).sum()),
                                half=int((z[show]>.5).sum()),cover=float(z[show].sum())))
                cases=rand[:,shown]
                pivot=current[shown].sum()
                score=(pivot+cases@d[shown])/cutoff
                half=(current[shown]>.5).sum()+cases@benefit[shown]
                exact=(pivot+d[calls&shown].sum())/cutoff
                h0=(current[shown]>.5).sum()+benefit[shown&calls].sum()
                lo,hi=np.quantile(score,[.025,.975])
                lh,hh=np.quantile(half,[.025,.975])
                random.append(dict(**h,calls=int(calls.sum()),observed=exact,mean=score.mean(),
                      lo=lo,hi=hi,ge=int((score>=exact-1.e-12).sum()),half=int(h0),
                      rand_half=half.mean(),half_lo=lh,half_hi=hh,half_ge=int((half>=h0).sum())))
    table("policies.csv",rows)
    table("matched.csv",random)
    table("by.csv",by)
    estimates=[r for r in rows if r["arm"]=="distance100" and r["pool"]=="tiny"]
    dump_metrics([metric("C14d","dev",f"{r['side']}.{r['domain']}.{r['low']}","covered_mass",r["overall"],
                         "fraction","policies.csv") for r in estimates])
    save("summary.json",dict(source=source,report=report,draws=R,n=506,estimates=estimates,
         note="One rectangle. Fixed low far32 score, threshold and alerts. Higher view can only change localization."))
if __name__=="__main__":
    main()
