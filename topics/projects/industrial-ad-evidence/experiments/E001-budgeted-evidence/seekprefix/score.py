"""Aggregate DINO61a results. Model service acquisition cost stays separate from review area."""
import numpy as np
from scipy.stats import hypergeom
from common import OUT,expired,parent_file,save
from scorecard import parents,read,table
from seekprefix.review import TARGET,STEPS,POLICIES,K,CUT,ORDER
from contrast.score import P

BUDGETS=(32768,65536,98304,131072,196608)
NBOOT=4096


def main():
    job,plan=parents()[:2]
    cfg=read(job)
    assert cfg["plan"]==plan and tuple(cfg["policies"])==POLICIES and cfg["audited"]==21330
    with np.load(parent_file(job,"observed.npz")) as f:
        pos,tiny,area,reach,mark,totals=[f[k] for k in ("pos","tiny","area","reached","mark","totals")]
    info=read(plan,"ids.json")
    p,flag,early,ms,calls=[np.array([r[k] for r in info]) for k in ("product","flag","early","ms","calls")]
    assert (flag&pos).sum()==221 and (flag&tiny).sum()==160 and (flag&~pos).sum()==16
    assert np.allclose(ms.mean(axis=(0,2)),[12.53114955,17.87893631,14.85068993])
    assert (calls[:,1]==(calls[:,0]|early)).all()
    rng=np.random.default_rng(6101)
    weights=np.zeros((NBOOT,len(info)),float)
    mix=np.zeros(len(info))
    for name in P:
        m=p==name
        n=m.sum()
        weights[:,m]=rng.multinomial(n,np.full(n,1/n),size=NBOOT)
        for g,wt in ((pos,.01),(~pos,.99)):
            mix[g&m]=wt/(g&m).sum()/len(P)
    assert abs(mix.sum()-1)<1.e-10
    def interval(x):
        return np.quantile(weights@x,[.025,.975])
    body=[];product=[];curve=[];balance=[];paired=[];service=[];steps=[];extra=[]
    for t,goal in enumerate(TARGET):
        expired()
        for a,name in enumerate(POLICIES):
            for b,block in enumerate(STEPS):
                v=reach[:,b,t,a]
                found=v<=K
                used=np.where(flag,np.minimum(K,v),0).astype(np.int64)
                assert used[~pos].sum()==16*K
                steps.append(dict(goal=goal,arm=name,block=block,found=found.sum(),tiny=found[tiny].sum(),
                                  total=used.sum(),blocks=used.sum()//block))
            r=reach[:,0,t]
            v=r[:,a]
            found=v<=K
            used=np.where(flag,np.minimum(K,v),0).astype(np.int64)
            if name in ORDER:
                assert (found==(totals[:,a]>=goal)).all()
            changed=mark[:,0,t]>0
            mask=flag&pos
            upper=(pos&(area>=goal))
            body.append(dict(goal=goal,arm=name,alerts=flag.sum(),found=found.sum(),tiny=found[tiny].sum(),
                             missed_alert=(mask&~found).sum(),impossible=(pos&~upper).sum(),
                             impossible_alert=(mask&~upper).sum(),early_found=found[early].sum(),
                             total=used.sum(),spent_positive=used[pos].sum(),normal=used[~pos].sum(),
                             avg_alert=used[flag].mean(),median=np.median(used[flag]),p95=np.quantile(used[flag],.95),
                             per_item01=mix@used,normal01=mix[~pos]@used[~pos],
                             equal_tiny=np.mean([found[(p==q)&tiny].mean() for q in P])))
            for q in P:
                subset=p==q
                baseline=r[:,0]<=K
                product.append(dict(goal=goal,arm=name,product=q,positive=pos[subset].sum(),tiny=tiny[subset].sum(),
                                    found=found[subset].sum(),micro=(found&tiny&subset).sum(),alerts=flag[subset].sum(),
                                    fp=(flag&~pos&subset).sum(),total=used[subset].sum(),
                                    rescue=(found&~baseline&subset).sum(),loss=(~found&baseline&subset).sum()))
            for j in ([0,POLICIES.index("blockstart")] if name=="location" else
                      [0,1,2] if name=="zoom" else [0]):
                baseline=r[:,j]<=K
                delta=found.astype(int)-baseline.astype(int)
                diff=used-np.where(flag,np.minimum(K,r[:,j]),0)
                dl,dh=interval(delta)
                ul,uh=interval(diff)
                paired.append(dict(goal=goal,arm=name,baseline=POLICIES[j],up=(delta>0).sum(),down=(delta<0).sum(),
                                   tiny_up=(delta[tiny]>0).sum(),tiny_down=(delta[tiny]<0).sum(),
                                   found_lo=dl,found_hi=dh,spent_delta=diff.sum(),spent_lo=ul,spent_hi=uh))
            if name in ("location","blockstart","mixed"):
                extra.append(dict(goal=goal,arm=name,partial=changed.sum(),tiny=changed[tiny].sum(),
                                  found=found[changed].sum(),total=used[changed].sum(),
                                  continued=(used[changed]-mark[changed,0,t]).sum()))
            if name in ("mixed","either11","high11","zoom"):
                trigger=(r[:,0]>CUT)&early
                if name=="zoom":
                    estimates=dict(replace=np.where(trigger[:,None],ms[:,1],ms[:,0]),
                                   repeat=ms[:,0]+trigger[:,None]*ms[:,1])
                    paid=trigger
                else:
                    estimates=dict(measured=ms[:,a])
                    paid=calls[:,a]&early
                assert not (paid&~flag).any()
                for law,cost in estimates.items():
                    service.append(dict(goal=goal,arm=name,law=law,extra=paid.sum(),normal=paid[~pos].sum(),
                                        tiny=paid[tiny].sum(),mean=cost.mean(),p95=np.quantile(cost,.95),
                                        peak=cost.max(),per_item01=mix@cost.mean(1),normal_ms=cost[~pos].mean()))
            caps=np.arange(0,K+1,64)
            expense=np.minimum(used[:,None],caps).sum(0)
            num=(v[:,None]<=caps).sum(0)
            micro=(v[tiny,None]<=caps).sum(0)
            boost=np.array([int((early&(r[:,0]>CUT)).sum()) if c>CUT else 0 for c in caps])
            for idx,c in enumerate(caps[1:],1):
                curve.append(dict(goal=goal,arm=name,cap=c,found=num[idx],tiny=micro[idx],
                                  total=expense[idx],normal=16*c,
                                  extra=boost[idx] if name=="zoom" else (calls[:,a]&early).sum() if a in (1,2) else 0))
            for budget in BUDGETS:
                j=np.searchsorted(expense,budget,side="right")-1
                l=min(j+1,len(caps)-1)
                prob=0. if j==l else (budget-expense[j])/(expense[l]-expense[j])
                def avg(x):
                    return x[j]+prob*(x[l]-x[j])
                balance.append(dict(goal=goal,arm=name,budget=budget,spent=avg(expense),lower=caps[j],upper=caps[l],
                                    weight=prob,expected_found=avg(num),expected_tiny=avg(micro),
                                    extra=avg(boost) if name=="zoom" else (calls[:,a]&early).sum() if a in (1,2) else 0))
        # Exact expectation for an independent uniform permutation of each original set.
        caps=np.arange(0,K+1,64)
        hit=hypergeom.sf(goal-1,K,totals[flag,0,None],caps[None,:])
        hit[:,0]=0
        assert np.array_equal(hit[:,-1],totals[flag,0]>=goal)
        costs=np.r_[0.,np.cumsum((1-hit[:,:-1]).sum(0)*64)]
        for j,c in enumerate(caps[1:],1):
            curve.append(dict(goal=goal,arm="random_exact",cap=c,found=hit[:,j].sum(),tiny=hit[tiny[flag],j].sum(),
                              total=costs[j],normal=16*c,extra=0))
    for n,v in dict(summary=body,products=product,curve=curve,balance=balance,paired=paired,
                    models=service,steps=steps,partial=extra).items():
        table(n+".csv",v)
    save("summary.json",dict(inputs=parents(),items=len(pos),trials=len(body),blocks=STEPS,
                             target=TARGET,orders=POLICIES,bootstrap=NBOOT,seed=6101,raw=cfg))


if __name__=="__main__":
    main()
