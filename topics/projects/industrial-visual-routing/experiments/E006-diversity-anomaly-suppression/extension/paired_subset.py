"""Matched subsets of the archived whole-group bootstrap. Arm order never influences draws."""
import numpy as np
from common6 import require
from statistics6 import _prepare
from stats_bootstrap6 import SEED, REPS, product_estimates, aggregate, intervals


def values(ds,arms,cq,cs,tq,ts,calibration,*,reps=REPS):
    arms=tuple(arms)
    cal=_prepare(ds,'cal',cq,cs,arms,None)
    test=_prepare(ds,'test',tq,ts,arms,None)
    require(cal.products.keys()==test.products.keys() and not cal.ids&test.ids
            and not cal.groups&test.groups,'groups')
    c,t=map(np.random.default_rng,np.random.SeedSequence(SEED).spawn(2))
    results=[]
    for cat,ti in test.products.items():
        ci=cal.products[cat]
        cuts=np.asarray([calibration.cuts[cat][a] for a in arms])
        results.append(product_estimates(cal.scores[ci],test.scores[ti],test.labels[ti],
                     [cal.samples[i]['group_id'] for i in ci],[test.samples[i]['group_id'] for i in ti],
                     cuts,reps,c,t))
    return aggregate(results)


def bands(ds,arms,results,pairs,family,metrics=('micro_tp','fp','tp','auroc','ap','micro_at_05')):
    require(len(set(pairs))==len(pairs) and all(a!=b for a,b in pairs),'repeated contrasts')
    lhs,rhs=zip(*pairs)
    left=[arms.index(a) for a in lhs]
    right=[arms.index(a) for a in rhs]
    for k in metrics:
        d=results[k][:,left]-results[k][:,right]
        points=d[0]
        valid=np.all(np.isfinite(d[1:]),axis=1)
        require(valid.any() and np.isfinite(points).all(),'undefined joint family')
        radius=float(np.quantile(np.abs(d[1:][valid]-points).max(1),.95,method='linear'))
        low,high,n=intervals(d)
        for j,(a,b) in enumerate(pairs):
            yield dict(dataset=ds,group=family,arm=a,reference=b,metric=k,delta=points[j],
                       low=low[j],high=high[j],valid=int(n[j]),radius=radius,joint_low=points[j]-radius,
                       joint_high=points[j]+radius,family=len(pairs),joint_valid=int(valid.sum()))


def paired(ds,arms,cq,cs,tq,ts,calibration,families,known=()):
    order=tuple(dict.fromkeys(a for v in families.values() for pair in v for a in pair))
    cols=[arms.index(a) for a in order]
    estimate=values(ds,order,cq,cs[:,cols],tq,ts[:,cols],calibration)
    check={(x['arm'],x['reference'],x['metric']):x for x in known}
    rows=[]
    n=0
    for group,pairs in families.items():
        for row in bands(ds,order,estimate,pairs,group):
            prior=check.get((row['arm'],row['reference'],row['metric']))
            if prior is not None:
                require(all(abs(row[k]-float(prior[k]))<1.e-12 for k in ('delta','low','high','valid')),
                        'bootstrap draw disagreement')
                n+=1
            rows.append(row)
    require(not check or n>0,'no bootstrap witness')
    return rows
