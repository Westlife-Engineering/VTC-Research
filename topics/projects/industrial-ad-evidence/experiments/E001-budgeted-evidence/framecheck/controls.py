"""Aggregate paired comparisons without reusing one item as four independent views."""
from statistics import mean
import numpy as np

from framecheck.frames import offset
from framecheck.risk import risk

SEED = 91271
DRAWS = 2048


def paired_ci(predictions):
    rng = np.random.default_rng(SEED)
    # Rectangular index by source. Resample a workpiece with all predictions together.
    ids = rng.integers(0,24,size=(DRAWS,4,24)) + 24*np.arange(4)[None,:,None]
    rows = []
    for anchor in ("pad","original"):
        for arm in ("mean","full"):
            for label in (("miss","win") if arm == "mean" else ("miss",)):
                cache = {}
                for rule in ("eccentric","flip","shift","opposite","pair"):
                    g = [r for r in predictions if (r["anchor"],r["arm"],r["rule"])==(anchor,arm,rule)]
                    assert [r["index"] for r in g] == list(range(96))
                    y = np.array([r[label] for r in g],bool)[ids]
                    pos = y[...,None] & ~y[...,None,:]
                    z = np.array([r["score"] for r in g])[ids]
                    a, b = z[...,None],z[...,None,:]
                    dims = (1,2,3)
                    numer = (pos & (a>b)).sum(dims) + .5*(pos & (a==b)).sum(dims)
                    denom = pos.sum(dims)
                    cache[rule] = numer[denom>0]/denom[denom>0]
                for rule,t in cache.items():
                    for ref in (("none","eccentric","flip") if rule in ("shift","pair") else ("none",)):
                        delta = t if ref=="none" else t-cache[ref]
                        if len(delta):
                            lo,hi = np.quantile(delta,[.025,.975])
                            rows.append(dict(anchor=anchor,arm=arm,label=label,rule=rule,subtract=ref,
                                             draws=len(delta),lo=lo,hi=hi))
    return rows


def motion(items):
    rows = []
    for arm in ("mean","full"):
        valid = []
        for i,r in enumerate(items):
            a, b = (r[arm,v] for v in ("shift","opposite"))
            if a["point"] is None or b["point"] is None:
                continue
            delta = [(x-y)/280 for x,y in zip(offset(i,"shift"),offset(i,"opposite"))]
            residual = [x-y for x,y in zip(a["point"],b["point"])]
            # Forward difference equals the prescribed shift plus inverse-map residual.
            proj = 1 + sum(x*y for x,y in zip(delta,residual))/sum(x*x for x in delta)
            valid.append(dict(proj=proj,error=risk(a["point"],[b["point"]]),
                both=a["hit"]*b["hit"],center=r["center"],
                near=int(max(risk(t["point"],[]) for t in (a,b)) <= .1)))
        for cohort,sub in (("both_valid",valid),("offcenter",[x for x in valid if not x["center"]])):
            for span,g in (("all",sub),("within_0.10",[x for x in sub if x["error"]<=.1])):
                if g:
                    rows.append(dict(arm=arm,cohort=cohort,span=span,n=len(g),both=sum(x["both"] for x in g),
                        near_center=sum(x["near"] for x in g),mean_projection=mean(x["proj"] for x in g),
                        mean_residual=mean(x["error"] for x in g)))
    return rows
