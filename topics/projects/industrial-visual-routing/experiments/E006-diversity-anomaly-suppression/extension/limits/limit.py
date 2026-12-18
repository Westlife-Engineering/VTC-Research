"""Retrospective ceilings from already accepted score matrices. Never used to select a model."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from common6 import require

DIR=Path(__file__).resolve().parent
OUT=DIR/'results'
sys.path.insert(0,str(DIR.parent))
sys.path.insert(0,str(DIR.parent/'adaptive'))


@dataclass(frozen=True)
class Point:
    false:int
    tiny:int
    positive:int
    cut:float


def reachable(cal):
    """Exact support of the strict 95% operating threshold under unconstrained row choices."""
    n,m=cal.shape
    require(n*m>0 and np.isfinite(cal).all(),'finite calibration options')
    k=(95*n+99)//100
    low=np.partition(cal.min(1),k-1)[k-1]
    high=np.partition(cal.max(1),k-1)[k-1]
    return np.unique(cal[(cal>=low)&(cal<=high)])


def exceed(v,cuts):
    return len(v)-np.searchsorted(np.sort(v),cuts,side='right')


def favorable_auc(low,high,positive):
    # Most favorable possible credit for every positive-versus-normal pair.
    x=np.sort(low[~positive])
    y=high[positive]
    require(len(x)>0 and len(y)>0,'both classes required')
    lo,hi=(np.searchsorted(x,y,side=side) for side in ('left','right'))
    return int((lo+hi).sum())/(2*len(x)*len(y))


def product(cal,test,positive,micro):
    """Compute feasible false counts and optimal true counts, no model inference."""
    require(len(positive)==len(micro)==len(test) and cal.shape[1]==test.shape[1] and
            np.isfinite(test).all() and not np.any(micro&~positive),'mismatched product')
    thresholds=reachable(cal)
    low,high=test.min(1),test.max(1)
    fp=exceed(low[~positive],thresholds)
    tp=exceed(high[positive],thresholds)
    micro_tp=exceed(high[micro],thresholds)
    # Ascending thresholds. For a fixed minimum false count, the first threshold
    # is at least as good on both objectives as any other at that false count.
    frontier={}
    for i in np.flatnonzero(np.r_[True,np.diff(fp)!=0]):
        frontier[int(fp[i])]=Point(int(fp[i]),int(micro_tp[i]),int(tp[i]),float(thresholds[i]))
    require(len(frontier)>0,'no admissible cutoff')
    return list(frontier.values()),dict(auc=favorable_auc(low,high,positive),first=float(thresholds[0]),
        last=float(thresholds[-1]),attainable=len(thresholds),distinct_fp=len(frontier),
        min_fp=int(fp[-1]),micro=int(micro.sum()),normal=int((~positive).sum()),
        positive=int(positive.sum()),mean_spread=float((high-low).mean()),
        mean_spread_normal=float((high[~positive]-low[~positive]).mean()),
        mean_spread_positive=float((high[positive]-low[positive]).mean()))


def frontier(options,goal):
    """For every exact total of minimum false counts, store the lexicographic best."""
    require(goal in ('micro','all'),'unsupported benefit')
    states={0:(0,0,())}
    for choices in options:
        updated={}
        for f,(u,v,path) in states.items():
            for p in choices:
                key=f+p.false
                a,b=(p.tiny,p.positive) if goal=='micro' else (p.positive,p.tiny)
                pair=u+a,v+b
                if key not in updated or pair>updated[key][:2]:
                    updated[key]=(*pair,path+(p,))
        states=updated
    return states


def best(states,cap):
    feasible=[f for f in states if f<=cap]
    if not feasible:
        return None
    f=max(feasible,key=lambda k:(*states[k][:2],-k))
    return states[f][2]


def report(ds,name,cal,score,cq,tq,controls):
    categories=sorted(set(s['category'] for s in tq))
    p=np.array([bool(s['gold']) for s in tq])
    micro=np.array([bool(s.get('micro')) for s in tq])
    tcat=np.array([s['category'] for s in tq])
    ccat=np.array([s['category'] for s in cq])
    require(set(categories)==set(ccat) and not any(s['gold'] for s in cq) and
            not {s['group_id'] for s in tq}&{s['group_id'] for s in cq},'split mismatch')
    curves,stats=[],[]
    for category in categories:
        ix=tcat==category
        table,meta=product(cal[ccat==category],score[ix],p[ix],micro[ix])
        curves.append(table)
        stats.append(dict(dataset=ds,menu=name,category=category,arms=score.shape[1],**meta))
    aggregate=[]
    witnesses=[]
    for goal in ('micro','all'):
        states=frontier(curves,goal)
        for ref,cap in controls.items():
            path=best(states,cap)
            def total(k):
                return sum(getattr(row,k) for row in path) if path else ''
            header=dict(dataset=ds,menu=name,reference=ref,fp_cap=cap,objective=goal)
            aggregate.append(dict(**header,arms=score.shape[1],possible=int(path is not None),
                fp_minimum=min(states),fp=total('false'),micro_tp=total('tiny'),tp=total('positive'),
                auroc_ceiling=np.mean([r['auc'] for r in stats]),n_micro=int(micro.sum()),
                n_positive=int(p.sum()),n_normal=int((~p).sum())))
            if path is not None:
                require(total('false')<=cap and len(path)==len(categories),'invalid DP witness')
                for cat,row in zip(categories,path,strict=True):
                    witnesses.append(dict(**header,category=cat,cut=row.cut,fp=row.false,
                                          micro_tp=row.tiny,tp=row.positive))
    return aggregate,stats,witnesses
