"""Threshold-free, post-hoc development diagnostics on the complete 90-cell subgrid."""
import argparse
from itertools import combinations
import numpy as np

from analysis6 import checked_csv
from common6 import csv_rows, require
from contrasts import FACTOR_CELLS, _inventory
from design import CELLS, COMBINED, OUT, STATES
from freeze import check, install
from stages import load_scores
from stats_bootstrap6 import REPS, SEED, groups_for, multiplicities


def draws(query,score):
    y=np.array([s['gold'] for s in query],dtype=int)
    label=[0 if not s['gold'] else 1 if s.get('micro') else 2 for s in query]
    units=groups_for([s['group_id'] for s in query],label)
    rng=np.random.default_rng(np.random.SeedSequence(SEED).spawn(2)[1])
    w=np.vstack([np.ones((1,len(query)),dtype=np.int32),multiplicities(units,rng,REPS)])
    roc,ap=[],[]
    for s in score.T:
        order=np.argsort(-s,kind='stable')
        start=np.flatnonzero(np.r_[True,s[order][1:]!=s[order][:-1]])
        weights=w[:,order]
        hit=np.add.reduceat(weights*y[order],start,axis=1)
        total=np.add.reduceat(weights,start,axis=1)
        positive=hit.cumsum(axis=1)
        negative=total-hit
        all_seen=total.cumsum(axis=1)
        precision=positive/np.maximum(1,all_seen)
        roc.append((negative*(2*positive-hit)).sum(axis=1)/(2*positive[:,-1]*negative.sum(axis=1)))
        ap.append((hit*precision).sum(axis=1)/positive[:,-1])
    return dict(auroc=np.asarray(roc).T,ap=np.asarray(ap).T)


def band(vectors):
    v=np.asarray(vectors)
    return float(np.quantile(np.max(np.abs(v[:,1:]-v[:,:1]),axis=0),.95))


def describe(values,radius):
    lo,hi=np.quantile(values[1:],[.025,.975])
    return dict(point=values[0],low=lo,high=hi,joint_low=values[0]-radius,joint_high=values[0]+radius)


def response(values):
    col={key:i for i,key in enumerate(FACTOR_CELLS)}
    a_levels=('base','mid','ap')
    for a in a_levels:
        for weight in (2,4,8):
            def get(d):
                return values[:,[col[(d,a,weight,*s)] for s in STATES]]
            parts=get('res')-get('base')
            yield (a,weight),parts


def tables(estimates,ds='KSDD2',phase='dev'):
    inventory=list(_inventory({key:i for i,key in enumerate(FACTOR_CELLS)}))
    effects,simple,third=[],[],[]
    for metric,values in estimates.items():
        meta=dict(dataset=ds,phase=phase,metric=metric)
        for order in (1,2):
            specs=[s for s in inventory if len(s.changes)==order]
            obs=[s.evaluate(values) for s in specs]
            joint=band([s.mean(1) for s in obs])
            for s,v in zip(specs,obs,strict=True):
                effects.append(dict(**meta,**s.description,**describe(v.mean(axis=1),joint),
                    positive=int((v[0]>1.e-12).sum()),negative=int((v[0]<-1.e-12).sum()),
                    minimum=v[0].min(),maximum=v[0].max(),backgrounds=v.shape[1],family=len(specs)))
        conditional=dict(response(values))
        joint=band([s.mean(1) for s in conditional.values()])
        for (a,w),v in conditional.items():
            simple.append(dict(**meta,A=a,weight=w,family=len(conditional),**describe(v.mean(1),joint),
                          **{b+'_'+c:v[0,i] for i,(b,c) in enumerate(STATES)}))
        triplets={}
        for a,b in combinations(('base','mid','ap'),2):
            def contrast(lam):
                return (conditional[b,lam]-conditional[a,lam]).mean(axis=1)
            for u,v in combinations((2,4,8),2):
                triplets[a,b,u,v]=contrast(v)-contrast(u)
        joint=band(list(triplets.values()))
        for (a,b,u,v),x in triplets.items():
            third.append(dict(**meta,from_A=a,to_A=b,from_weight=u,to_weight=v,
                              family=len(triplets),**describe(x,joint)))
    return dict(effects=effects,residual=simple,third=third)


def run(verify):
    install()
    q,m=load_scores('dev','KSDD2',check())
    names=[CELLS[x] for x in FACTOR_CELLS]
    estimates=draws(q,m[:,[COMBINED.index(x) for x in names]])
    dev={r['arm']:r for r in csv_rows(OUT/'development.csv')}
    for k,z in estimates.items():
        np.testing.assert_allclose(z[0],[float(dev[a][k]) for a in names],rtol=0,atol=1.e-12)
    for name,rows in tables(estimates).items():
        print(name,checked_csv(OUT/f'development_{name}.csv',rows,verify))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    run(parser.parse_args().verify)
