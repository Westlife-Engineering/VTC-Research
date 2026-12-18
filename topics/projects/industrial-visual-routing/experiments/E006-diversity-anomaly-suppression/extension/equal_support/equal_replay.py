"""P15. Hold expected replacement and critical-cell dose fixed across moment controls."""
import argparse
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import unittest

import numpy as np
from common6 import ALL, R, cohort, digest, hashfile, keyset, load, put, require, run_dir
from verification.archived import install

DIR=Path(__file__).resolve().parent
sys.path[:0]=[str(DIR.parent),str(DIR.parent/'moments')]
from authority import AUTH, install as authorize
authorize()
from equal_support import design as math, quantile
import replay_moments as last
from replay_moments import design as prev, dr, SPLITS, read, HOST, KEEP, ANCHOR, normal_response
from cache_maps import open_column, ORDERS

ROOT=R/'extension/equal_support'
OUT=DIR/'results'
LOCK=ROOT/'protocol.json'
FILES=('PLAN.md','MATH.md','design.py','cut.cpp','quantile.py','test_design.py','test_equal.py',
       'equal_replay.py','analytic.py','lp_check.py','assess_equal.py','../authority.py',
       '../adaptive/cache_maps.py','../matched/utilities.py','../moments/expectation.py')
OPS=prev.OPS
KEY=OPS.index(prev.KEY['top',0.,6])
COLS=prev.COLS
ORD=np.asarray([ORDERS.index(a) for a in prev.FORMULA])
SEEDS=prev.SEEDS
GROUP=math.GROUP
DOSES=math.DOSES
SIDE=('high','low','rise','fall')
GRID=tuple(product(GROUP,DOSES))
P3='EQ0000'
REFERENCE={P3:prev.REFERENCE[prev.P3]}
DESIGN={P3:dict(arm=P3,group='reference',dose='',direction='P3',seed=0)}
POS={}
for g,s,z,i in product(GROUP,DOSES,SIDE,SEEDS):
    a=f'EQ{len(DESIGN):04d}'
    DESIGN[a]=dict(arm=a,group=g,dose=s,direction=z,seed=i)
    POS[g,s,z,i]=a
PATHS=tuple(DESIGN)
ONLY=tuple('ONLY_'+v for v in PATHS)
REM=tuple('REM_'+v for v in PATHS)
ARMS=ALL+PATHS+ONLY+REM
require(OPS[KEY]=='U53' and tuple(prev.GROUP)==GROUP and len(set(ARMS))==len(ARMS)==1747 and
        len(PATHS)==561 and len(COLS)==19,'equal support design')


def tag(phase,ds):
    return 'equal-'+('dev' if phase=='dev' else phase+'-'+ds)


def features(phase,ds):
    u=read(phase,ds)[:,KEY,:][:,KEEP]
    choices=open_column(ds,phase,'order')[:,ORD]
    c=math.replacement_cost(choices[:,KEEP],choices[:,ANCHOR])
    require(u.shape==c.shape and np.max(abs(u*6-np.rint(u*6)))<1.e-12 and
            np.max(abs(c*192-np.rint(c*192)))<1.e-12,'bad grid')
    return u,c


def expand(prob,high):
    n=len(prob)
    require(prob.shape==(n,4,7,2,19) and high.shape==(n,) and high.dtype==bool,'grid shape')
    flat=prob.reshape(n,len(GRID),2,19)
    rev=np.where(high[:,None,None,None],flat,flat[:,:,::-1])
    return np.concatenate((flat,rev),axis=2)


def decide(prob,high,coins):
    n=len(prob)
    choices=prev.sample(prob.reshape(n,len(GRID),2,19),coins)
    flip=np.where(high[:,None,None,None],choices,choices[:,:,::-1])
    full=np.concatenate((choices,flip),axis=2)
    require(np.array_equal(full,prev.sample(expand(prob,high).reshape(n,2*len(GRID),2,19),coins)
                           .reshape(full.shape)),'incorrect gate orientation')
    zero=full[:,::len(DOSES)].reshape(n,-1,len(SEEDS))
    require(np.all(zero==zero[:,0:1]),'zero control')
    return full.reshape(n,-1)


def choose(phase,ds):
    refs,q=cohort(ds,phase)
    old=last.parent.assignments(phase,ds,q)['EL1339']
    maps=last.parent.prior.maps
    m=last.parent.prior.design.m
    z=maps.fields(phase,ds,maps.check())[:,m.PATHS.index(m.P3)]
    u,c=features(phase,ds)
    coin=prev.coins([s['sha256'] for s in q])
    n=len(q)
    require(n==len(set(s['sha256'] for s in q)) and np.all((old>=0)&(old<len(HOST))) and
            len(z)==len(u)==len(coin)==n and np.isfinite(z).all(),'input images')
    choice=np.full((n,len(PATHS)),-1,np.int16)
    shift=np.full(choice.shape,np.nan)
    choice[:,0]=HOST[old]
    prob=np.empty((n,4,7,2,19))
    aux={}
    lookup=np.full(len(ALL),-1,int)
    lookup[HOST]=np.arange(len(HOST))
    for cat in sorted(refs):
        ids=np.flatnonzero([row['category']==cat for row in q])
        require(len(ids)>0 and (choice[ids,1:]==-1).all()
                and not {a['group_id'] for a in refs[cat]}&{q[i]['group_id'] for i in ids},'scope')
        y=normal_response(ds,cat)
        prob[ids],info=math.distribution(u[ids],c[ids],prev.nuisance(y[:,KEEP]))
        for k,v in info.items():
            if k not in aux:
                aux[k]=np.empty((n,*v.shape[1:]),v.dtype)
            aux[k][ids]=v
        choice[ids,1:]=decide(prob[ids],z[ids]>=2.,coin[ids])
        mu=y.mean(0)
        shift[ids]=mu[lookup[choice[ids]]]-mu[ANCHOR]
    require(np.isin(choice[:,1:],COLS).all() and np.isfinite(shift).all() and
            np.isfinite(prob).all(),'incomplete')
    return q,dict(choices=choice,shift=shift,probability=prob,coin=coin,risk=z,utility=u,cost=c,**aux)


def gather(scores,choices,shift):
    require(scores.shape==(len(choices),len(ALL)) and scores.dtype==np.float64 and
            choices.shape==shift.shape==(len(scores),len(PATHS)) and np.isin(choices,HOST).all()
            and np.isin(choices[:,1:],COLS).all() and np.isfinite(shift).all(),'score indexing')
    raw=np.take_along_axis(scores,choices,axis=1)
    result=np.column_stack((scores,raw,scores[:,[HOST[ANCHOR]]]+shift,raw-shift))
    require(result.shape==(len(scores),len(ARMS)) and np.isfinite(result).all(),'answer lookup')
    return result


def policy(phase,ds):
    return SimpleNamespace(design=sys.modules[__name__],OUT=OUT,
            INPUTS=(*last.policy(phase,ds).INPUTS,last.tag(phase,ds)),tag=tag,choose=choose,LOCK=LOCK,check=check)


def data(phase,ds,stamp):
    return dr.data(policy(phase,ds),phase,ds,stamp)


def spec():
    return dict(sources={k:hashfile(DIR/k) for k in FILES},library=hashfile(quantile.LIB),
        prior=last.check(),authorization=AUTH,inventory=list(DESIGN.values()),seed=42,draws=2000,
        dev={k:hashfile(OUT/(k+'.csv')) for k in ('development','inventory')},
        keys={tag(p,d):keyset(cohort(d,p)[1]) for p,d in SPLITS},
        inputs={k:hashfile(run_dir(k)/'accepted.json') for p,d in SPLITS
                for k in (*policy(p,d).INPUTS,dr.previous.tag(p,d))})


def check():
    lock=load(LOCK)
    require(lock['stamp']==digest(lock['spec']) and lock['spec']['study']==spec(),'P15 changed')
    return lock['stamp']


def seal(archive):
    before=spec()
    dr.preview(policy('dev','KSDD2'),True)
    suite=unittest.defaultTestLoader.loadTestsFromNames(('equal_support.test_design','equal_support.test_equal'))
    tests=unittest.TextTestRunner(verbosity=2).run(suite)
    require(not LOCK.exists() and tests.wasSuccessful() and not tests.skipped
            and tests.testsRun>=14 and before==spec(),'preflight')
    body=dict(parent=archive,study=before,tests=tests.testsRun,keys=before['keys'])
    put(LOCK,dict(stamp=digest(body),spec=body,sealed=time.time()))
    print('sealed',check())


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('preview','seal','replay'))
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    archive=install()
    if args.action=='preview':
        dr.preview(policy('dev','KSDD2'),args.verify)
    elif args.action=='seal':
        seal(archive)
    else:
        for ph,ds in SPLITS:
            dr.stage(policy(ph,ds),ph,ds,args.verify)
            data(ph,ds,check())
