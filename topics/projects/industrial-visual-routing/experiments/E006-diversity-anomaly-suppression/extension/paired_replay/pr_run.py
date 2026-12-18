"""P26c. Full recalibration and identical group draws for all paired outcomes."""
from argparse import ArgumentParser
from pathlib import Path
import time
import unittest
import numpy as np

import pr_input as pi
from pr_input import hd
from hf_decompose import (load,digest,hashfile,require,run_dir,DS,s,REF,p,R,AUTH,allocate,
                          checked_csv,install)
from common6 import keyset
from draw_run import registered
from route_statistics import METRICS,RAW,REPS,SEED

HERE=Path(__file__).resolve().parent
ROOT=R/'extension/paired_replay'
LOCK=ROOT/'protocol.json'
OUT=HERE/'results'
FILES=('PLAN.md','pr_input.py','test_pr_input.py','pr_run.py','../draw_run.py',
       '../route_statistics.py','../conditional/resample.py','../../stats_bootstrap6.py',
       '../../statistics6.py','../operations/control.py','../authority.py')
FOCUS=('HP00467','HP00474','HP00629','HP01271','HP01365')


def tag(d):
    return 'paired-replay-draw-'+d


def source(d):
    return 'paired-replay-raw-'+d


def previous(d):
    return 'gate-recheck-assess-'+d


def prior(d):
    meta=load(run_dir(previous(d))/'accepted.json')
    v=meta['config']
    require(v['dataset']==d and v['stamp']==load(R/'extension/gate_limits/witness.json')['stamp']and
      v['arms'][:24]==list(REF) and v['seed']==SEED and v['repetitions']==REPS and
      tuple(v['parents'])==('gate-recheck-raw-'+d,),'P23 prior')
    return v


def spec():
    a=pi.setup()
    return dict(authorization=AUTH,stamp=a,recheck=hashfile(run_dir(hd.TAG)/'accepted.json'),
      sources={k:hashfile(HERE/k)for k in FILES},draws=REPS,seed=SEED,
      before={d:[hashfile(run_dir(previous(d))/'accepted.json'),digest(prior(d))]for d in DS},
      controls=list(REF),endpoints=list(pi.endpoints()),metrics=list(METRICS),raw=list(RAW),
      cases=digest(pi.rows()),focus=list(FOCUS))


def check():
    info=load(LOCK)
    require(info['stamp']==digest(info['design'])==digest(spec()),'P26c signature')
    return info['stamp']


def smoke():
    suite=unittest.defaultTestLoader.loadTestsFromName('test_pr_input')
    r=unittest.TextTestRunner(verbosity=1).run(suite)
    require(r.wasSuccessful()and not r.skipped and r.testsRun>=3,'input regression')
    design=spec()
    for d in DS:
        names,(q,a),(u,x),cuts=pi.build(d)
        print('inputs',d,len(names),a.shape,x.shape,cuts.digest,flush=True)
    return design


def audit(d,names,stamp):
    v,b,cats=s.rs.read_draws(tag(d),d,names,stamp,[source(d)])
    parent=prior(d)
    u,a,prods=s.rs.read_draws(previous(d),d,parent['arms'],parent['stamp'],list(parent['parents']))
    require(cats==prods,'product order')
    for new,old in ((v,u),(b,a)):
        for k in old:
            require(np.array_equal(new[k][:,:len(REF)],old[k][:,:len(REF)]),'P23 '+d+' '+k)
    observed=np.stack([v[k][0]for k in METRICS],1)
    j=DS.index(d)
    ne=len(pi.endpoints())
    z=run_dir(hd.TAG)/'totals.npz'
    with np.load(z,allow_pickle=False)as f:
        reference=np.vstack((f['pooled_controls'][j,0],f['direct'][j,:,0,0],
                             f['pooled_observed'][j,:,0,0,pi.BM]))
    measured=np.vstack((observed[:len(REF)],observed[ne:]))
    require(np.array_equal(measured[:,:3],reference[:,:3])and
            np.allclose(measured[:,3:],reference[:,3:],atol=1e-12,rtol=0),'P26 estimates')
    print('P23 matched draws',d,len(REF),REPS,'P26 worst',np.max(np.abs(measured-reference)),flush=True)


def process(d,workers,verify):
    start=time.time()
    stamp=check()
    names,(q,a),(u,x),cuts=pi.build(d)
    require(len(names)==len(pi.endpoints())+1506+1488,'column count')
    base=run_dir(source(d))if verify else allocate(source(d),[run_dir(hd.TAG).name],stamp=stamp,
         columns=list(names),dataset=d)
    groups=sorted(cuts.cuts)
    values=np.array([[cuts.cuts[c][k]for k in names]for c in groups])
    arrays=p.compress(base/'answers.npz',dict(cal=a,test=x,cuts=values),verify)
    receipt=dict(stamp=stamp,dataset=d,run=base.name,config=hashfile(base/'config.json'),
         scores=arrays,columns=list(names),categories=groups,cal=keyset(q),test=keyset(u),
         measures=list(METRICS),calibration=cuts.digest)
    s.rs.fixed(base/'accepted.json',receipt,verify)
    print('full replay',d,a.shape,x.shape,time.time()-start,flush=True)
    registered(tag(d),d,names,(q,a),(u,x),cuts,stamp,[source(d)],workers,verify)
    audit(d,names,stamp)
    require(stamp==check(),'changed source')
    print('accepted',d,time.time()-start,flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('action',choices=('smoke','seal','check',*DS))
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--workers',default=8,type=int)
    opts=ap.parse_args()
    if opts.action in ('smoke','seal'):
        a=smoke()
        if opts.action=='seal':
            require(not LOCK.exists() and all(not (R/'control'/(k(d)+'-id')).exists()
                 for k in (tag,source) for d in DS),'existing run')
            s.rs.fixed(LOCK,dict(design=a,stamp=digest(a)),False)
            print(check(),flush=True)
    elif opts.action=='check':
        print(check(),flush=True)
    else:
        process(opts.action,opts.workers,opts.verify)
