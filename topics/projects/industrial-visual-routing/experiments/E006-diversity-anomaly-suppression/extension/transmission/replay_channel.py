"""Decide from product references, compare 81 past assignments, then read answers."""
import argparse
from types import SimpleNamespace
import time
import unittest
import numpy as np

from common6 import ALL, cohort, digest, hashfile, keyset, load, put, require, run_dir
from verification.archived import install
import channel as design
from channel import DIR, RUN, OUT
import replay_elastic as prior
from profiles import normal_response
from response_plan import TAG
from policy_run import SPLITS
import decision_replay as dr

LOCK=RUN/'protocol.json'
FILES=('PLAN.md','channel.py','test_channel.py','replay_channel.py','assess_channel.py',
       'thresholds.py','test_thresholds.py','continuum.py',
       '../decision_replay.py','../decision_assessment.py','../draw_run.py','../cross_audit.py',
       '../arm_summary.py','../route_statistics.py','../conditional/resample.py',
       '../paired_subset.py','../../mechanism6.py','../adaptive/policy_run.py')


def tag(phase,ds):
    return 'channel-'+('dev' if phase=='dev' else phase+'-'+ds)


def past(phase,ds,q):
    folder=run_dir(prior.tag(phase,ds))
    done=load(folder/'accepted.json')
    route=load(folder/'routing.json')
    choices=folder/'choices.npy'
    require(done['stamp']==route['stamp']==prior.check() and done['order']==route['order']==keyset(q)
            and tuple(route['columns'])==ALL and tuple(route['paths'])==design.prior.PATHS
            and done['routing']==hashfile(folder/'routing.json')
            and route['arrays']['choices']==hashfile(choices),'invalid parent')
    x=np.load(choices,mmap_mode='r',allow_pickle=False)
    return {a:x[:,design.prior.PATHS.index(k)] for a,k in design.CHECKS.items()}


def choose(phase,ds):
    refs,q=cohort(ds,phase)
    old=past(phase,ds,q)
    z=prior.maps.fields(phase,ds,prior.maps.check())
    result=np.full((len(q),len(design.PATHS)),-1,dtype=np.int16)
    shift=np.full(result.shape,np.nan)
    for cat in sorted(refs):
        ids=np.flatnonzero([s['category']==cat for s in q])
        y=normal_response(ds,cat)
        require(len(y)==len(refs[cat]) and len(ids)>0 and np.all(result[ids]==-1)
                and not {q[i]['group_id'] for i in ids}&{s['group_id'] for s in refs[cat]},'product error')
        result[ids],shift[ids]=design.route(z[ids],y,old[design.P3][ids])
    for a,row in old.items():
        require(np.array_equal(result[:,design.PATHS.index(a)],row),'P9b witness '+a)
    require(np.isfinite(shift).all() and np.isin(result,design.HOST).all(),'unassigned')
    return q,dict(choices=result,shift=shift)


def policy(phase,ds):
    return SimpleNamespace(design=design,OUT=OUT,tag=tag,choose=choose,LOCK=LOCK,check=check,
                           INPUTS=(TAG,prior.maps.tag(phase,ds),prior.tag(phase,ds)))


def data(phase,ds,stamp):
    return dr.data(policy(phase,ds),phase,ds,stamp)


def spec():
    return dict(sources={k:hashfile(DIR/k) for k in FILES},prior=prior.check(),paths=design.inventory(),
                draws=2000,seed=42,keys={tag(p,d):keyset(cohort(d,p)[1]) for p,d in SPLITS},
                dev={k:hashfile(OUT/(k+'.csv')) for k in ('development','inventory')},
                inputs={k:hashfile(run_dir(k)/'accepted.json') for p,d in SPLITS
                        for k in (prior.tag(p,d),prior.maps.tag(p,d),TAG)})


def check():
    rec=load(LOCK)
    require(digest(rec['spec'])==rec['stamp'] and rec['spec']['study']==spec(),'P13 drift')
    return rec['stamp']


def seal(parent):
    before=spec()
    dr.preview(policy('dev','KSDD2'),True)
    suite=unittest.defaultTestLoader.loadTestsFromNames(['test_channel','test_thresholds'])
    tests=unittest.TextTestRunner(verbosity=2).run(suite)
    require(not LOCK.exists() and tests.wasSuccessful() and not tests.skipped
            and tests.testsRun>=14 and before==spec(),'failed preflight')
    contents=dict(parent=parent,study=before,tests=tests.testsRun,keys=before['keys'])
    put(LOCK,dict(stamp=digest(contents),spec=contents,sealed=time.time()))
    print('sealed',check(),flush=True)


def verify_old(ph,ds,stamp,oldstamp):
    from statistics6 import read_calibration
    q,v,m=data(ph,ds,stamp)
    q0,v0,m0=prior.data(ph,ds,oldstamp)
    require(keyset(q)==keyset(q0),'old split')
    if ph=='cal':
        a,b=[read_calibration(run_dir(f(ph,ds))/'cuts.json').cuts for f in (tag,prior.tag)]
    for cur,old in design.CHECKS.items():
        for key in ('choices','shift'):
            require(np.array_equal(m[key][:,design.PATHS.index(cur)],
                                   m0[key][:,design.prior.PATHS.index(old)]),'witness '+cur+key)
        for prefix in ('','ONLY_','REM_'):
            s,t=prefix+cur,prefix+old
            require(np.array_equal(v[:,design.ARMS.index(s)],v0[:,design.prior.ARMS.index(t)]),
                    'witness answer '+s)
            if ph=='cal':
                require(all(a[k][s]==b[k][t] for k in a),'witness cutoff '+s)
    print('witness',ph,ds,len(design.CHECKS),'verified',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('preview','seal','start','finish','witness'))
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    parent=install()
    if args.action=='preview':
        dr.preview(policy('dev','KSDD2'),args.verify)
    elif args.action=='seal':
        seal(parent)
    elif args.action=='witness':
        stamp,oldstamp=check(),prior.check()
        for ph,ds in SPLITS:
            verify_old(ph,ds,stamp,oldstamp)
    else:
        for ph,ds in SPLITS:
            if (ph=='test')!=(args.action=='finish'):
                continue
            if ph=='test':
                done=load(run_dir('continuum-cal-'+ds)/'accepted.json')
                require(done['stamp']==check() and done['phase']=='cal' and done['dataset']==ds,
                        'continuous calibration first')
            dr.stage(policy(ph,ds),ph,ds,args.verify)
            if ph=='test':
                require(load(run_dir(tag(ph,ds))/'config.json')['created']>=done['sealed'],'calibration timing')
