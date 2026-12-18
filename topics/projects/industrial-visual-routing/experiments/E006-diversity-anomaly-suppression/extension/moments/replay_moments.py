"""Separate the choice from the answer. Include the earlier P3 path as a witness."""
import argparse
import time
import unittest
from types import SimpleNamespace
import numpy as np

from common6 import cohort, digest, hashfile, keyset, load, put, require, run_dir
from verification.archived import install
import projected as design
from projected import parent, OUT, DIR, RUN, KEEP, HOST, ANCHOR, normal_response
from utilities import read, SPLITS, NAME
from response_plan import TAG
import decision_replay as dr

LOCK=RUN/'protocol.json'
FILES=('PLAN.md','projected.py','test_moments.py','replay_moments.py','assess_moments.py',
       'expectation.py','../decision_replay.py','../decision_assessment.py',
       '../route_statistics.py','../draw_run.py','../cross_audit.py','../arm_summary.py',
       '../conditional/resample.py','../paired_subset.py','../../mechanism6.py','../adaptive/policy_run.py')


def tag(phase,ds):
    return 'moment-'+('dev' if phase=='dev' else phase+'-'+ds)


def choose(phase,ds):
    refs,q=cohort(ds,phase)
    before=parent.assignments(phase,ds,q)['EL1339']
    maps=parent.prior.maps
    z=maps.fields(phase,ds,maps.check())[:,parent.prior.design.m.PATHS.index(parent.prior.design.m.P3)]
    src=read(phase,ds)
    n=len(q)
    coin=design.coins([s['sha256'] for s in q])
    selected=np.full((n,len(design.PATHS)),-1,dtype=np.int16)
    shift=np.full(selected.shape,np.nan)
    p=np.empty((n,len(design.GROUP),len(design.OPS),2,design.N),np.float64)
    selected[:,0]=HOST[before]
    require((before>=0).all() and (before<len(HOST)).all(),'prior route')
    for cat in sorted(refs):
        ix=np.flatnonzero([s['category']==cat for s in q])
        require(not {q[i]['group_id'] for i in ix}&{a['group_id'] for a in refs[cat]}
                and len(ix)>0 and (selected[ix,1:]==-1).all(),'unseen source')
        y=normal_response(ds,cat)
        selected[ix,1:],p[ix]=design.route(src[ix][:,:,KEEP],z[ix]>=2.,coin[ix],y)
        loc=np.full(max(HOST)+1,-1)
        loc[HOST]=np.arange(len(HOST))
        mu=y.mean(0)
        shift[ix]=mu[loc[selected[ix]]]-mu[ANCHOR]
    require((selected>=0).all() and np.isfinite(shift).all() and np.isfinite(p).all(),'missing inputs')
    return q,dict(choices=selected,shift=shift,probability=p,coin=coin,risk=z)


def policy(phase,ds):
    return SimpleNamespace(design=design,OUT=OUT,
                           INPUTS=(TAG,NAME,parent.prior.tag(phase,ds),parent.tag(phase,ds)),
                           tag=tag,choose=choose,LOCK=LOCK,check=check)


def data(phase,ds,stamp):
    return dr.data(policy(phase,ds),phase,ds,stamp)


def spec():
    return dict(sources={k:hashfile(DIR/k) for k in FILES},prior=parent.check(),inventory=design.inventory(),
                seed=42,draws=2000,dev={k:hashfile(OUT/(k+'.csv')) for k in ('development','inventory')},
                keys={tag(p,d):keyset(cohort(d,p)[1]) for p,d in SPLITS},
                inputs={k:hashfile(run_dir(k)/'accepted.json') for p,d in SPLITS
                        for k in (*policy(p,d).INPUTS,dr.previous.tag(p,d))})


def check():
    rec=load(LOCK)
    require(digest(rec['spec'])==rec['stamp'] and rec['spec']['study']==spec(),'P12 drift')
    return rec['stamp']


def seal(archive):
    before=spec()
    dr.preview(policy('dev','KSDD2'),True)
    suite=unittest.defaultTestLoader.loadTestsFromNames(('test_moments',))
    tests=unittest.TextTestRunner(verbosity=2).run(suite)
    require(not LOCK.exists() and tests.wasSuccessful() and not tests.skipped
            and tests.testsRun>=9 and before==spec(),'preflight')
    body=dict(parent=archive,study=before,tests=tests.testsRun,keys=before['keys'])
    put(LOCK,dict(stamp=digest(body),spec=body,sealed=time.time()))
    print('sealed',check(),flush=True)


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
