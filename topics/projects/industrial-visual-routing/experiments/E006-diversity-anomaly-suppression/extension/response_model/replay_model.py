"""Bind P7 normal inputs, holdout controls, configuration and chart sources before replay."""
import argparse
import sys
import time
import unittest
import numpy as np

from common6 import cohort, digest, hashfile, keyset, load, put, require, run_dir
from verification.archived import install
import appearance
from appearance import DIR, OUT, RUN
import model_routes as design
from summary_fields import records
from response_plan import TAG
import replay_local as previous
import decision_replay as dr
from policy_run import SPLITS

LOCK=RUN/'protocol.json'
INPUTS=(TAG,)
SELF=sys.modules[__name__]
FILES=('PLAN.md','appearance.py','summary_fields.py','prediction.py','model_routes.py',
       'replay_model.py','test_model.py','assess_model.py','../decision_replay.py',
       '../decision_assessment.py','../route_statistics.py','../draw_run.py',
       '../arm_summary.py','../paired_subset.py','../conditional/resample.py',
       '../../mechanism6.py','../cross_audit.py','../adaptive/policy_run.py')


def tag(phase,ds):
    return 'model-'+('dev' if phase=='dev' else phase+'-'+ds)


def choose(phase,ds):
    q=cohort(ds,phase)[1]
    n=len(q)
    choice=np.full((n,len(design.PATHS)),-1,dtype=np.int16)
    offset=np.full(choice.shape,np.nan)
    features=np.full((n,len(design.FORMULA)+1+len(design.SIG)),np.nan)
    for cat,ids,maps,pixels,orders,y in records(phase,ds):
        require(np.all(choice[ids]==-1),'overlap')
        choice[ids],offset[ids],features[ids]=design.route(maps,pixels,orders,y)
    require(np.isin(choice,design.HOST).all() and np.isfinite(offset).all() and
            np.isfinite(features).all(),'unassigned responses')
    return q,dict(choices=choice,shift=offset,features=features)


def data(phase,ds,stamp):
    return dr.data(SELF,phase,ds,stamp)


def signatures():
    return {k:hashfile(DIR/k) for k in FILES}


def spec():
    return dict(sources=signatures(),prior=previous.check(),design=design.inventory(),
                dev={k:hashfile(OUT/(k+'.csv')) for k in ('development','prediction','inventory')},
                references={tag(p,d):hashfile(run_dir(previous.tag(p,d))/'accepted.json')
                            for p,d in SPLITS},
                normal=hashfile(run_dir(TAG)/'accepted.json'),seed=42,draws=2000,
                inputs={d+'/'+p:hashfile(appearance.where(d,p)/'accepted.json')
                        for d,p in appearance.SPLITS},
                keys={tag(p,d):keyset(cohort(d,p)[1]) for p,d in SPLITS})


def check():
    rec=load(LOCK)
    require(digest(rec['spec'])==rec['stamp'] and rec['spec']['study']==spec(),'P7 changed')
    return rec['stamp']


def seal(parent):
    before=spec()
    dr.preview(SELF,True)
    from prediction import validate
    validate(True)
    suite=unittest.defaultTestLoader.loadTestsFromName('test_model')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    require(not LOCK.exists() and result.wasSuccessful() and not result.skipped and result.testsRun>=8
            and before==spec(),'preflight failed')
    all_info=dict(parent=parent,study=before,tests=result.testsRun,keys=before['keys'])
    put(LOCK,dict(stamp=digest(all_info),spec=all_info,sealed=time.time()))
    print('sealed',check(),flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('action',choices=('preview','seal','replay'))
    arg.add_argument('--verify',action='store_true')
    opts=arg.parse_args()
    parent=install()
    if opts.action=='preview':
        dr.preview(SELF,opts.verify)
    elif opts.action=='seal':
        seal(parent)
    else:
        for phase,ds in SPLITS:
            dr.stage(SELF,phase,ds,opts.verify)
