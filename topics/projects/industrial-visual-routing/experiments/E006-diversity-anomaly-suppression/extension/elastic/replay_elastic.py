"""P9b replay. P9 inputs are restricted to the current split's normalized fields."""
import argparse
import time
import unittest
from types import SimpleNamespace
import numpy as np

from common6 import cohort, digest, hashfile, keyset, load, put, require, run_dir
from verification.archived import install
import response_scale as design
from response_scale import DIR, RUN, OUT
import measure as maps
import replay_local as previous
import decision_replay as dr
from profiles import normal_response
from policy_run import SPLITS
from response_plan import TAG

LOCK=RUN/'protocol.json'
FILES=('PLAN.md','response_scale.py','replay_elastic.py','test_elastic.py','assess_elastic.py',
       '../decision_replay.py','../decision_assessment.py','../arm_summary.py','../cross_audit.py',
       '../route_statistics.py','../draw_run.py','../conditional/resample.py','../paired_subset.py',
       '../adaptive/policy_run.py','../../mechanism6.py')


def tag(phase,ds):
    return 'elastic-'+('dev' if phase=='dev' else phase+'-'+ds)


def choose(phase,ds):
    refs,q=cohort(ds,phase)
    z=maps.fields(phase,ds,maps.check())
    result=np.full((len(q),len(design.PATHS)),-1,dtype=np.int16)
    shifts=np.full(result.shape,np.nan)
    for cat in sorted(refs):
        ids=[i for i,t in enumerate(q) if t['category']==cat]
        y=normal_response(ds,cat)
        require(len(y)==len(refs[cat]) and not {q[i]['group_id'] for i in ids}&
                {t['group_id'] for t in refs[cat]} and np.all(result[ids]==-1),'overlap')
        result[ids],shifts[ids]=design.route(z[ids],y)
    require(np.isin(result,design.HOST).all() and np.isfinite(shifts).all(),'unassigned images')
    return q,dict(choices=result,shift=shifts)


def policy(phase,ds):
    return SimpleNamespace(design=design,OUT=OUT,INPUTS=(TAG,maps.tag(phase,ds)),tag=tag,choose=choose,
                           LOCK=LOCK,check=check)


def data(phase,ds,stamp):
    return dr.data(policy(phase,ds),phase,ds,stamp)


def spec():
    return dict(sources={k:hashfile(DIR/k) for k in FILES},prior=previous.check(),maps=maps.check(),
                design=design.inventory(),seed=42,draws=2000,
                dev={k:hashfile(OUT/(k+'.csv')) for k in ('development','inventory')},
                keys={tag(p,d):keyset(cohort(d,p)[1]) for p,d in SPLITS},
                inputs={k:hashfile(run_dir(k)/'accepted.json') for p,d in SPLITS
                        for k in (maps.tag(p,d),previous.tag(p,d),TAG)})


def check():
    rec=load(LOCK)
    require(digest(rec['spec'])==rec['stamp'] and rec['spec']['study']==spec(),'P9b drift')
    return rec['stamp']


def seal(parent):
    before=spec()
    dr.preview(policy('dev','KSDD2'),True)
    suite=unittest.defaultTestLoader.loadTestsFromName('test_elastic')
    tests=unittest.TextTestRunner(verbosity=2).run(suite)
    require(not LOCK.exists() and tests.wasSuccessful() and not tests.skipped
            and tests.testsRun>=7 and before==spec(),'failed preflight')
    contents=dict(parent=parent,study=before,tests=tests.testsRun,keys=before['keys'])
    put(LOCK,dict(stamp=digest(contents),spec=contents,sealed=time.time()))
    print('sealed',check(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('preview','seal','replay'))
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    parent=install()
    if args.action=='preview':
        dr.preview(policy('dev','KSDD2'),args.verify)
    elif args.action=='seal':
        seal(parent)
    else:
        for ph,ds in SPLITS:
            dr.stage(policy(ph,ds),ph,ds,args.verify)
