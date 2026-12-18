"""Verify parent assignments and match the normal score of each selected endpoint."""
import argparse
from types import SimpleNamespace
import time
import unittest
import numpy as np

from common6 import (ALL, cohort, digest, hashfile, keyset, load, put, require, run_dir)
from verification.archived import install
import balanced as design
from utilities import (DIR, RUN, OUT, NAME, prior, HOST, ANCHOR, FORMULA, SPLITS)
from profiles import normal_response
from response_plan import TAG
import decision_replay as dr

LOCK=RUN/'protocol.json'
FILES=('PLAN.md','utilities.py','test_utilities.py','balanced.py','test_matched.py','replay_matched.py',
       'assess_matched.py','../decision_replay.py','../decision_assessment.py',
       '../route_statistics.py','../conditional/resample.py','../paired_subset.py','../draw_run.py',
       '../cross_audit.py','../arm_summary.py','../../mechanism6.py','../adaptive/policy_run.py')


def tag(phase,ds):
    return 'match-'+('dev' if phase=='dev' else phase+'-'+ds)


def assignments(phase,ds,q):
    # Read only the sealed index of calls from P9b, never the associated responses.
    folder=run_dir(prior.tag(phase,ds))
    done=load(folder/'accepted.json')
    item=load(folder/'routing.json')
    where=folder/'choices.npy'
    require(item['stamp']==done['stamp']==prior.check() and done['routing']==hashfile(folder/'routing.json')
            and item['order']==keyset(q) and item['arrays']['choices']==hashfile(where)
            and tuple(item['columns'])==ALL and tuple(item['paths'])==prior.design.PATHS,
            'inactive or wrong assignment')
    data=np.load(where,mmap_mode='r',allow_pickle=False)
    local=np.full(len(ALL),-1,dtype=np.int16)
    local[HOST]=np.arange(len(HOST))
    result={a:local[data[:,prior.design.PATHS.index(a)]] for a in design.BASE[1:]}
    result['AP192']=np.full(len(q),ANCHOR,dtype=np.int16)
    return result


def choose(phase,ds):
    refs,q=cohort(ds,phase)
    choices=assignments(phase,ds,q)
    coin=design.coins([s['sha256'] for s in q])
    z=prior.maps.fields(phase,ds,prior.maps.check())[:,prior.design.m.PATHS.index(prior.design.m.P3)]
    features=design.u.read(phase,ds)
    n=len(q)
    out=np.full((n,len(design.PATHS)),-1,dtype=np.int16)
    shift,var,change=[np.full(out.shape,np.nan) for _ in range(3)]
    for cat in sorted(refs):
        ids=[i for i,s in enumerate(q) if s['category']==cat]
        y=normal_response(ds,cat)
        require(len(refs[cat])==len(y) and not {q[i]['group_id'] for i in ids}&
             {s['group_id'] for s in refs[cat]} and (out[ids]==-1).all(),'overlap')
        base={k:v[ids] for k,v in choices.items()}
        out[ids],shift[ids],var[ids],change[ids]=design.route(features[ids],base,z[ids]>=2,coin[ids],y)
    require((out>=0).all() and np.isfinite(shift).all() and np.isfinite(var).all() and
            np.isfinite(change).all() and np.all(var>=0),'unassigned')
    for b in design.BASE[1:]:
        require(np.array_equal(out[:,design.PATHS.index(design.ANCHORS[b])],HOST[choices[b]]),'base identifier')
    return q,dict(choices=out,shift=shift,variance=var,change=change,coin=coin,risk=z)


def policy(phase,ds):
    return SimpleNamespace(design=design,OUT=OUT,INPUTS=(TAG,NAME,prior.tag(phase,ds)),tag=tag,
                           choose=choose,LOCK=LOCK,check=check)


def data(phase,ds,stamp):
    q,x,meta=dr.data(policy(phase,ds),phase,ds,stamp)
    parent=run_dir(prior.tag(phase,ds))
    scores=parent/'scores.npy'
    require(load(parent/'accepted.json')['scores']==hashfile(scores),'parent answers')
    prior_scores=np.load(scores,mmap_mode='r',allow_pickle=False)
    for b in design.BASE[1:]:
        for pr in ('','ONLY_','REM_'):
            col=design.ARMS.index(pr+design.ANCHORS[b])
            historical=prior.design.ARMS.index(pr+b)
            require(np.array_equal(prior_scores[:,historical],x[:,col]),'parent contrast drift')
    return q,x,meta


def spec():
    return dict(sources={k:hashfile(DIR/k) for k in FILES},prior=prior.check(),utilities=design.u.source(),
                design=design.inventory(),seed=42,draws=2000,
                dev={k:hashfile(OUT/(k+'.csv')) for k in ('development','inventory','utilities')},
                keys={tag(p,d):keyset(cohort(d,p)[1]) for p,d in SPLITS},
                inputs={k:hashfile(run_dir(k)/'accepted.json') for p,d in SPLITS
                        for k in (prior.tag(p,d),prior.previous.tag(p,d),TAG,NAME)})


def check():
    rec=load(LOCK)
    require(digest(rec['spec'])==rec['stamp'] and rec['spec']['study']==spec(),'P11 drift')
    return rec['stamp']


def seal(parent):
    before=spec()
    dr.preview(policy('dev','KSDD2'),True)
    suite=unittest.defaultTestLoader.loadTestsFromNames(('test_matched','test_utilities'))
    tests=unittest.TextTestRunner(verbosity=2).run(suite)
    require(not LOCK.exists() and tests.wasSuccessful() and not tests.skipped
            and tests.testsRun>=12 and before==spec(),'failed preflight')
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
            data(ph,ds,check())
