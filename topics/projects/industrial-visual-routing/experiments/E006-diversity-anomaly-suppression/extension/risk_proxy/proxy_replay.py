"""P18 replay. Lock the design and reference maps; check 137 known paths in every split."""
import argparse
from types import SimpleNamespace
import time
import unittest
import numpy as np
from common6 import ALL,DS,cohort,digest,hashfile,keyset,load,put,require,run_dir
from verification.archived import install
import tail_proxy as design
from tail_proxy import DIR,RUN,OUT
from authority import AUTH,install as authorize
authorize()
import replay_channel as prior
from replay_channel import normal_response,TAG,SPLITS,dr
from normal_support import AR,reference

LOCK=RUN/'protocol.json'
FILES=('PLAN.md','tail_proxy.py','test_tail_proxy.py','proxy_replay.py','proxy_assess.py',
       '../decision_replay.py','../decision_assessment.py','../draw_run.py','../cross_audit.py',
       '../arm_summary.py','../route_statistics.py','../conditional/resample.py',
       '../paired_subset.py','../../mechanism6.py','../adaptive/policy_run.py','../authority.py')
INDEX=[design.m.PATHS.index(a) for a in design.SIGNALS]
WITNESS=[design.PATHS.index(a) for a in design.CHECKS]
PREVIOUS=[prior.design.PATHS.index(k) for k in design.CHECKS.values()]


def tag(phase,ds):
    return 'proxy-'+('dev' if phase=='dev' else phase+'-'+ds)


def normal_features(ds,cat):
    v=reference(ds,cat)
    raw=design.m.signals(v[:0],v)
    return design.m.robust(raw,len(v))[:,INDEX]


def old_choices(phase,ds,q):
    path=run_dir(prior.tag(phase,ds))
    rec=load(path/'accepted.json')
    routed=load(path/'routing.json')
    require(rec['stamp']==routed['stamp']==prior.check() and rec['order']==routed['order']==keyset(q)
            and rec['routing']==hashfile(path/'routing.json') and tuple(routed['paths'])==prior.design.PATHS
            and tuple(routed['columns'])==ALL,'P13 lineage')
    output={}
    for name in ['choices','shift']:
        src=path/(name+'.npy')
        require(hashfile(src)==routed['arrays'][name],'P13 choices')
        output[name]=np.load(src,allow_pickle=False,mmap_mode='r')[:,PREVIOUS]
    return output


def choose(phase,ds):
    refs,q=cohort(ds,phase)
    old=old_choices(phase,ds,q)
    maps=prior.prior.maps
    feat=maps.fields(phase,ds,maps.check())[:,INDEX]
    choice=np.full((len(q),len(design.PATHS)),-1,np.int16)
    shift=np.full_like(choice,np.nan,dtype=np.float64)
    for cat in sorted(refs):
        idx=np.flatnonzero([s['category']==cat for s in q])
        y=normal_response(ds,cat)
        z=normal_features(ds,cat)
        require(len(y)==len(z)==len(refs[cat]) and len(idx)>0 and np.all(choice[idx]==-1)
                and not {q[i]['group_id'] for i in idx}&{s['group_id'] for s in refs[cat]},'normal overlap')
        choice[idx],shift[idx]=design.route(feat[idx],y,z,old['choices'][idx,0])
    for name,arr in (('choices',choice),('shift',shift)):
        require(np.array_equal(arr[:,WITNESS],old[name]),'P13 witness '+name)
    return q,dict(choices=choice,shift=shift)


def policy(phase,ds):
    return SimpleNamespace(design=design,OUT=OUT,tag=tag,choose=choose,LOCK=LOCK,check=check,
                INPUTS=(TAG,prior.prior.maps.tag(phase,ds),prior.tag(phase,ds)))


def data(phase,ds,stamp):
    return dr.data(policy(phase,ds),phase,ds,stamp)


def spec():
    return dict(sources={k:hashfile(DIR/k) for k in FILES},authorization=AUTH,prior=prior.check(),
        paths=design.inventory(),draws=2000,seed=42,
        keys={tag(p,d):keyset(cohort(d,p)[1]) for p,d in SPLITS},
        normal={d+'/'+c:hashfile(AR/'library'/(d+'-'+c)/'accepted.json') for d in DS for c in cohort(d,'cal')[0]},
        dev={k:hashfile(OUT/(k+'.csv')) for k in ('development','inventory')},
        inputs={k:hashfile(run_dir(k)/'accepted.json') for p,d in SPLITS for k in policy(p,d).INPUTS})


def check():
    rec=load(LOCK)
    require(rec['stamp']==digest(rec['spec']) and rec['spec']['study']==spec(),'proxy drift')
    return rec['stamp']


def seal(parent):
    before=spec()
    dr.preview(policy('dev','KSDD2'),True)
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('test_tail_proxy'))
    require(not LOCK.exists() and tests.wasSuccessful() and not tests.skipped
            and tests.testsRun>=8 and before==spec(),'preflight')
    body=dict(parent=parent,study=before,tests=tests.testsRun,keys=before['keys'])
    put(LOCK,dict(stamp=digest(body),spec=body,sealed=time.time()))
    print('sealed',check(),flush=True)


def witness(phase,ds,stamp,oldstamp):
    from statistics6 import read_calibration
    q,x,r=data(phase,ds,stamp)
    past,prev,meta=prior.data(phase,ds,oldstamp)
    require(keyset(q)==keyset(past),'wrong parent order')
    for k in ('choices','shift'):
        require(np.array_equal(r[k][:,WITNESS],meta[k][:,PREVIOUS]),'witness decision')
    if phase=='cal':
        a,b=[read_calibration(run_dir(fn(phase,ds))/'cuts.json').cuts for fn in (tag,prior.tag)]
    for prefix in ('','ONLY_','REM_'):
        lhs=[design.ARMS.index(prefix+k) for k in design.CHECKS]
        rhs=[prior.design.ARMS.index(prefix+k) for k in design.CHECKS.values()]
        require(np.array_equal(x[:,lhs],prev[:,rhs]),'witness score')
        if phase=='cal':
            require(all(a[c][prefix+k]==b[c][prefix+v] for c in a for k,v in design.CHECKS.items()),'witness cuts')
    print('137 P13 witnesses',phase,ds,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('preview','seal','replay','witness'))
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    parent=install()
    if a.action=='preview':
        dr.preview(policy('dev','KSDD2'),a.verify)
    elif a.action=='seal':
        seal(parent)
    else:
        stamp,oldstamp=check(),prior.check()
        for ph,ds in SPLITS:
            if a.action=='replay':
                dr.stage(policy(ph,ds),ph,ds,a.verify)
            witness(ph,ds,stamp,oldstamp)
