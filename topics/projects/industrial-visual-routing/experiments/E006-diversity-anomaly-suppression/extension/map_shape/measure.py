"""Seal map-only P9 scores before attaching any historical language readouts."""
import argparse
import time
import unittest
import numpy as np

from analysis6 import checked_csv
from common6 import (ALL, allocate, cohort, digest, hashfile, keyset, load, put, require, run_dir)
from statistics6 import calibrate, read_calibration, write_calibration
from verification.archived import install
import shape as m
from shape import DIR, OUT, RUN
import experiment as prior
from development import collection
from cache_maps import open_column, path_for
from normal_support import reference, stable_array
from policy_run import SPLITS, fixed
from response_plan import TAG

LOCK=RUN/'protocol.json'
FILES=('PLAN.md','shape.py','test_shape.py','measure.py','assess_map.py',
       '../route_statistics.py','../cross_audit.py','../conditional/resample.py',
       '../draw_run.py','../paired_subset.py','../adaptive/cache_maps.py',
       '../adaptive/normal_support.py','../adaptive/policy_run.py','../severity/risk.py')


def tag(phase,ds):
    return 'shape-'+path_for(ds,phase).name


def compute(phase,ds):
    refs,q=cohort(ds,phase)
    x=open_column(ds,phase,'input')
    val=np.full((len(q),len(m.PATHS)),np.nan)
    std=np.full_like(val,np.nan)
    for cat in sorted(refs):
        ids=[i for i,t in enumerate(q) if t['category']==cat]
        norm=reference(ds,cat)
        n=len(norm)
        require(len(refs[cat])==n and not {q[i]['group_id'] for i in ids}&
                {t['group_id'] for t in refs[cat]} and np.isnan(val[ids]).all(),'overlap')
        signal=m.signals(x[ids,:4],norm)
        val[ids]=signal[n:]
        std[ids]=m.robust(signal,n)[n:]
    require(np.isfinite(val).all() and np.isfinite(std).all(),'incomplete field grid')
    return q,dict(scores=val,normalized=std)


def gather(phase,ds,q,signals):
    pq,px,_=prior.data(phase,ds)
    require(keyset(q)==keyset(pq),'join changed')
    values=np.column_stack([px[:,:len(ALL)],signals['scores']])
    for a,b in m.WITNESS.items():
        require(np.array_equal(values[:,m.ARMS.index(a)],px[:,prior.r.ARM_IDS.index(b)]),
                'P3 score discrepancy '+a)
    return values


def preview(verify):
    a=('dev','KSDD2')
    q,d=compute(*a)
    x=gather(*a,q,d)
    tab=list(collection(q,x,m.ARMS))
    print('dev',checked_csv(OUT/'development.csv',tab,verify),flush=True)
    checked_csv(OUT/'inventory.csv',list(m.DESIGN.values()),verify)
    for key in ('auroc','ap'):
        order=sorted(tab[len(ALL):],key=lambda r:-r[key])
        print(key,[(r['arm'],round(r[key],6)) for r in order[:6]],flush=True)


def config():
    return dict(sources={k:hashfile(DIR/k) for k in FILES},inventory=m.inventory(),parent=prior.check(),
                inputs={prior.tag(p,d):hashfile(run_dir(prior.tag(p,d))/'accepted.json') for p,d in SPLITS},
                support=hashfile(run_dir(TAG)/'accepted.json'),
                features={tag(p,d):hashfile(path_for(d,p)/'receipt.json') for p,d in SPLITS},
                keys={tag(p,d):keyset(cohort(d,p)[1]) for p,d in SPLITS},seed=42,draws=2000,
                dev={k:hashfile(OUT/(k+'.csv')) for k in ('development','inventory')})


def check():
    rec=load(LOCK)
    require(digest(rec['spec'])==rec['stamp'] and rec['spec']['config']==config(),'P9 drift')
    return rec['stamp']


def seal(origin):
    snapshot=config()
    preview(True)
    suite=unittest.defaultTestLoader.loadTestsFromName('test_shape')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful() and not result.skipped and result.testsRun>=8
            and not LOCK.exists() and snapshot==config(),'preflight')
    spec=dict(config=snapshot,tests=result.testsRun,origin=origin)
    put(LOCK,dict(stamp=digest(spec),spec=spec,sealed=time.time()))
    print('sealed',check(),flush=True)


def deps(phase,ds):
    require((phase,ds) in SPLITS,'unknown dataset')
    return [prior.tag(phase,ds),TAG]+([tag('dev','KSDD2')] if phase!='dev' else [])+(
            [tag('cal',ds)] if phase=='test' else [])


def stage(phase,ds,verify):
    start,cpu=time.time(),time.process_time()
    stamp=check()
    parents=deps(phase,ds)
    if phase=='test':
        cut=run_dir(parents[-1])/'cuts.json'
        require(hashfile(cut)==load(cut.parent/'accepted.json')['cuts'] and not cut.stat().st_mode&0o222
                and read_calibration(cut).arm_ids==m.ARMS,'threshold prerequisite')
    name=tag(phase,ds)
    scope=dict(stamp=stamp,phase=phase,dataset=ds,protocol=hashfile(LOCK),
               inputs={k:hashfile(run_dir(k)/'accepted.json') for k in parents})
    folder=run_dir(name) if verify else allocate(name,[run_dir(k).name for k in parents],**scope)
    cfg=load(folder/'config.json')
    require(scope==cfg['scope'] and cfg['created']>=load(LOCK)['sealed'] and
            all(cfg['created']>=load(run_dir(k)/'accepted.json').get('sealed',0.) for k in parents),
            'execution order')
    q,d=compute(phase,ds)
    require(keyset(q)==load(LOCK)['spec']['config']['keys'][name],'image order')
    files={k:stable_array(folder/(k+'.npy'),v,verify) for k,v in d.items()}
    sign=fixed(folder/'maps.json',dict(run=folder.name,order=keyset(q),stamp=stamp,
               columns=list(m.PATHS),files=files),verify)
    x=gather(phase,ds,q,d)
    info=dict(run=folder.name,stamp=stamp,scope=scope,maps=hashfile(folder/'maps.json'),
              rows=len(q),logical=len(q)*len(m.PATHS),arms=list(m.ARMS),order=keyset(q),
              matrix=stable_array(folder/'matrix.npy',x,verify))
    if phase=='cal':
        cuts=calibrate(ds,q,x,arm_ids=m.ARMS)
        old=read_calibration(run_dir(parents[0])/'cuts.json')
        matched={**{k:k for k in ALL},**m.WITNESS}
        require(all(cuts.cuts[cat][a]==row[b] for cat,row in old.cuts.items()
                    for a,b in matched.items()),'historical cutoff mismatch')
        path=folder/'cuts.json'
        if not verify and not path.exists():
            write_calibration(path,cuts)
            path.chmod(0o400)
        require(read_calibration(path)==cuts and not path.stat().st_mode&0o222,'calibration')
        info.update(cuts=hashfile(path),thresholds=len(cuts.rows),cut_digest=cuts.digest)
    elif phase=='test':
        info.update(cuts=hashfile(cut))
    else:
        checked_csv(OUT/'development.csv',list(collection(q,x,m.ARMS)),True)
    require(check()==stamp,'sources changed while scoring')
    result=fixed(folder/'accepted.json',info,verify)
    require(result['sealed']>=sign['sealed']>=cfg['created'],'map chronology')
    print('verified',name,folder.name,len(q),info['logical'],'wall',time.time()-start,
          'cpu',time.process_time()-cpu,flush=True)


def fields(phase,ds,stamp):
    """Route interface. Never returns an LM answer or a label."""
    folder=run_dir(tag(phase,ds))
    q=cohort(ds,phase)[1]
    rec=load(folder/'accepted.json')
    maps=load(folder/'maps.json')
    require(maps['order']==rec['order']==keyset(q) and maps['stamp']==rec['stamp']==stamp
            and tuple(maps['columns'])==m.PATHS and rec['maps']==hashfile(folder/'maps.json')
            and maps['run']==rec['run']==folder.name and all(hashfile(folder/(k+'.npy'))==h
               for k,h in maps['files'].items()) and rec['scope']['inputs']=={
                k:hashfile(run_dir(k)/'accepted.json') for k in deps(phase,ds)},'wrong maps')
    return np.load(folder/'normalized.npy',mmap_mode='r',allow_pickle=False)


def data(phase,ds,stamp):
    folder=run_dir(tag(phase,ds))
    fields(phase,ds,stamp)
    rec=load(folder/'accepted.json')
    require(rec['matrix']==hashfile(folder/'matrix.npy') and tuple(rec['arms'])==m.ARMS,
            'wrong matrix')
    return cohort(ds,phase)[1],np.load(folder/'matrix.npy',mmap_mode='r',allow_pickle=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('preview','seal','replay'))
    parser.add_argument('--verify',action='store_true')
    arg=parser.parse_args()
    origin=install()
    if arg.action=='preview':
        preview(arg.verify)
    elif arg.action=='seal':
        seal(origin)
    else:
        for split,ds in SPLITS:
            stage(split,ds,arg.verify)
