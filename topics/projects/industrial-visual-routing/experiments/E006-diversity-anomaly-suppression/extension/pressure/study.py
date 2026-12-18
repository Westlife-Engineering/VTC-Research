"""P22. Recalibrate every arm from the frozen raw scores on the common image groups."""
import argparse
import time
import unittest
import numpy as np
import roster as lib
from roster import (LOCK,ROOT,DIR,EXT,DS,REF,BENCH,FULL,install,rs,run_dir,load,digest,
                    require,hashfile,calibrate,cohort,keyset,checked_csv,sha256)
from authority import allocate,AUTH
from draw_run import registered

FILES=('PLAN.md','roster.py','study.py','test_pressure.py','../route_statistics.py',
       '../results/equivalence.csv','../draw_run.py','../conditional/resample.py',
       '../level_steps/level_ops.py','../level_steps/step_analysis.py','../authority.py',
       '../control_bands.py','../../statistics6.py','../../stats_bootstrap6.py')
EPS=(-1.e-6,0.,1.e-6)
TOL=1.e-14


def strict(d,micro,fp,auroc,ap,cols):
    require(len(cols)>0,'empty control set')
    if d=='KSDD2':
        return ap>ap[cols].max()
    return (micro>micro[cols].max())&(fp<=fp[cols].min())&(auroc>=auroc[cols].max()-TOL)


def bound(x,keep,ref,metric):
    """Per draw, upper absolute and one-sided maxima over all paired differences."""
    sign=-1 if metric=='fp' else 1
    errors=sign*(x[1:]-x[0])
    right=errors[:,ref]
    lo=right.min(1)
    hi=right.max(1)
    lower=np.full(len(lo),np.inf)
    upper=np.full(len(lo),-np.inf)
    for start in range(0,len(keep),512):
        v=errors[:,keep[start:start+512]]
        lower=np.minimum(lower,v.min(1))
        upper=np.maximum(upper,v.max(1))
    return np.maximum(upper-lo,hi-lower),upper-lo


def signature(x):
    values=[]
    for i in range(0,x.shape[1],256):
        for r in np.ascontiguousarray(x[:,i:i+256].T,dtype='<f8'):
            values.append(sha256(r).hexdigest())
    return values


def specification():
    labels=lib.labels()
    files={k:hashfile(DIR/k) for k in FILES}
    parents={n:hashfile(run_dir(n)/'accepted.json') for d in DS for n in lib.sources(d)}
    reports={g:{d:hashfile(lib.source(d,g)/'accepted.json') for d in DS} for g in labels}
    return dict(authorization=AUTH,files=files,inputs=parents,reports=reports,
                order=digest(list(lib.ids(labels))),columns=FULL,names=list(REF),
                seed=rs.SEED,draws=rs.REPS,epsilon=list(EPS),tolerance=TOL,
                stages={g:len(a) for g,a in labels.items()},steps=lib.steps.check())


def check():
    locked=load(LOCK)
    require(digest(locked['spec'])==locked['stamp']==digest(specification()),'grid registration drift')
    return locked['stamp']


def seal():
    before=specification()
    require(not LOCK.exists() and not any((lib.R/'control'/('pressure-grid-'+d+'-id')).exists()
            for d in DS),'already started')
    suite=unittest.defaultTestLoader.loadTestsFromName('test_pressure')
    run=unittest.TextTestRunner(verbosity=2).run(suite)
    require(run.wasSuccessful() and not run.skipped and run.testsRun>=6 and specification()==before,'suite')
    rs.fixed(LOCK,dict(spec=before,stamp=digest(before)),False)
    print('sealed',check(),flush=True)


def collect(q,x,cal):
    cats=sorted(cal.cuts)
    names=np.array([v['category'] for v in q])
    m=np.asarray([bool(v.get('micro')) for v in q])
    f=np.asarray([not v['gold'] for v in q])
    raw=np.empty((len(cats),3,3,x.shape[1]),dtype=np.int32)
    thresholds=np.empty((len(cats),x.shape[1]),dtype=np.float64)
    for i,c in enumerate(cats):
        ix=names==c
        thresholds[i]=[cal.cuts[c][a] for a in cal.arm_ids]
        scores=x[ix]
        for j,eps in enumerate(EPS):
            a=scores>thresholds[i]+eps
            for col,sel in enumerate((m,f,~f)):
                raw[i,j,col]=a[sel[ix]].sum(0)
    require((np.diff(raw,axis=1)<=0).all() and (raw[:,:,0]<=raw[:,:,2]).all(),'monotonicity')
    return raw,thresholds


def origin(d,lab):
    indexed={}
    for g,arms in lab.items():
        ready=set(arms)
        orig={v['arm']:v for v in lib.read_quality(d,g) if v['arm'] in ready}
        require(set(orig)==ready,'missing raw quality '+g)
        for a in arms:
            row=orig[a]
            indexed[lib.title(g,a)]={k:float(row[k]) for k in rs.METRICS if k in row}
    require(tuple(indexed)==lib.ids(lab) and all(len(r)==6 or (k.startswith('P18c__') and
                len(r)==5) for k,r in indexed.items()),'origin metric completeness')
    return indexed


def raw_name(d):
    return 'pressure-grid-'+d


def draw_name(d):
    return 'pressure-assess-'+d


def make(d,workers,verify):
    stamp=check()
    labels=lib.labels()
    keys=lib.ids(labels)
    t0=time.time()
    inputs=list(lib.sources(d))
    ids=[run_dir(n).name for n in inputs]
    name=raw_name(d)
    args=dict(dataset=d,stamp=stamp,roles=digest(list(keys)))
    folder=run_dir(name) if verify else allocate(name,ids,**args)
    cfg=load(folder/'config.json')
    require(cfg['scope']==args and cfg['parents']==ids,'input list')
    original=origin(d,labels)
    print('signed original fields',len(original),flush=True)
    c,u,expected=lib.assemble(d,'cal',labels)
    cal=calibrate(d,c,u,arm_ids=keys)
    require(all(np.array_equal(expected[k],[cal.cuts[k][a] for a in keys]) for k in expected),
            'recalibration changed')
    frozen=dict(dataset=d,stamp=stamp,digest=cal.digest,columns=digest(list(keys)),order=keyset(c))
    rs.fixed(folder/'calibration.json',frozen,verify)
    print('recalibrated',d,cal.input_sha256,time.time()-t0,flush=True)
    q,x,_=lib.assemble(d,'test',labels)
    r,t=collect(q,x,cal)
    stored={k:rs.stable_array(folder/(k+'.npy'),v,verify) for k,v in
            (('alarms',r),('cuts',t),('signature',np.array([signature(u),signature(x)],dtype='S64')))}
    for i,k in enumerate(('micro_tp','fp','tp')):
        require(np.array_equal(r[:,1,i].sum(0),[original[a][k] for a in keys]),'threshold counts '+k)
    rec=dict(stamp=stamp,run=folder.name,columns=len(keys),order=keyset(q),config=hashfile(folder/'config.json'),
        calibration=hashfile(folder/'calibration.json'),files=stored,products=sorted(cal.cuts),arms=digest(list(keys)))
    require(stamp==check(),'grid changed')
    rs.fixed(folder/'accepted.json',rec,verify)
    print('calibration and all point alarms checked',d,time.time()-t0,flush=True)
    registered(draw_name(d),d,keys,(c,u),(q,x),cal,stamp,[name],workers,verify)
    print('draws complete',d,time.time()-t0,flush=True)


def read(d,stamp,labels):
    folder=run_dir(raw_name(d))
    rec=load(folder/'accepted.json')
    keys=lib.ids(labels)
    require(rec['stamp']==stamp and rec['arms']==digest(list(keys)) and
            rec['config']==hashfile(folder/'config.json') and rec['order']==keyset(cohort(d,'test')[1]) and
            rec['calibration']==hashfile(folder/'calibration.json'),'registration mismatch')
    aux={}
    for fname,value in rec['files'].items():
        path=folder/(fname+'.npy')
        require(hashfile(path)==value,'replay auxiliary')
        aux[fname]=np.load(path,allow_pickle=False)
    draws,parts,cats=rs.read_draws(draw_name(d),d,keys,stamp,[raw_name(d)])
    require(cats==rec['products'] and
        all(np.array_equal(aux['alarms'][:,1,j],parts[k]) for j,k in enumerate(('micro_tp','fp','tp'))),
        'calibrated alarms and whole-group re-evaluation differ')
    signed=origin(d,labels)
    for k,v in draws.items():
        idx=[j for j,a in enumerate(keys) if k in signed[a]]
        err=np.max(abs(v[0,idx]-np.array([signed[keys[j]][k] for j in idx])))
        require(err<1.e-12 and np.isfinite(v).all(),'metric drift '+k+' '+str(err))
    print('paired and original estimates aligned',d,len(keys),flush=True)
    return keys,aux,draws,parts,cats


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('seal','check','origin',*DS))
    ap.add_argument('--workers',type=int,default=12)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    install()
    if args.action=='seal':
        seal()
    elif args.action=='check':
        print(check())
    elif args.action=='origin':
        for ds in DS:
            print(ds,len(origin(ds,lib.labels())),flush=True)
    else:
        make(args.action,args.workers,args.verify)
