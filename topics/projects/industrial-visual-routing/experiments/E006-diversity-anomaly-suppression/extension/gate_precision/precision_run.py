"""Exhaustive P23b sensitivity, grouped by signal and original P23 shards."""
from argparse import ArgumentParser
import multiprocessing as mp
import time
import unittest
import numpy as np
import precision as p
from precision import (s,scan,w,DS,SIGNALS,REF,install,allocate,hashfile,load,run_dir,digest,require,AUTH)
from common6 import R

SOURCES=('PLAN.md','precision.py','precision_run.py','test_precision.py','../gate_limits/rebuild.py',
         '../gate_limits/witness_run.py','../gate_limits/limit_screen.py','../centering/center.py',
         '../operations/control.py','../authority.py')
DATA=None


def name(signal):
    return 'precision-matched-'+signal


def parents():
    return tuple(sorted(set(k for d in DS for k in w.inputs(d))))


def design():
    return dict(authority=AUTH,p23=scan.check(),screen=hashfile(w.BASE/'accepted.json'),
          parents={k:hashfile(run_dir(k)/'accepted.json')for k in parents()},
          sources={k:hashfile(p.HERE/k)for k in SOURCES},modes=list(p.RULES),
          panels=list(p.PANEL),controls=list(REF),signals=list(SIGNALS))


def check():
    doc=load(p.LOCK)
    require(digest(design())==doc['stamp']==digest(doc['design']),'sensitivity inputs changed')
    return doc['stamp']


def tests():
    suite=unittest.defaultTestLoader.loadTestsFromName('test_precision')
    r=unittest.TextTestRunner(verbosity=1).run(suite)
    require(r.wasSuccessful() and not r.skipped and r.testsRun>=4,'P23b tests')


def batch(t):
    context,ids,stamp,verify=DATA
    sig,a,b=t
    signal=SIGNALS[sig]
    root=ids[signal]/'pieces'/f'{a:05d}'
    rec=root/'accepted.json'
    file=root/'matched.npz'
    hd=dict(stamp=stamp,signal=signal,first=a,stop=b)
    if not verify and rec.exists():
        v=load(rec)
        require(all(v[k]==q for k,q in hd.items()) and hashfile(file)==v['sha256'],'partial block drift')
    else:
        start=time.time()
        clock=time.process_time()
        arrays,coverage=p.analyze(sig,a,b,context)
        h=p.compress(file,arrays,verify)
        if rec.exists():
            timing=load(rec)['timing']
        else:
            timing=dict(start=start,stop=time.time(),cpu=time.process_time()-clock)
        v=s.rs.fixed(rec,dict(**hd,coverage=coverage,timing=timing,sha256=h),verify)
    print(signal,a,b,v['coverage'],round(v['timing']['cpu'],3),flush=True)
    return signal,a,hashfile(rec),v['coverage']


def load_arms(d,r):
    for j,k in enumerate(REF):
        row=dict(dataset=d,arm=k)
        for i,a in enumerate(p.ALERT):
            row[a+'_micro']=r['alarm'][i,0,j]
            row[a+'_fp']=r['alarm'][i,1,j]
        for i,a in enumerate(p.RANK):
            row[a+'_auc']=r['auc'][i,j]
            row[a+'_ap']=r['ap'][i,j]
        yield row


def main(mode,verify,workers):
    global DATA
    install()
    tests()
    if mode=='check':
        print(check())
        return
    if mode in ('seal','smoke'):
        if mode=='seal':
            require(not p.LOCK.exists() and all(not (R/'control'/(name(k)+'-id')).exists()
                    for k in SIGNALS),'prior seal')
        design0=design()
        context=p.read_data()
        for j,i in enumerate((0,42,43,89,92)):
            a,b=scan.chunks()[i]
            arrays,stats=p.analyze(j,a,b,context)
            print('test',SIGNALS[j],a,b,stats,flush=True)
        require(design()==design0,'sources changed')
        if mode=='seal':
            s.rs.fixed(p.LOCK,dict(design=design0,stamp=digest(design0)),False)
            print('sealed',check(),flush=True)
        return
    stamp=check()
    context=p.read_data()
    _,refs,screen,axes,_,audits=context
    p.checked_csv(p.OUT/'resolution.csv',audits,verify)
    p.checked_csv(p.OUT/'controls.csv',[r for d in DS for r in load_arms(d,refs[d])],verify)
    runs={}
    basis={}
    for k in SIGNALS:
        payload=dict(signal=k,stamp=stamp,screen=screen['stamp'],arms=len(p.KEYS))
        out=run_dir(name(k)) if verify else allocate(name(k),[run_dir(key).name for key in parents()],**payload)
        require(load(out/'config.json')['scope']==payload,'registration')
        runs[k]=out
        charts={**axes[k][2],'joint':axes[k][3]}
        require(len(charts['joint'])==16400,'shared grid')
        basis[k]=dict(**payload,run=out.name,config=hashfile(out/'config.json'),
                  axes={d:s.rs.stable_array(out/(d+'.npy'),z,verify)for d,z in charts.items()})
    DATA=context,runs,stamp,verify
    bounds=[(i,a,b)for a,b in scan.chunks()for i in range(len(SIGNALS))]
    with mp.get_context('fork').Pool(workers) as pool:
        states=list(pool.imap(batch,bounds,chunksize=1))
    require(check()==stamp and len(states)==465,'run identity')
    for key in ('full','states','strict','inclusive','all_12','ties','changed'):
        total=sum(r[key]for _,_,_,r in states)
        if key in ('states','full'):
            require(total==dict(states=726848000,full=81279)[key],'total '+key)
        print('total',key,total,flush=True)
    for k in SIGNALS:
        v={str(j):h for key,j,h,_ in states if key==k}
        require(len(v)==len(scan.chunks()),'incomplete signal')
        s.rs.fixed(runs[k]/'accepted.json',dict(**basis[k],pieces=v),verify)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('action',choices=('smoke','seal','check','run'))
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--workers',type=int,default=10)
    a=ap.parse_args()
    main(a.action,a.verify,a.workers)
