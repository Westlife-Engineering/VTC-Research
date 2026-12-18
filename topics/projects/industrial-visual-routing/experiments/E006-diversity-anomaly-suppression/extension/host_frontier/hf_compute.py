"""Build CPU frontier in signed pieces that can be resumed or fully recomputed."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import multiprocessing as mp
from pathlib import Path
import shutil
import time
import unittest
import numpy as np
import hf_inputs as hf
import hf_core as co
from hf_inputs import (DS,SIGNALS,ARMS,PAIRS,install,hashfile,load,digest,run_dir,require,
          checked_csv,s,p,pr,scan,AUTH,allocate,ROOT,OUT,HERE,LOCK,R,CHUNKS,REF)
from authority import END

SOURCES=('PLAN.md','hf_inputs.py','hf_core.py','hf_omit.py','hf_compute.py',
         'test_hf_core.py','test_hf_omit.py','../switch_effects/se_cases.py',
         '../gate_precision/precision_report.py','../gate_precision/precision_run.py',
         '../gate_precision/precision.py','../gate_limits/rebuild.py',
         '../gate_limits/resilience.py','../gate_limits/limit_screen.py',
         '../operations/control.py','../authority.py')
CACHE=None


def name(k):
    return 'host-frontier-'+k


def design():
    report=[f for d in DS for stem in ('quality','check') for f in
                          sorted((scan.P22/d).glob(stem+'_*.csv'))]
    return dict(authorization=AUTH,precision=pr.pr.check(),registry=s.b.check(),
        sources={k:hashfile(HERE/k)for k in SOURCES},
        comparators={str(f.relative_to(scan.P22)):hashfile(f)for f in report},
        parents={k:hashfile(run_dir(k)/'accepted.json')for k in hf.parents()},arms=list(ARMS),
        controls=list(REF),grid=digest(hf.catalog()),signals=list(SIGNALS),batch=hf.BATCH,
        indices=list(co.DESCRIPTION),scores=list(co.RANKS),tests=list(co.FILTERS),
        prior=len(hf.OLD),mask=list(hf.p.RULES))


def check():
    v=load(LOCK)
    require(digest(design())==digest(v['design'])==v['stamp'],'P26 inputs changed')
    return v['stamp']


def tests():
    suite=unittest.defaultTestLoader.loadTestsFromNames(['test_hf_core','test_hf_omit'])
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    require(result.wasSuccessful() and not result.skipped and result.testsRun>=8,'P26 synthetic checks')


def scope(signal):
    return dict(gate=signal,states=len(PAIRS)*16400,block_size=hf.BATCH,controls=list(REF))


def item(task):
    ctx,folders,stamp,verify=CACHE
    j,a,b=task
    sig=SIGNALS[j]
    where=folders[sig]/'pieces'/f'{a:05d}'
    record=where/'accepted.json'
    path=where/'states.npz'
    header=dict(stamp=stamp,signal=sig,first=a,stop=b)
    if not verify and record.exists():
        ack=load(record)
        require(all(ack[k]==val for k,val in header.items())and hashfile(path)==ack['sha256'],'piece drift')
    else:
        if not verify:
            require(shutil.disk_usage(R).free>10*2**30 and time.time()<END,'disk or time')
        start=time.time()
        cpu=time.process_time()
        arrays,stats=co.compute(ctx,sig,a,b,spot=True)
        receipt=p.compress(path,arrays,verify)
        clock=load(record)['timing'] if record.exists()else dict(start=start,stop=time.time(),
                                  cpu=time.process_time()-cpu)
        ack=s.rs.fixed(record,dict(**header,sha256=receipt,stats=stats,timing=clock,bytes=path.stat().st_size),verify)
    return sig,a,hashfile(record),ack['stats'],ack['bytes']


def seal():
    require(not LOCK.exists() and all(not (R/'control'/(name(k)+'-id')).exists()for k in SIGNALS),
             'prior grid')
    v=design()
    # Before opening any new grid row, re-read only P23b overlap.
    ctx=hf.evidence()
    for i,a in enumerate((0,4032,8064,4128,4032)):
        _,stat=co.compute(ctx,SIGNALS[i],a,a+hf.BATCH,spot=True)
        require(stat['historical']==hf.BATCH,'unexpected exposure')
        print('preflight',SIGNALS[i],stat['historical'],flush=True)
    require(v==design(),'drift')
    s.rs.fixed(LOCK,dict(design=v,stamp=digest(v)),False)
    print('sealed',check(),flush=True)


def execute(workers,verify):
    global CACHE
    stamp=check()
    ctx=hf.evidence()
    _,_,meta,fixed,_,grids,_,_=ctx
    rows=hf.catalog()
    tables={}
    for i in range(0,len(rows),20000):
        key='directions_'+str(i//20000)
        tables[key]=checked_csv(OUT/(key+'.csv'),rows[i:i+20000],verify)
    folders={}
    claims={}
    for sig,(z,axes,_)in grids.items():
        cfg=dict(stamp=stamp,**scope(sig))
        base=run_dir(name(sig)) if verify else allocate(name(sig),
             [run_dir(a).name for a in hf.parents()],**cfg)
        require(load(base/'config.json')['scope']==cfg,'wrong registration')
        folders[sig]=base
        hashed=p.compress(base/'axes.npz',dict(joint=z,**axes,**{d+'_static':fixed[d]for d in DS}),verify)
        claims[sig]=dict(**cfg,meta=meta,run=base.name,config=hashfile(base/'config.json'),
                           axes=hashed,tables=tables)
    CACHE=ctx,folders,stamp,verify
    progress={sig:Counter()for sig in SIGNALS}
    counts=Counter()
    stamps={sig:{}for sig in SIGNALS}
    started=time.time()
    with mp.get_context('fork').Pool(workers)as pool:
        tasks=[(j,a,b)for a,b in CHUNKS for j in range(len(SIGNALS))]
        for i,(sig,a,sha,stats,size)in enumerate(pool.imap_unordered(item,tasks,chunksize=1),1):
            progress[sig].update(stats)
            counts.update(stats)
            counts['bytes']+=size
            require(str(a) not in stamps[sig],'repeated shard')
            stamps[sig][str(a)]=sha
            if i<=5 or i%20==0 or i==len(tasks):
                print(i,len(tasks),round(time.time()-started,2),dict(counts),flush=True)
    require(check()==stamp and counts['states']==4132800000 and
       counts['historical']==42170 and counts['expanded']==counts['raw'],'incomplete study')
    for sig in SIGNALS:
        require(len(stamps[sig])==len(CHUNKS) and progress[sig]['historical']==8434,'incomplete signal')
        s.rs.fixed(folders[sig]/'accepted.json',dict(**claims[sig],pieces=stamps[sig],
                    stats=dict(progress[sig])),verify)
    print('accepted',stamp,verify,dict(counts),flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('action',choices=('test','seal','check','run'))
    ap.add_argument('--workers',type=int,default=12)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    install()
    tests()
    if args.action=='check':
        print(check())
    elif args.action!='test':
        ROOT.mkdir(exist_ok=True,parents=True)
        with (ROOT/'lock').open('a')as flag:
            fcntl.flock(flag,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.action=='seal':
                seal()
            else:
                execute(args.workers,args.verify)
