"""P20c paired refits and independent archive checks."""
import argparse
import sys
import time
import unittest

import numpy as np
import swap as s
from common6 import DS,hashfile,digest,require,load,run_dir,keyset
from verification.archived import install
from authority import AUTH,allocate
from statistics6 import calibrate,write_calibration,read_calibration
from draw_run import registered
import route_statistics as rs

FILES=('PLAN.md','swap.py','test_swap.py','swap_assess.py',
       '../split_width/width_analysis.py','../split_width/width_replay.py',
       '../authority.py','../route_statistics.py','../paired_subset.py','../draw_run.py',
       '../cross_audit.py','../adaptive/policy_run.py','../../statistics6.py')


def spec():
    old=s.old.check()
    frozen={s.old.tag(ph,d):hashfile(run_dir(s.old.tag(ph,d))/'accepted.json')
            for d in DS for ph in ('cal','test')}
    parent={d:hashfile(run_dir('width-assess-'+d)/'report/accepted.json') for d in DS}
    return dict(old=old,inputs=frozen,panels=parent,sources={k:hashfile(s.DIR/k) for k in FILES},
                authorization=AUTH,metrics=list(rs.METRICS),arms=list(s.ARMS),
                seed=rs.SEED,draws=rs.REPS)


def seal():
    design=spec()
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('test_swap'))
    require(tests.testsRun==6 and tests.wasSuccessful() and not tests.skipped and design==spec(),'tests')
    rs.fixed(s.LOCK,dict(spec=design,stamp=digest(design)),False)


def check():
    obj=load(s.LOCK)
    require(obj['stamp']==digest(obj['spec'])==digest(spec()),'P20c design changed')
    return obj['stamp']


def prepare(ds,stamp,verify):
    prev=load(s.LOCK)['spec']['old']
    name='swap-cal-'+ds
    key=s.old.tag('cal',ds)
    folder=run_dir(key)
    oldcal=read_calibration(folder/'cuts.json')
    require(hashfile(folder/'cuts.json')==load(run_dir(s.old.tag('test',ds))/'accepted.json')['cuts'],
            'P20 unsigned calibration')
    inputs=[folder.name]
    target=run_dir(name) if verify else allocate(name,inputs,stamp=stamp,dataset=ds)
    cfg=load(target/'config.json')
    require(cfg['parents']==inputs and cfg['scope']==dict(stamp=stamp,dataset=ds),'calibration scope')
    q,x,_=s.data('cal',ds,prev)
    cal=calibrate(ds,q,x,arm_ids=s.ARMS)
    require(cal.arm_ids==s.ARMS and set(cal.cuts)==set(oldcal.cuts) and
        all(cal.cuts[cat][k]==oldcal.cuts[cat][k] for cat in cal.cuts for k in s.ARMS[:s.N1]),
        'P20 cut recovery')
    where=target/'cuts.json'
    if not verify and not where.exists():
        write_calibration(where,cal)
    require(read_calibration(where)==cal,'calibration replay')
    rs.fixed(target/'accepted.json',dict(dataset=ds,stamp=stamp,calibration=cal.digest,
        cuts=hashfile(where),source=hashfile(folder/'accepted.json'),config=hashfile(target/'config.json'),
        order=keyset(q)),verify)
    print('calibrated',ds,len(q),len(cal.rows),cal.digest,flush=True)
    return (q,x),cal,(name,key,s.old.tag('test',ds))


def run(ds,workers,mode,verify):
    start=time.time()
    stamp=check()
    old=load(s.LOCK)['spec']['old']
    caldata,cal,inputs=prepare(ds,stamp,verify or mode!='run')
    q,x,z=s.data('test',ds,old)
    name=s.tag(ds)
    if mode=='audit':
        from cross_audit import audit
        audit(ds,s.ARMS,*caldata,q,x,lambda k:rs.read(name,k,stamp))
        return
    if mode=='run':
        registered(name,ds,s.ARMS,caldata,(q,x),cal,stamp,inputs,workers,verify)
    est,product,cats=rs.read_draws(name,ds,s.ARMS,stamp,inputs)
    tables=rs.tables(ds,s.ARMS,q,x,cal,est,product,cats)
    rs.parent_check(ds,tables['quality'])
    old_rows={r['arm']:r for r in rs.read('width-assess-'+ds,'quality',old)}
    require(all(abs(float(old_rows[r['arm']][k])-r[k])<1.e-12
                for r in tables['quality'][:s.N1] for k in rs.METRICS),'P20 point recovery')
    tables['intervals']=list(rs.comparisons(ds,s.ARMS,est,s.pairs()))
    for k in s.TERMS:
        tables[k]=list(rs.higher_order(ds,s.ARMS,est,s.contrasts(k),k))
    tables.update(s.attribution(ds,q,x,z,est,product,cats))
    require(stamp==check(),'changed sources')
    rs.save(name,tables,stamp,verify)
    print('verified',ds,name,len(tables),time.time()-start,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset',choices=(*DS,'seal','check'))
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--mode',choices=('run','tables','audit'),default='run')
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    install()
    if args.dataset in ('seal','check'):
        if args.dataset=='seal':
            seal()
        print('P20c',check())
    else:
        run(args.dataset,args.workers,args.mode,args.verify)
