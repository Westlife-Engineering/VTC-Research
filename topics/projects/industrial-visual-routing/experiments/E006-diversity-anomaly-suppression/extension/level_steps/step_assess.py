"""P20e. Register a CPU replay from P20b parents, then refit calibrated comparisons."""
import argparse
import time
import unittest
import numpy as np

import step_analysis as s
from step_analysis import p,old,rs,LOCK
from common6 import DS,digest,load,run_dir,keyset,require,hashfile
from statistics6 import calibrate,write_calibration,read_calibration
from verification.archived import install
from authority import AUTH,allocate
from draw_run import registered
from analysis6 import checked_csv

SOURCES=('PLAN.md','level_ops.py','step_analysis.py','step_assess.py','test_level_ops.py',
         '../control_bands.py','../draw_run.py','../authority.py','../route_statistics.py',
         '../paired_subset.py','../cross_audit.py','../../statistics6.py')


def spec():
    return dict(parent=old.check(),authorization=AUTH,sources={k:hashfile(p.HERE/k) for k in SOURCES},
        receipts={old.tag(ph,d):hashfile(run_dir(old.tag(ph,d))/'accepted.json') for ph,d in p.SPLITS},
        protocols={k:hashfile(s.OUT/(k+'.csv')) for k in ('inventory','development')},
        arms=list(p.ARMS),pis=list(s.PIS),seed=rs.SEED,repetitions=rs.REPS)


def preview(verify):
    stamp=old.check()
    q,x,_=s.data('dev','KSDD2',stamp)
    y=np.array([bool(v['gold']) for v in q])
    ap=p.prior_ap(y,x,(*s.PIS,y.mean()))
    z=[dict(arm=a,images=len(q),positive=int(y.sum()),ap=ap[-1,j],
            **{f'pi_{int(v*1000)}':ap[k,j] for k,v in enumerate(s.PIS)}) for j,a in enumerate(p.ARMS)]
    print('inventory',checked_csv(s.OUT/'inventory.csv',list(p.DESIGN.values()),verify),flush=True)
    print('development',checked_csv(s.OUT/'development.csv',z,verify),flush=True)
    print('dev peak',max(z[64:64+len(p.PATHS)],key=lambda r:r['ap']),flush=True)


def check():
    signed=load(LOCK)
    require(signed['stamp']==digest(signed['spec'])==digest(spec()),'P20e changed')
    return signed['stamp']


def seal():
    preview(True)
    prev=spec()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('test_level_ops'))
    require(result.testsRun>=9 and result.wasSuccessful() and not result.skipped and prev==spec(),'P20e tests')
    rs.fixed(LOCK,dict(spec=prev,stamp=digest(prev)),False)
    print('registered',check(),flush=True)


def prepare(ds,stamp,verify):
    prev=load(LOCK)['spec']['parent']
    tag='steps-cal-'+ds
    source=old.tag('cal',ds)
    folder=run_dir(source)
    keys=[folder.name]
    dest=run_dir(tag) if verify else allocate(tag,keys,stamp=stamp,dataset=ds)
    record=load(dest/'config.json')
    require(record['parents']==keys and record['scope']==dict(stamp=stamp,dataset=ds),'calibration identity')
    q,x,_=s.data('cal',ds,prev)
    cal=calibrate(ds,q,x,arm_ids=p.ARMS)
    parent=read_calibration(folder/'cuts.json')
    require(hashfile(folder/'cuts.json')==load(run_dir(old.tag('test',ds))/'accepted.json')['cuts'] and
            all(cal.cuts[c][prefix+a]==parent.cuts[c][prefix+b]
                for c in parent.cuts for a,b in p.CHECKS.items() for prefix in s.PRE),'P20b replay')
    path=dest/'cuts.json'
    if not verify and not path.exists():
        write_calibration(path,cal)
    require(cal==read_calibration(path),'saved cuts mismatch')
    rs.fixed(dest/'accepted.json',dict(stamp=stamp,config=hashfile(dest/'config.json'),
             dataset=ds,cuts=hashfile(path),parent=hashfile(folder/'accepted.json'),order=keyset(q)),verify)
    print('cuts',ds,len(cal.rows),cal.digest,flush=True)
    return (q,x),cal,path,(tag,source,old.tag('test',ds))


def run(ds,mode,workers,verify):
    ts=time.time()
    stamp=check()
    name='steps-assess-'+ds
    caldata,cal,calfile,inputs=prepare(ds,stamp,verify or mode!='run')
    q,x,m=s.data('test',ds,load(LOCK)['spec']['parent'])
    if mode=='audit':
        from cross_audit import audit
        audit(ds,p.ARMS,*caldata,q,x,lambda k:rs.read(name,k,stamp))
        return
    if mode=='run':
        registered(name,ds,p.ARMS,caldata,(q,x),cal,stamp,inputs,workers,verify)
    est,prod,cats=rs.read_draws(name,ds,p.ARMS,stamp,inputs)
    results=rs.tables(ds,p.ARMS,q,x,cal,est,prod,cats)
    rs.parent_check(ds,results['quality'])
    results['intervals']=list(rs.comparisons(ds,p.ARMS,est,s.pairs()))
    for k,terms in s.interactions().items():
        results[k]=list(rs.higher_order(ds,p.ARMS,est,terms,k))
    results.update(s.diagnose(ds,q,x,m,cal.cuts,calfile,est,prod,cats))
    require(stamp==check(),'step evidence changed')
    rs.save(name,results,stamp,verify)
    print('verified',ds,len(results),'seconds',time.time()-ts,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('target',choices=(*DS,'preview','seal','check'))
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--mode',choices=('run','tables','audit'),default='run')
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    install()
    if args.target=='preview':
        preview(args.verify)
    elif args.target=='seal':
        seal()
    elif args.target=='check':
        print(check())
    else:
        run(args.target,args.mode,args.workers,args.verify)
