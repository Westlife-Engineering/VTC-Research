"""P29 runner. Jobs recover one block at a time, with byte verification of the full study."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import multiprocessing as mp
import shutil
import time
import unittest
import numpy as np

import tri_engine as te
import tri_probe as tp
import tri_data as td
from tri_data import (cp,cc,cd,cm,DS,V,M,K,R,p,s,ev,prev,hf,co,pr,hc,study,require,install,keyset,hashfile,
     load,digest,checked_csv,csv_rows,TOL,REF,scan,run_dir,allocate,AUTH,END,rd,parent,GATES,NAMES,ROOT,
     LOCK,OUT,HERE,TAG,CHUNKS,KEYS,COUNT,CHOICES,TRIPLES,CODES,IDS,keyname)

FILES=('PLAN.md','tri_data.py','tri_engine.py','tri_probe.py','tri_run.py','test_tri_engine.py',
       '../concentration/cp_core.py','../concentration/cp_probe.py','../concentration/cp_reduce.py',
       '../concentration/cp_masks.py','../concentration/cp_data.py','../host_frontier/hf_core.py',
       '../host_frontier/hf_omit.py','../gate_limits/limit_scan.py','../gate_limits/switch_kernel.py',
       '../risk_panorama/rp_summary.py','../host_frontier/hf_report.py','../design.py',
       '../operations/control.py','../authority.py')
TOTAL=13413317940
BAG=None
NESTED=sum(len(tp.prior_indices(a,b))for a,b in CHUNKS)


def design():
    stamp=cp.cr.check()
    require(2*COUNT*568843==TOTAL and len(CHOICES)==225 and NESTED>=45,'roster')
    return dict(authorization=AUTH,prior=stamp,source={k:hashfile(HERE/k)for k in FILES},
        receipts=hashfile(run_dir(cd.TAG)/'accepted.json'),prior_tables=hashfile(cp.BUNDLE/'accepted.json'),
        anchor=hashfile(td.FULL),membership=digest(td.roster()),fields=list(CODES),
        controls=list(REF),static=list(CHOICES),sides=list(td.LABEL),axes=digest(td.axes_table()),
        names=list(NAMES),count=COUNT,states=TOTAL,block=td.BATCH,nested=NESTED,
        readings=list(te.TITLES),conditions=list(te.PANEL),drops=list(te.DROPS),libraries=list(DS))


def check():
    h=load(LOCK)
    require(h['stamp']==digest(h['design'])==digest(design()),'P29 signature')
    return h['stamp']


def seal():
    before=design()
    tp.smoke(tp.evidence('smoke'))
    require(before==design() and not LOCK.exists() and not(R/'control'/(TAG+'-id')).exists(),'new plan')
    s.rs.fixed(LOCK,dict(design=before,stamp=digest(before)),False)
    print('signed',check(),TOTAL,NESTED,flush=True)


def prepare(stamp,verify):
    x=tp.evidence(stamp)
    base=run_dir(TAG)if verify else allocate(TAG,[run_dir(cd.TAG).name],stamp=stamp,labels=COUNT,
                     conditions=len(KEYS),states=TOTAL)
    axes=td.axes_table()
    tables={k:checked_csv(OUT/(k+'.csv'),u,verify)for k,u in (
          ('trials',td.roster()),('axes',axes),('gates',cd.drivers()),('signals',
           [r for r in cd.concentration()if r['code']in CODES]))}
    prior=run_dir(cd.TAG)
    s.rs.fixed(base/'inputs.json',dict(run=base.name,stamp=stamp,tables=tables,
          config=hashfile(base/'config.json'),axis_input=hashfile(prior/'inputs.npz'),
          order=load(prior/'inputs.json')['order']),verify)
    return x,base,stamp,verify,{k['key']:k['states']for k in axes}


def solve(job):
    i,j=job
    data,base,stamp,verify,expect=BAG
    key=keyname(i,j)
    folder=base/'cells'/key
    args,center,used,old=tp.build(data,i,j)
    z,ds,_,_=args[1]
    sha=p.compress(folder/'axes.npz',dict(joint=z,used=used,inside=center,**ds),verify)
    total=Counter()
    hashes={}
    clock=time.monotonic()
    for u,(a,b) in enumerate(CHUNKS):
        path=folder/f'{a:05}.npz'
        receipt=path.with_suffix('.json')
        test=u==((i+1)*17+j)%len(CHUNKS)
        scope=dict(key=key,stamp=stamp,axis=sha,first=a,stop=b,spot=test)
        if not verify and receipt.exists():
            rec=load(receipt)
            require(rec['scope']==scope and rec['sha256']==hashfile(path)and
                    rec['bytes']==path.stat().st_size,'resume')
        else:
            require(time.time()<END and shutil.disk_usage(R).free>10*2**30,'available workspace')
            start=time.time()
            cpu=time.process_time()
            f,stats=te.block(*args,a,b,center,test)
            stats['nested']=tp.check_match(f,a,b,old)
            proof=p.compress(path,f,verify)
            del f
            clocks=load(receipt)['clocks']if receipt.exists()else dict(
                  start=start,stop=time.time(),cpu=time.process_time()-cpu)
            rec=s.rs.fixed(receipt,dict(scope=scope,sha256=proof,stats=stats,clocks=clocks,
                                     bytes=path.stat().st_size),verify)
        total.update(rec['stats'])
        total['bytes']+=rec['bytes']
        hashes[str(a)]=hashfile(receipt)
        if (u+1)%30==0:
            print('block',key,u+1,len(CHUNKS),round(time.monotonic()-clock,2),
                {k:total[k]for k in ('states','raw','spare_iso_omit','drop_both','full_U_W2',
                         'full_all','inside_drop_all','bytes')},flush=True)
    require(total['states']==expect[key]and len(hashes)==len(CHUNKS)and total['nested']==NESTED,'cell')
    s.rs.fixed(folder/'accepted.json',dict(key=key,stamp=stamp,axis=sha,pieces=hashes,stats=dict(total)),verify)
    return key,hashfile(folder/'accepted.json'),dict(total)


def run(workers,verify):
    global BAG
    stamp=check()
    BAG=prepare(stamp,verify)
    # Interleave long axes and ordinary ones so no long H13 is left for the end.
    jobs=sorted(KEYS,key=lambda q:(0 if q in [(2,29),(3,29),(4,29),(4,46),(3,47),(2,41)]else
         1 if q[0]==12 else 2,-BAG[4][keyname(*q)],q[1],q[0]))
    records={}
    total=Counter()
    t=time.monotonic()
    with mp.get_context('fork').Pool(workers)as pool:
        for n,(key,h,stats)in enumerate(pool.imap_unordered(solve,jobs),1):
            require(key not in records,'duplicate cell')
            records[key]=h
            total.update(stats)
            print('finished',n,len(KEYS),key,round(time.monotonic()-t,2),dict(total),flush=True)
    base=BAG[1]
    require(len(records)==len(KEYS)and total['states']==TOTAL and check()==stamp,'P29 accounting')
    s.rs.fixed(base/'accepted.json',dict(stamp=stamp,run=base.name,inputs=hashfile(base/'inputs.json'),
          grid=records,stats=dict(total)),verify)
    print('accepted',verify,stamp,dict(total),flush=True)


def tests():
    suite=unittest.defaultTestLoader.loadTestsFromName('test_tri_engine')
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    require(result.wasSuccessful()and not result.skipped and result.testsRun==4,'tests')


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('action',choices=('seal','check','run'))
    a.add_argument('--verify',action='store_true')
    a.add_argument('--workers',type=int,default=16)
    args=a.parse_args()
    install()
    tests()
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/'run.lock').open('a')as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action=='seal':
            seal()
        elif args.action=='check':
            print(check())
        else:
            run(args.workers,args.verify)
