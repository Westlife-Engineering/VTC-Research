"""Signed CPU transition runs for P30. Each signal can be independently inspected."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import multiprocessing as mp
import os
import shutil
import time
import unittest
import numpy as np
import rb_probe as probe
import rb_data as t
import rb_compact as store
from rb_data import (TAG,ROOT,LOCK,OUT,HERE,AUTH,rd,p,s,co,DS,V,M,K,require,install,allocate,load,hashfile,REF,
                      run_dir,checked_csv,digest,ARMS,CHUNKS,SIGNALS,NAMES,R)
from rb_compact import PANEL
from authority import END

SOURCES=('rb_data.py','rb_probe.py','rb_compact.py','test_rb.py','rb_run.py','PLAN.md',
         '../risk_panorama/rp_data.py','../risk_panorama/rp_core.py','../risk_panorama/rp_overlap.py',
         '../risk_panorama/rp_summary.py','../concentration/cp_data.py','../concentration/cp_run.py',
         '../gate_limits/switch_kernel.py','../gate_limits/switch_kernel.cpp','../host_frontier/hf_core.py',
         '../host_frontier/hf_omit.py','../operations/control.py','../authority.py')
CTX=None


def design():
    parents=[rd.TAG,t.cd.TAG]
    return dict(authorization=AUTH,P27=t.overlap.check(),P28=t.original.check(),
       inputs={k:hashfile(run_dir(k)/'accepted.json')for k in parents},
       scripts={k:hashfile(HERE/k)for k in SOURCES},catalog=digest(t.roster()),
       directions=len(ARMS),panels=list(PANEL),signals=len(NAMES),levels=list(t.LEVELS),
       arms=list(t.DIRECTIONS),order=list(DS),controls=list(REF),trigger=list(t.Z),concentration=list(t.CODES),
       slopes=list(t.ALPHA),membership=digest(t.SIGNALS),native_names=list(co.DESCRIPTION+co.RANKS),
       batch=[list(pair)for pair in CHUNKS],phase_order=[list(x)for x in t.SPLITS])


def check():
    v=load(LOCK)
    require(v['stamp']==digest(v['design'])==digest(design())and os.environ.get('CUDA_VISIBLE_DEVICES')=='',
            'P30 scope changed')
    return v['stamp']


def seal():
    require(not LOCK.exists() and not (R/'control'/(TAG+'-id')).exists(),'new run')
    d=design()
    probe.smoke()
    require(d==design(),'spec changed')
    s.rs.fixed(LOCK,dict(design=d,stamp=digest(d)),False)
    print('sealed',check(),flush=True)


def part(view,axis,spec,root,prefix,prior,verify,a,b):
    path=root/f'{a:04}.npz'
    manifest=path.with_suffix('.json')
    scope=dict(**prefix,first=a,stop=b)
    if not verify and manifest.exists():
        prev=load(manifest)
        require(prev['scope']==scope and prev['file']==hashfile(path),'resume guard')
        return hashfile(manifest),prev
    require(shutil.disk_usage(R).free>10*2**30 and time.time()<END,'disk or time')
    start=time.time()
    cpu=time.process_time()
    f,v=t.block(view,a,b,True)
    linked=-1
    if spec['kind']=='risk' and a<len(rd.DIRECTIONS):
        linked=probe.overlap_rows(view,f,spec['risk'],a,b,prior)
    slim,checksums=store.compact(f,axis,view[0][2],b-a)
    stats=dict(zip(PANEL,slim['counts'].sum(0).tolist(),strict=True))
    for k in v:
        if k in PANEL:
            require(v[k]==stats[k],k+' raw check')
    stats.update({k:int(v[k])for k in ['states','ties0','ties1','flips0','flips1']})
    stats.update(duplicates=(b-a)*len(axis['joint'])if linked>=0 else 0,
               matches=linked if linked>=0 else 0)
    fp=p.compress(path,slim,verify)
    stats['bytes']=path.stat().st_size
    clock=load(manifest)['clock'] if verify else dict(start=start,end=time.time(),cpu=time.process_time()-cpu)
    entry=s.rs.fixed(manifest,dict(scope=scope,hashes=checksums,file=fp,stats=stats,clock=clock),verify)
    return hashfile(manifest),entry


def one(i):
    data,base,stamp,prior,verify=CTX
    view,axis,spec=t.project(data,i)
    name=NAMES[i]
    root=base/'signals'/name
    fp=p.compress(root/'axes.npz',axis,verify)
    scope=dict(stamp=stamp,signal=name,axis=fp)
    receipts={}
    total=Counter()
    for a,b in CHUNKS:
        h,report=part(view,axis,spec,root,scope,prior,verify,a,b)
        receipts[str(a)]=h
        total.update(report['stats'])
    require(total['states']==spec['states'],'complete')
    rec=dict(**scope,spec=spec,pieces=receipts,stats=dict(total))
    if spec['kind']=='risk':
        old=load(run_dir(rd.TAG)/'signals'/spec['risk']/'accepted.json')
        require(total['matches']==old['stats']['raw'] and total['duplicates']==old['stats']['states'],'signed overlap')
    header=root/'accepted.json'
    s.rs.fixed(header,rec,verify)
    return i,spec,dict(total),hashfile(header)


def order():
    ids=list(range(30))
    values=[1.,-1.,2**-12,-2**-12,4096.,-4096.]
    scale=values+[v for v in t.ALPHA if v not in values]
    for c in ('CP30','CP47','CP15','CP34','CP31','CP42','CP48','CP35','CP36'):
        for a in scale:
            for g in t.Z:
                ids.append(SIGNALS.index(('blend',g,c,a)))
    require(sorted(ids)==list(range(len(SIGNALS))),'entire queue')
    return ids


def run(n,verify):
    global CTX
    stamp=check()
    protocol=load(LOCK)['design']
    data,normal=t.evidence()
    roster=t.roster()
    tables={k:checked_csv(OUT/(k+'.csv'),rows,verify)for k,rows in (
         ('directions',roster),('normal',normal),('concentration',[r for r in t.cd.concentration()if r['code']in t.CODES]))}
    base=run_dir(TAG)if verify else allocate(TAG,[run_dir(k).name for k in (rd.TAG,t.cd.TAG)],stamp=stamp,
                            directions=len(ARMS),signals=len(SIGNALS))
    s.rs.fixed(base/'inputs.json',dict(tables=tables,stamp=stamp,run=base.name,
           config=hashfile(base/'config.json'),datasets=data[3]),verify)
    CTX=data,base,stamp,protocol['P27'],verify
    totals=Counter()
    rows={}
    archive={}
    start=time.time()
    try:
        with mp.get_context('fork').Pool(n)as pool:
            for count,(i,v,entry,sig) in enumerate(pool.imap_unordered(one,order()),1):
                require(i not in rows and NAMES[i]==v['name'],'unique signal')
                rows[i]=v
                archive[NAMES[i]]=sig
                totals.update(entry)
                if count<=31 or count%10==0 or count==len(NAMES):
                    print('signals',count,len(NAMES),NAMES[i],round(time.time()-start,1),
                        {k:totals[k]for k in ['states','raw','all12','spare_iso_omit','drop_fp','drop_both',
                                           'duplicates','matches','bytes']},flush=True)
    finally:
        CTX=None
    stats=checked_csv(OUT/'signals.csv',[rows[i]for i in range(len(NAMES))],verify)
    require(len(archive)==len(NAMES)and totals['states']==sum(v['states']for v in rows.values()) and
           totals['duplicates']==sum(r['shared']for r in rows.values()if r['kind']=='risk')*len(rd.DIRECTIONS)
           and stamp==check(),'complete coverage')
    s.rs.fixed(base/'accepted.json',dict(stamp=stamp,run=base.name,inputs=hashfile(base/'inputs.json'),signals=archive,
                   stats=dict(totals),table=stats),verify)
    print('accepted',verify,stamp,dict(totals),flush=True)


if __name__=='__main__':
    args=ArgumentParser()
    args.add_argument('action',choices=('seal','run','check'))
    args.add_argument('--workers',type=int,default=26)
    args.add_argument('--verify',action='store_true')
    par=args.parse_args()
    install()
    tests=unittest.defaultTestLoader.loadTestsFromName('test_rb')
    require(unittest.TextTestRunner(verbosity=1).run(tests).wasSuccessful(),'preflight')
    ROOT.mkdir(exist_ok=True,parents=True)
    if par.action=='check':
        print(check(),flush=True)
    else:
        with (ROOT/'current.lock').open('a')as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if par.action=='seal':
                seal()
            else:
                run(par.workers,par.verify)
