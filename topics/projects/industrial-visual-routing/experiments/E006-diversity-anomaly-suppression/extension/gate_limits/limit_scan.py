"""Compute the signed P23 native staircases. Only genuine single-endpoint scores enter sweep."""
import sys
import os
import time
import argparse
import multiprocessing as mp
import unittest
from pathlib import Path
import numpy as np
import switch_kernel as sk
import limit_inputs as inp
from limit_inputs import (DIR,ROOT,OUT,P22,PH,SIGNALS,KEYS,DS,g,p4,s,install,load,require,
                          hashfile,digest,checked_csv,run_dir,csv_rows)
from authority import AUTH, allocate
sys.path.insert(0,str(DIR.parent/'transmission'))
import thresholds as th

LOCK=ROOT/'protocol.json'
CHUNK=96
CNT=('micro_tp','fp','tp','micro_lower','fp_lower','micro_upper','fp_upper')
RANK=('auroc','ap','micro_at_05')
LIMITS=('controls','envelope')
LOCAL=('PLAN.md','KERNEL.md','switch_kernel.cpp','switch_kernel.py','test_switch_kernel.py',
       'limit_inputs.py','limit_scan.py','test_limit_scan.py','../transmission/thresholds.py',
       '../conditional/prepare.py','../conditional/grid.py','../authority.py')
STATIC=tuple('P4__'+k if k in (g.LOW,g.HIGH) else k for k in g.ALIAS)
P4KEYS=tuple('P4__'+k for k in KEYS)
DATA=None


def tag(signal):
    return 'switch-limits-'+signal


def sources():
    return [n for d in DS for p in PH for n in (p4.tag(p,d),inp.source(p,d))]+[
         n+'-'+d for d in DS for n in ('pressure-grid','pressure-assess')]


def design():
    lib=sk._library_path(hashfile(sk.SOURCE))
    reports=[p for d in DS for name in ('quality','check') for p in sorted((P22/d).glob(name+'_*.csv'))]
    reports.extend(P22/(k+'.csv') for k in LIMITS)
    return dict(authorization=AUTH,p4=p4.check(),signals=list(SIGNALS),kernel=hashfile(lib),
                sources={k:hashfile(DIR/k) for k in LOCAL},
                inputs={k:hashfile(run_dir(k)/'accepted.json') for k in sources()},
                reports={str(f.relative_to(P22)):hashfile(f) for f in reports},chunk=CHUNK,
                paths=digest(g.inventory()),controls=list(s.REF),counts=list(CNT),rank=list(RANK))


def check():
    rec=load(LOCK)
    require(rec['stamp']==digest(rec['design'])==digest(design()),'P23 design drift')
    return rec['stamp']


def seal():
    rec=design()
    tests=unittest.defaultTestLoader.discover(str(DIR),pattern='test_*.py')
    outcome=unittest.TextTestRunner(verbosity=2).run(tests)
    require(outcome.wasSuccessful() and not outcome.skipped and outcome.testsRun>=10 and design()==rec,'tests/seal')
    s.rs.fixed(LOCK,dict(design=rec,stamp=digest(rec)),False)
    print('P23 sealed',check(),flush=True)


def baseline(d):
    names=set(STATIC+P4KEYS)
    def table(stem):
        data=[r for f in sorted((P22/d).glob(stem+'_*.csv')) for r in csv_rows(f) if r['arm'] in names]
        require(len(data)==len(names)==len({r['arm'] for r in data}),'P22 table size')
        return {r['arm']:r for r in data}
    q,z=table('quality'),table('check')
    src=run_dir('pressure-grid-'+d)
    require(hashfile(src/'alarms.npy')==load(src/'accepted.json')['files']['alarms'],'alarm array')
    counts=np.load(src/'alarms.npy',allow_pickle=False).sum(axis=0)
    for a,row in q.items():
        j=int(row['index'])
        require(z[a]['index']==row['index'],'P22 index')
        for key,n in zip(CNT,(*counts[1,:,j],*counts[0,:2,j],*counts[2,:2,j]),strict=True):
            require(int(row.setdefault(key,n))==n,'P22 alarm drift')
    return {a:np.asarray([float((z[a] if k=='micro_at_05' else q[a])[k]) for k in CNT+RANK])
              for a in names}


def oracle(zc,zt,y,cal,test,low,high,thresholds):
    """Bounded Python checks, independent of the native update code."""
    cut=np.where(zc[None,:]>=thresholds[:,None],cal[:,high],cal[:,low])
    ix=(95*len(zc)+99)//100-1
    t=np.partition(cut,ix,axis=1)[:,ix]
    x=np.where(zt[None,:]>=thresholds[:,None],test[:,high],test[:,low])
    counts=[(x[:,y==v]>(t+eps)[:,None]).sum(1) for eps in (-1.e-6,1.e-6) for v in (1,0)]
    return np.column_stack((t,th.metrics(x,t,y),*counts))


def audit_native(right,v,inputs,low,high):
    probe=np.unique(np.r_[[-np.inf,-4.,0.,1.25,2.,4.,np.inf],
                            right[np.linspace(0,len(right)-1,15,dtype=int)]])
    static=oracle(*inputs,low,high,probe)
    actual=v[np.searchsorted(right,probe)]
    require(np.array_equal(static[:,[0,1,2,3,7,8,9,10]],actual[:,[0,1,2,3,7,8,9,10]])
        and np.allclose(static[:,4:7],actual[:,4:7],rtol=0.,atol=1.e-12),'independent sweep audit')


def assemble(items,lo,hi,grid,sig,spot=False):
    """Scatter product transitions one slot after each closed right boundary."""
    require(np.isin(lo,np.arange(len(STATIC))).all() and np.isin(hi,np.arange(len(STATIC))).all(),
            'endpoint bounds')
    lo,hi=(np.ascontiguousarray(v,dtype=np.int32) for v in (lo,hi))
    size=(len(lo),len(grid))
    counts=np.zeros((*size,7),dtype=np.int16)
    ranks=np.zeros((*size,3),dtype=np.longdouble)
    micro=0
    for cat,(a,b,y,cal,test,t,_,_) in items.items():
        args=(a[:,sig],b[:,sig],y,cal,test)
        right,v=sk.sweep(*args,lo,hi)
        if spot:
            for i in sorted(set((0,len(lo)//2,len(lo)-1))):
                audit_native(right,v[i],args,lo[i],hi[i])
        if sig==0:
            require(np.array_equal(v[:,np.searchsorted(right,2.),0],t),'changed P4 calibration '+cat)
        micro+=int((y==1).sum())
        j=np.searchsorted(grid,right[:-1])
        require(np.array_equal(grid[j],right[:-1]) and right[-1]==np.inf,'merge endpoints')
        cv=v[:,:,[1,2,3,7,8,9,10]].astype(np.int16)
        rv=v[:,:,4:7].astype(np.longdouble)
        counts[:,0]+=cv[:,0]
        ranks[:,0]+=rv[:,0]
        counts[:,j+1]+=np.diff(cv,axis=1)
        ranks[:,j+1]+=np.diff(rv,axis=1)
    np.cumsum(counts,axis=1,dtype=np.int16,out=counts)
    np.cumsum(ranks,axis=1,out=ranks)
    ranks[:,:,:2]/=len(items)
    ranks[:,:,2]/=micro
    r=ranks.astype(np.float64)
    require(counts.min()>=0 and np.all(counts[:,:,3:5]>=counts[:,:,:2])
           and np.all(counts[:,:,:2]>=counts[:,:,5:7]) and np.all(counts[:,:,0]<=counts[:,:,2])
           and np.isfinite(r).all() and r.min()>=-1.e-13 and r.max()<=1+1.e-13,'invalid staircases')
    return counts,r


def axis(items,i):
    return np.r_[np.unique(np.concatenate([a[:,i] for v in items.values() for a in v[:2]])),np.inf]


def compare(grid,ct,rv,q,sl,sig):
    targets=[(0,[q[STATIC[j]] for j in g.RIGHT[sl]]),(-1,[q[STATIC[j]] for j in g.LEFT[sl]])]
    if sig==0:
        targets.append((np.searchsorted(grid,2.),[q[k] for k in P4KEYS[sl]]))
    maximum=0.
    for at,expected in targets:
        ex=np.asarray(expected)
        require(np.array_equal(ct[:,at],ex[:,:7]),'P22 mismatch in counts')
        maximum=max(maximum,float(np.abs(rv[:,at]-ex[:,7:]).max()))
    require(maximum<1.e-12,'P22 ranking drift '+str(maximum))
    return maximum


def chunks():
    return [(k,min(k+CHUNK,len(KEYS))) for k in range(0,len(KEYS),CHUNK)]


def batch(bounds):
    sig,products,old,grids,folder,stamp,verify=DATA
    start,end=bounds
    sl=slice(start,end)
    mark=folder/'pieces'/f'{start:05d}'/'accepted.json'
    info=dict(stamp=stamp,signal=SIGNALS[sig],begin=start,end=end)
    wall,cpu=time.time(),time.process_time()
    if mark.exists() and not verify:
        rec=load(mark)
        require(all(rec[k]==v for k,v in info.items()) and
                all(hashfile(mark.parent/f)==sha for f,sha in rec['files'].items()),'partial piece')
        return start,hashfile(mark)
    files={}
    errors={}
    for d in DS:
        subset={name:(a,b,y,c,x,t[sl],ix,iy) for name,(a,b,y,c,x,t,ix,iy) in products[d].items()}
        ct,rv=assemble(subset,g.LEFT[sl],g.RIGHT[sl],grids[d],sig,spot=True)
        errors[d]=compare(grids[d],ct,rv,old[d],sl,sig)
        for suffix,v in (('counts',ct),('rank',rv)):
            name=d+'-'+suffix+'.npy'
            files[name]=s.rs.stable_array(mark.parent/name,v,verify)
    timing=load(mark)['timing'] if mark.exists() else dict(start=wall,end=time.time(),cpu=time.process_time()-cpu)
    s.rs.fixed(mark,dict(**info,files=files,timing=timing,errors=errors),verify)
    print('piece',SIGNALS[sig],start,end,max(errors.values()),'elapsed',round(time.time()-wall,2),
          'cpu',round(time.process_time()-cpu,3),flush=True)
    return start,hashfile(mark)


def sweep_all(workers,verify,preview):
    global DATA
    stamp='preflight' if preview else check()
    data={d:inp.products(d,p4.check()) for d in DS}
    prior={d:baseline(d) for d in DS}
    for sig,name in enumerate(SIGNALS):
        grids={d:axis(data[d],sig) for d in DS}
        print('grid',name,[len(v) for v in grids.values()],flush=True)
        if preview:
            ids=np.r_[0,1,123,4152,4409,8009,8010,len(KEYS)-1]
            for d in DS:
                items={key:(a,b,y,c,x,t[ids],i,j) for key,(a,b,y,c,x,t,i,j) in data[d].items()}
                ct,rv=assemble(items,g.LEFT[ids],g.RIGHT[ids],grids[d],sig,True)
                for i,k in enumerate(ids):
                    compare(grids[d],ct[i:i+1],rv[i:i+1],prior[d],slice(k,k+1),sig)
            continue
        folder=allocate(tag(name),[run_dir(v).name for v in sources()],stamp=stamp,signal=name,
                        order=digest(list(KEYS))) if not verify else run_dir(tag(name))
        axes={d:s.rs.stable_array(folder/(d+'.npy'),v,verify) for d,v in grids.items()}
        DATA=sig,data,prior,grids,folder,stamp,verify
        with mp.get_context('fork').Pool(workers) as pool:
            marks={str(k):v for k,v in pool.imap_unordered(batch,chunks())}
        require(len(marks)==len(chunks()) and check()==stamp,'incomplete')
        rec=dict(stamp=stamp,signal=name,run=folder.name,config=hashfile(folder/'config.json'),
                 pieces=marks,axes=axes,paths=len(KEYS),dimensions={d:len(v) for d,v in grids.items()})
        s.rs.fixed(folder/'accepted.json',rec,verify)
        print('accepted',name,hashfile(folder/'accepted.json'),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('seal','check','preflight','run'))
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--verify',action='store_true')
    opts=ap.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','only CPU')
    install()
    if opts.action=='seal':
        seal()
    elif opts.action=='check':
        print(check())
    else:
        sweep_all(opts.workers,opts.verify,opts.action=='preflight')
