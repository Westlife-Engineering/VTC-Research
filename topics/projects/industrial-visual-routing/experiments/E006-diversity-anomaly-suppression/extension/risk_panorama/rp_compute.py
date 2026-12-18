"""P27. Checkpointed CPU matrix. Verify by full deterministic recomputation."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import fcntl
import multiprocessing as mp
import shutil
import time
import numpy as np
import rp_data as rd
from rp_data import (ROOT,TAG,OUT,HERE,LOCK,DS,AUTH,END,install,allocate,run_dir,require,
  digest,load,hashfile,checked_csv,hc,hf,prev,study,RISKS,PREVIOUS,ARMS,BATCH,CHUNKS,
  DIRECTIONS,R,p,s,ev)
import rp_core as core

FILES=('PLAN.md','rp_data.py','rp_core.py','rp_compute.py','../host_frontier/hf_report.py',
       '../host_frontier/hf_compute.py','../host_frontier/hf_core.py','../host_frontier/hf_omit.py',
       '../gate_limits/limit_scan.py','../gate_precision/precision.py','../gate_limits/switch_kernel.cpp',
       '../gate_limits/switch_kernel.py','../operations/control.py','../authority.py')
CACHE=None


def spec():
    return dict(authorization=AUTH,P26=hc.check(),P9=study.check(),panel=hashfile(rd.ACCEPT),
      gate=hashfile(rd.GATE),files={k:hashfile(HERE/k)for k in FILES},
      parents={k:hashfile(run_dir(k)/'accepted.json')for k in rd.parents()},
      membership=digest(rd.roster()),blocks=BATCH,signals=list(RISKS),columns=list(rd.co.DESCRIPTION),
      rank=list(rd.co.RANKS),controls=list(hf.REF),tests=list(rd.co.FILTERS),
      metadata=list(prev.PANEL),order=list(DS))


def check():
    info=load(LOCK)
    require(info['stamp']==digest(info['design'])==digest(spec()),'P27 seal')
    return info['stamp']


def preflight(action):
    require(not LOCK.exists()and not (R/'control'/(TAG+'-id')).exists(),'grid exists')
    design=spec()
    x=rd.prepare()
    headers=rd.signals(x[0])
    require(len(headers)==1414,'gate list')
    for name in PREVIOUS:
        j=RISKS.index(name)
        view=rd.select(x,j)
        out,a=core.block(view,0,4,True)
        prior=PREVIOUS[name]
        root,rec,z,_,_=prev.signed(prior,design['P26'])
        for cut in sorted({i//hf.BATCH*hf.BATCH for i in DIRECTIONS[:4]}):
            fresh=np.flatnonzero(np.array(DIRECTIONS[:4])//hf.BATCH==cut//hf.BATCH)
            old=np.array(DIRECTIONS)[fresh]-cut
            _,base=prev.verified(root,rec,prior,cut,cut+hf.BATCH)
            with base:
                core.prior_comparison(out,base,fresh,old,z,view[0][1])
        print('old',name,a['raw'],flush=True)
    if action=='seal':
        require(design==spec(),'changed inputs')
        s.rs.fixed(LOCK,dict(design=design,stamp=digest(design)),False)
        print(check(),flush=True)


def begin(stamp,verify):
    context=rd.prepare()
    rows=rd.signals(context[0])
    products=context[3]
    tables={k:checked_csv(OUT/(k+'.csv'),data,verify)
            for k,data in [('signals',rows),('directions',rd.roster())]}
    base=run_dir(TAG)if verify else allocate(TAG,[run_dir(k).name for k in rd.parents()],stamp=stamp,
          length=len(DIRECTIONS),signals=len(rows),states=sum(t['shared']for t in rows)*len(DIRECTIONS))
    meta=dict(run=base.name,config=hashfile(base/'config.json'),stamp=stamp,products=products,tables=tables)
    s.rs.fixed(base/'inputs.json',meta,verify)
    return context,base,rows


def scan_signal(j):
    x,folder,stamp,verify=CACHE
    view=rd.select(x,j)
    name=RISKS[j]
    root=folder/'signals'/name
    axes=view[0]
    hdr=p.compress(root/'axes.npz',dict(joint=axes[0],**axes[1]),verify)
    parts={}
    totals=Counter()
    for a,b in CHUNKS:
        path=root/f'{a:04d}.npz'
        receipt=root/f'{a:04d}.json'
        prefix=dict(name=name,stamp=stamp,first=a,stop=b,axis=hdr)
        if not verify and receipt.exists():
            rec=load(receipt)
            require(all(rec[k]==v for k,v in prefix.items())and
                    rec['archive']==hashfile(path),'stale signal piece')
        else:
            require(shutil.disk_usage(R).free>10*(2**30)and time.time()<END,'disk or time')
            start=time.time()
            cpu=time.process_time()
            raw,stats=core.block(view,a,b,True)
            key=p.compress(path,raw,verify)
            del raw
            timing=load(receipt)['timing']if receipt.exists()else dict(start=start,
                                stop=time.time(),cpu=time.process_time()-cpu)
            rec=s.rs.fixed(receipt,dict(**prefix,archive=key,timing=timing,
                stats=stats,bytes=path.stat().st_size),verify)
        parts[str(a)]=hashfile(receipt)
        totals.update(rec['stats'])
        totals['bytes']+=rec['bytes']
    require(totals['states']==len(DIRECTIONS)*len(axes[0]),'signal length')
    header=dict(stamp=stamp,pieces=parts,signal=name,axis=hdr,stats=dict(totals))
    record=root/'accepted.json'
    s.rs.fixed(record,header,verify)
    return j,hashfile(record),dict(totals)


def run(workers,verify):
    global CACHE
    stamp=check()
    ctx,folder,rows=begin(stamp,verify)
    CACHE=ctx,folder,stamp,verify
    first=list(dict.fromkeys([*PREVIOUS,'MS0194','MS0739',*rd.m.FOCUS]))
    order=first+[k for k in RISKS if k not in first]
    jobs=[RISKS.index(k)for k in order]
    require(len(set(jobs))==len(jobs)==1414,'dispatch order')
    start=time.time()
    counts=Counter()
    hashes={}
    with mp.get_context('fork').Pool(workers)as pool:
        for n,(j,h,t)in enumerate(pool.imap_unordered(scan_signal,jobs,chunksize=1),1):
            require(t['states']==rows[j]['shared']*len(DIRECTIONS)and RISKS[j]not in hashes,'inventory')
            hashes[RISKS[j]]=h
            counts.update(t)
            if n<=len(first)or n%10==0 or n==len(jobs):
                print(n,len(jobs),RISKS[j],round(time.time()-start,1),dict(counts),flush=True)
    require(stamp==check()and counts['states']==20102875*550 and len(hashes)==1414
            and counts['raw']==counts['expanded'],'incomplete census')
    s.rs.fixed(folder/'accepted.json',dict(stamp=stamp,run=folder.name,inputs=hashfile(folder/'inputs.json'),
              signals=hashes,stats=dict(counts)),verify)
    print('accepted',verify,stamp,dict(counts),flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('action',choices=('check','test','smoke','seal','run'))
    ap.add_argument('--workers',type=int,default=12)
    ap.add_argument('--verify',action='store_true')
    a=ap.parse_args()
    install()
    hc.tests()
    if a.action=='check':
        print(check(),flush=True)
    elif a.action!='test':
        with (ROOT/'current.lock').open('a')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if a.action in ('smoke','seal'):
                preflight(a.action)
            else:
                run(a.workers,a.verify)
