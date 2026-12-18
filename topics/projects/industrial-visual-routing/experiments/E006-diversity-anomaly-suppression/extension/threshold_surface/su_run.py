"""Partition by concentration cuts. Within a partition only changed products are advanced."""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
import multiprocessing as mp
import os
import shutil
import time
import numpy as np
import su_grid as h
import su_verify as witness
from su_grid import (LOCK,ROOT,R,OUT,HERE,TAG,RISK,CP,BATCH,LINES,DS,FIELDS,require,hashfile,run_dir,
                    load,digest,p,s,checked_csv,allocate)
from authority import END

UPSTREAM=h.g.TAG
FILES=('PLAN.md','su_grid.py','su_verify.py','su_run.py','test_su.py','../risk_crossing/rg_data.py',
    '../risk_crossing/rg_extract.py','../gate_limits/switch_kernel.cpp','../gate_limits/switch_kernel.py',
    '../risk_panorama/rp_data.py','../host_frontier/hf_omit.py','../host_frontier/hf_core.py',
    '../gate_precision/precision.py','../gate_limits/limit_screen.py','../operations/control.py','../authority.py')
GLOBAL=None


def design():
    return dict(authorization=h.AUTH,files={k:hashfile(HERE/k)for k in FILES},
       parent=hashfile(run_dir(UPSTREAM)/'accepted.json'),extract=hashfile(h.pre.DEST/'accepted.json'),
       references=list(h.REF),directions=h.labels(),risks=list(RISK),concentration=CP,
       fields=list(FIELDS),counts=list(h.co.DESCRIPTION),rank=list(h.co.RANKS),batch=BATCH)


def check():
    v=load(LOCK)
    require(v['design']==design()and v['stamp']==digest(v['design']),'unchanged P34')
    return v['stamp']


def tasks(axes):
    n=len(axes[CP])
    return [(z,k,min(k+BATCH,n)) for z in RISK for k in range(0,n,BATCH)]


def name(z,a,b):
    return f'{z}-{a:05}-{b:05}'


def traversal(axes):
    cp=axes[CP]
    obs=tuple(np.searchsorted(cp,x)for x in (.435,.435696935861624,.425,.45,.35,.5,0.,2.))
    def key(job):
        z,a,b=job
        pin=min([i for i,k in enumerate(obs)if a<=k<b]+[len(obs)])
        return pin,a,RISK[::-1].index(z)
    return sorted(tasks(axes),key=key)


def run_piece(job):
    z,a,b=job
    data,rec,base,verify,stamp=GLOBAL
    shared=data[2][z][0]
    cp=data[2][CP][0]
    key=name(*job)
    dest=base/'surface'/key
    receipt=dest/'accepted.json'
    signature=dict(z=z,a=a,b=b,stamp=stamp,states=len(shared),key=key)
    path=dest/'cells.npz'
    if receipt.exists() and not verify:
        old=load(receipt)
        require(old['scope']==signature and hashfile(path)==old['archive'],'resume receipt')
        return key,old['statistics'],hashfile(receipt),0.
    start=time.time()
    cpu=time.process_time()
    products={d:h.Library(data,z,d)for d in DS}
    pins=witness.witnesses(z,cp)
    prior=[]
    seq=[]
    digest_native=sha256()
    for u in range(a,b):
        require(time.time()<END and (u%8 or shutil.disk_usage(R).free>10*2**30),'availability')
        changed=0
        for d,lib in products.items():
            if lib.update(cp[u]):
                changed+=1
                digest_native.update(np.array([u,DS.index(d)],np.int32).tobytes())
                for values in (lib.c,lib.r,lib.masks):
                    digest_native.update(memoryview(np.ascontiguousarray(values)).cast('B'))
        require(changed>0,'CP change')
        cell=h.reduce_state(products,shared,u)
        if u in pins:
            for tag in pins[u]:
                witness.compare(cell,rec,tag,shared)
                prior.append(tag)
        cell['change']+=(u-a)*len(shared)*len(LINES)
        seq.append(cell)
    arrays={k:np.concatenate([r[k]for r in seq])for k in seq[0]}
    controls=arrays['counts'].sum((0,1))
    states=len(shared)*len(LINES)*(b-a)
    pos=arrays['change']
    require(pos[0]==0 and np.all(pos[1:]>pos[:-1]) and pos[-1]<states and
            np.sum(pos%len(shared)==0)==len(LINES)*(b-a),'decision runs')
    hit=arrays['line']
    loc=((arrays['u'].astype(np.int64)-a)*len(LINES)+hit)*len(shared)+arrays['state']
    require(np.all(loc[1:]>loc[:-1]) and np.all(loc>=0)and np.all(loc<states)and
       len(loc)==controls[FIELDS.index('spare_iso_omit')]and
       count_hits(arrays,states)==len(loc),'complete positions')
    where=np.searchsorted(pos,loc,side='right')-1
    bits=arrays['conditions'][where]
    require(np.all(bits&128)and np.array_equal((bits&256)>0,arrays['drop_fp']) and
       np.array_equal((bits&512)>0,arrays['drop_both']),'complete flag')
    proof=p.compress(path,arrays,verify)
    stats=dict(states=states,prior=len(prior),bytes=path.stat().st_size,steps=len(pos),
                **dict(zip(FIELDS,controls.tolist(),strict=True)))
    usage=load(receipt)['usage']if verify else dict(start=start,end=time.time(),cpu=time.process_time()-cpu)
    s.rs.fixed(receipt,dict(scope=signature,usage=usage,statistics=stats,archive=proof,
                native=digest_native.hexdigest(),witnesses=prior,refresh={d:t.calls for d,t in products.items()}),verify)
    return key,stats,hashfile(receipt),time.time()-start


def count_hits(arrays,states):
    n=np.diff(arrays['change'].astype(np.int64),append=states)
    return int(n[(arrays['conditions']&128)>0].sum())


def run(workers,verify):
    global GLOBAL
    from collections import Counter
    stamp=check()
    _,rec=h.pre.check()
    data=h.inputs()
    axes=h.axis_arrays(data)
    base=run_dir(TAG) if verify else allocate(TAG,[run_dir(UPSTREAM).name],stamp=stamp)
    directions=checked_csv(OUT/'directions.csv',h.labels(),verify)
    ax=p.compress(base/'axes.npz',axes,verify)
    jobs=traversal(axes)
    require(len(jobs)==len(set(jobs)) and set(jobs)==set(tasks(axes)),'exhaustive tiling')
    signature=dict(run=base.name,stamp=stamp,config=hashfile(base/'config.json'),axes=ax,
               directions=directions,datasets=load(run_dir(UPSTREAM)/'inputs.json')['datasets'],
               order=[name(*job)for job in jobs])
    s.rs.fixed(base/'inputs.json',signature,verify)
    GLOBAL=data,rec,base,verify,stamp
    stats=Counter()
    totals={}
    receipts={}
    start=time.time()
    print('starting',len(jobs),len(axes[CP]),{k:len(axes[k])for k in RISK},flush=True)
    try:
        with mp.get_context('fork').Pool(workers)as pool:
            for n,(key,x,sign,sec)in enumerate(pool.imap_unordered(run_piece,jobs),1):
                totals[key]=x
                receipts[key]=sign
                stats.update(x)
                if n<12 or n%5==0 or n==len(jobs):
                    print('tile',n,len(jobs),key,round(sec,2),round(time.time()-start,2),
                       {k:stats[k]for k in ('states','raw','spare_iso_omit','drop_fp','drop_both','prior','bytes')},flush=True)
    finally:
        GLOBAL=None
    expected=len(LINES)*sum(len(axes[k])for k in RISK)*len(axes[CP])
    require(stamp==check()and len(receipts)==len(jobs)and stats['states']==expected
       and stats['prior']==len(RISK)*len(h.g.REAL),'complete grid and prior overlap')
    summary=checked_csv(OUT/'tiles.csv',[dict(key=k,**totals[k])for k in sorted(totals)],verify)
    s.rs.fixed(base/'accepted.json',dict(run=base.name,stamp=stamp,inputs=hashfile(base/'inputs.json'),
          counts=dict(stats),receipts=receipts,summary=summary),verify)
    print('accepted',verify,stamp,dict(stats),flush=True)


def open_grid():
    stamp=check()
    base=run_dir(TAG)
    rec=load(base/'accepted.json')
    inputs=load(base/'inputs.json')
    require(rec['stamp']==stamp==inputs['stamp']and rec['run']==base.name==inputs['run']
        and rec['inputs']==hashfile(base/'inputs.json')and inputs['config']==hashfile(base/'config.json')
        and inputs['axes']==hashfile(base/'axes.npz') and
        set(rec['receipts'])==set(inputs['order']),'P34 accepted')
    with np.load(base/'axes.npz',allow_pickle=False)as f:
        axes={k:f[k]for k in f.files}
    require(inputs['order']==[name(*j)for j in traversal(axes)],'all grid tasks')
    return base,rec,axes


def read(grid,job,fields=None):
    base,rec,axes=grid
    k=name(*job)
    root=base/'surface'/k
    meta=root/'accepted.json'
    require(hashfile(meta)==rec['receipts'][k],'P34 receipt')
    mark=load(meta)
    require(mark['scope']==dict(z=job[0],a=job[1],b=job[2],stamp=rec['stamp'],
          states=len(axes[job[0]]),key=k)and mark['archive']==hashfile(root/'cells.npz'),'P34 block')
    with np.load(root/'cells.npz',allow_pickle=False)as f:
        return {v:f[v]for v in fields or f.files}


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('task',choices=('seal','run','check'))
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    h.install()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and 1<=args.workers<=32,'CPU only')
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'surface.lock').open('a')as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.task=='seal':
            spec=design()
            s.rs.fixed(LOCK,dict(design=spec,stamp=digest(spec)),args.verify)
            print('sealed',check(),flush=True)
        elif args.task=='check':
            print(check())
        else:
            run(args.workers,args.verify)
