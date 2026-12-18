"""P28. Seal and restart individual conditional sweeps. Use only the P26 signed readouts."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import multiprocessing as mp
import shutil
import time
import unittest
import numpy as np
import cp_probe
import cp_core as cc
import cp_data as cd
from cp_data import (DS,V,M,K,R,p,s,ev,prev,hf,co,pr,hc,study,require,install,keyset,hashfile,
    load,digest,checked_csv,csv_rows,TOL,REF,scan,run_dir,allocate,AUTH,END,rd,parent,cm,
    GATES,NAMES,CHUNKS,BATCH,LOCK,OUT,HERE,ROOT,TAG,FIRST,DIRECTIONS,PAIRS)
FILES=('PLAN.md','cp_maps.py','test_cp_maps.py','cp_data.py','cp_core.py','cp_probe.py',
       'test_cp_core.py','cp_run.py','../risk_panorama/rp_summary.py','../risk_panorama/rp_sample.py',
       '../risk_panorama/rp_results.py','../risk_panorama/rp_probe.py','../risk_panorama/REPLAY.md',
       '../operations/control.py','../authority.py')
TOTAL=7728519708
JOBS=tuple((i,j)for j in (14,*[r for r in range(48)if r!=14]) for i in range(len(NAMES)))
CACHE=None


def name(i,j):
    return NAMES[i]+'-'+cm.NAMES[j]


def parents():
    return [*rd.parents(),rd.TAG,*('panorama-first-raw-'+d for d in DS)]


def design():
    return dict(authorization=AUTH,prior=parent.check(),risk_input=hashfile(run_dir(rd.TAG)/'inputs.json'),
      sources={k:hashfile(HERE/k)for k in FILES},first=hashfile(FIRST),
      membership=digest(cd.roster()),triggers=cd.drivers(),fields=cd.concentration(),
      totals=TOTAL,blocks=BATCH,columns=list(co.DESCRIPTION),ranks=list(co.RANKS),
      diagnostics=list(co.FILTERS),panel=list(cc.PANEL),controls=list(REF),
      parents={k:hashfile(run_dir(k)/'accepted.json') for k in parents()},
      libraries=list(DS),sides=list(cc.DIRECTION))


def check():
    rec=load(LOCK)
    require(rec['stamp']==digest(rec['design'])==digest(design()),'P28 signature')
    return rec['stamp']


def tests():
    suite=unittest.defaultTestLoader.loadTestsFromNames(['test_cp_maps','test_cp_core'])
    r=unittest.TextTestRunner(verbosity=1).run(suite)
    require(r.testsRun==11 and r.wasSuccessful() and not r.skipped,'tests')


def inventory(x):
    records=[]
    for i,j in sorted(JOBS):
        z,axes,_,_=cd.grid(x,i,j)
        records.append(dict(key=name(i,j),gate=NAMES[i],code=cm.NAMES[j],axis=len(z),
            **{d:len(axes[d])for d in DS},states=len(z)*2*len(PAIRS)))
    require(sum(r['states']for r in records)==TOTAL and len(records)==624,'every threshold')
    return records


def seal(mode):
    before=design()
    x=cp_probe.data()
    cp_probe.spot(x)
    rows=inventory(x[4])
    print('axes',len(rows),sum(t['states']for t in rows),flush=True)
    if mode=='seal':
        require(not LOCK.exists()and not(R/'control'/(TAG+'-id')).exists()and before==design(),
                'new run and unchanged scientific scope')
        s.rs.fixed(LOCK,dict(design=before,stamp=digest(before)),False)
        print('P28 seal',check(),flush=True)


def prepare(stamp,verify):
    data=cp_probe.data()
    original,fixed,ref,exact,x,info,norm,_=data
    base=run_dir(TAG)if verify else allocate(TAG,[run_dir(k).name for k in parents()],
            stamp=stamp,selectors=len(cm.NAMES),triggers=len(GATES),directed=len(PAIRS),states=TOTAL)
    axes=inventory(x)
    tables={k:checked_csv(OUT/(k+'.csv'),v,verify)for k,v in
        (('signals',cd.concentration()),('gates',cd.drivers()),('directions',cd.roster()),
         ('inventory',axes),('sources',info))}
    values={f'{a}-{d}-{k}':arr for (a,d),m in x.items()for k,arr in m.items()}
    values.update({d+'-'+cat+'-support':v for (d,cat),v in norm.items()})
    key=p.compress(base/'inputs.npz',values,verify)
    meta=dict(run=base.name,stamp=stamp,tables=tables,indicators=key,
         config=hashfile(base/'config.json'),order={ph+'-'+d:keyset(cd.cohort(d,ph)[1])for ph,d in x})
    s.rs.fixed(base/'inputs.json',meta,verify)
    witnesses={k:[] for k in NAMES}
    for i,rec in enumerate(data[-1][0]):
        witnesses[NAMES[i]].append((DIRECTIONS.index(int(rec['index'])),rec['case']))
    return data,base,stamp,verify,{r['key']:r['states']for r in axes},witnesses


def check_block(f,a,b,raw,known,i):
    for column,key in known[NAMES[i]]:
        if not a<=column<b:
            continue
        k=column-a
        _,names,values=raw
        for d in DS:
            q=values[d]['quality'][names[d].index(key)]
            v=np.r_[f[d+'_counts'][k,0],f[d+'_rank'][k,0]]
            require(np.allclose(v,q,rtol=0,atol=TOL),'fixed P27 witness')
        rows=(f['line']==k)&(f['state']==0)
        require(rows.sum()==1 and f['diagnoses'][rows,-1].all(),'P27 complete endpoint')


def solve(job):
    i,j=job
    data,base,stamp,verify,expected,known=CACHE
    original,fixed,ref,exact,x,_,_,prior=data
    key=name(i,j)
    root=base/'cells'/key
    view=cc.design(original,x,i)
    grid=cd.grid(x,i,j)
    z,native,_,_=grid
    axes=p.compress(root/'axes.npz',dict(joint=z,**native),verify)
    hashes={}
    total=Counter()
    for u,(a,b)in enumerate(CHUNKS):
        path=root/f'{a:04d}.npz'
        receipt=path.with_suffix('.json')
        spot=(u==(i*17+j)%len(CHUNKS))
        scope=dict(key=key,first=a,stop=b,stamp=stamp,axes=axes,spot=spot)
        if not verify and receipt.exists():
            rec=load(receipt)
            require(rec['scope']==scope and hashfile(path)==rec['sha256']and
                    rec['bytes']==path.stat().st_size,'recovery signature')
        else:
            require(shutil.disk_usage(R).free>10*2**30 and time.time()<END,'disk or end')
            start=time.time()
            cpu=time.process_time()
            f,stats=cc.block(view,grid,ref,fixed,exact,a,b,spot)
            check_block(f,a,b,prior,known,i)
            proof=p.compress(path,f,verify)
            del f
            timing=load(receipt)['timing']if receipt.exists()else dict(
                 start=start,stop=time.time(),cpu=time.process_time()-cpu)
            rec=s.rs.fixed(receipt,dict(scope=scope,sha256=proof,bytes=path.stat().st_size,
                         stats=stats,timing=timing),verify)
        total.update(rec['stats'])
        total['bytes']+=rec['bytes']
        hashes[str(a)]=hashfile(receipt)
    require(total['states']==expected[key] and len(hashes)==len(CHUNKS),'all directions '+key)
    s.rs.fixed(root/'accepted.json',dict(key=key,stamp=stamp,axis=axes,pieces=hashes,stats=dict(total)),verify)
    return key,hashfile(root/'accepted.json'),dict(total)


def run(workers,verify):
    global CACHE
    stamp=check()
    CACHE=prepare(stamp,verify)
    start=time.time()
    keys={}
    tally=Counter()
    with mp.get_context('fork').Pool(workers)as pool:
        for n,(key,h,out)in enumerate(pool.imap_unordered(solve,JOBS,chunksize=1),1):
            require(key not in keys,'duplicate')
            keys[key]=h
            tally.update(out)
            print(n,len(JOBS),key,round(time.time()-start,1),dict(tally),flush=True)
    root=CACHE[1]
    require(len(keys)==len(JOBS) and tally['states']==TOTAL and stamp==check(),'P28 all')
    s.rs.fixed(root/'accepted.json',dict(run=root.name,stamp=stamp,inputs=hashfile(root/'inputs.json'),
        grid=keys,stats=dict(tally)),verify)
    print('accepted P28',verify,stamp,dict(tally),flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('action',choices=('check','test','smoke','seal','run'))
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--workers',type=int,default=14)
    a=ap.parse_args()
    install()
    tests()
    if a.action=='check':
        print(check(),flush=True)
    elif a.action!='test':
        ROOT.mkdir(parents=True,exist_ok=True)
        with (ROOT/'current.lock').open('a')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if a.action=='run':
                run(a.workers,a.verify)
            else:
                seal(a.action)
