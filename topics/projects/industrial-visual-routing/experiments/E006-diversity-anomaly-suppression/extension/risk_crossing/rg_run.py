"""P31 replayable, per-shard CPU sweep. Checks every native value during verification."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import multiprocessing as mp
import os
import shutil
import time
import unittest

import rg_data as t
import rg_probe as probe
import rg_compact as compact
from rg_data import (ROOT,R,HERE,LOCK,TAG,AUTH,REF,NAMES,SETTINGS,CHUNKS,ACTIONS,DS,OUT,LEVELS,
           PANEL,install,hashfile,digest,load,require,checked_csv,allocate,run_dir,p,s)
from authority import END

SOURCES=('PLAN.md','rg_data.py','rg_compact.py','rg_run.py','rg_probe.py','test_rg.py',
         '../risk_blend/rb_data.py','../risk_blend/rb_compact.py','../risk_panorama/rp_data.py',
         '../risk_panorama/rp_core.py','../risk_panorama/rp_summary.py','../concentration/cp_data.py',
         '../host_frontier/hf_inputs.py','../host_frontier/hf_core.py','../host_frontier/hf_omit.py',
         '../gate_limits/limit_scan.py','../gate_limits/switch_kernel.cpp','../gate_limits/switch_kernel.py',
         '../gate_precision/precision.py','../operations/control.py','../authority.py')
PARENTS=(t.rd.TAG,t.cd.TAG,t.PARENT)
CTX=None


def design():
    return dict(authorization=AUTH,files={f:hashfile(HERE/f)for f in SOURCES},
        parents={k:hashfile(run_dir(k)/'accepted.json')for k in PARENTS},
        alignment=hashfile(probe.BASE/'accepted.json'),witnesses=probe.PROFILE,
        axes=list(DS),reference=list(REF),phases=[list(x)for x in t.SPLITS],
        parameters=[list(x)for x in SETTINGS],directions=digest(t.labels()),batch=[list(x)for x in CHUNKS],
        panel=list(PANEL),counts=list(t.co.DESCRIPTION),ranks=list(t.co.RANKS),levels=list(LEVELS))


def check():
    info=load(LOCK)
    require(info['stamp']==digest(info['design']) and info['design']==design(),'P31 protocol')
    return info['stamp']


def seal():
    require(not LOCK.exists()and not(R/'control'/(TAG+'-id')).exists(),'new study')
    spec=design()
    data,_=t.support()
    probe.smoke(data)
    for i,(a,b)in [(0,(300,360)),(len(t.STEPS)-1,(480,540))]:
        view,axis,_=t.project(data,i)
        f,stats=t.block(view,a,b,True)
        reduced,_=compact.points(f,axis,view[0][2],b-a)
        compact.recover(reduced,a,b,axis)
        print('archive test',i,a,b,stats['raw'],stats['spare_iso_omit'],flush=True)
    require(spec==design(),'same evidence')
    s.rs.fixed(LOCK,dict(design=spec,stamp=digest(spec)),False)
    print('sealed',check(),flush=True)


def task(i):
    data,stamp,base,known,verify=CTX
    start=time.time()
    view,axis,spec=t.project(data,i)
    root=base/'signals'/NAMES[i]
    proof=p.compress(root/'axes.npz',axis,verify)
    prefix=dict(stamp=stamp,axis=proof,key=NAMES[i])
    pieces={}
    counts=Counter()
    for a,b in CHUNKS:
        require(time.time()<END and shutil.disk_usage(R).free>10*2**30,'availability')
        path=root/('%04d.npz'%a)
        mark=path.with_suffix('.json')
        scope=dict(**prefix,first=a,stop=b)
        if mark.exists()and not verify:
            old=load(mark)
            require(old['scope']==scope and old['sha256']==hashfile(path),'unchanged block')
            stats=old['stats']
        else:
            clock=time.time()
            cpu=time.process_time()
            f,stats0=t.block(view,a,b,True)
            if i in known and a<=known[i][0]<b:
                probe.confirm(known[i],axis,i,f,a)
            reduced,source=compact.points(f,axis,view[0][2],b-a)
            compact.recover(reduced,a,b,axis)
            stats=dict(zip(PANEL,reduced['counts'].sum(0).tolist(),strict=True))
            for k,v in stats0.items():
                if k in stats:
                    require(int(v)==stats[k],'statistics '+k)
            stats.update({k:int(stats0[k])for k in ('states','ties0','ties1','flips0','flips1')})
            sha=p.compress(path,reduced,verify)
            stats['bytes']=path.stat().st_size
            usage=load(mark)['usage']if verify else dict(start=clock,end=time.time(),cpu=time.process_time()-cpu)
            s.rs.fixed(mark,dict(scope=scope,hashes=source,sha256=sha,stats=stats,usage=usage),verify)
            del f,reduced
        pieces[str(a)]=hashfile(mark)
        counts.update(stats)
    require(counts['states']==spec['states'],'all states')
    dest=root/'accepted.json'
    s.rs.fixed(dest,dict(**prefix,spec=spec,pieces=pieces,stats=dict(counts)),verify)
    return i,spec,hashfile(dest),dict(counts),round(time.time()-start,2)


def order():
    prefix=[0,1,2,3,9,11,18,26,53,55]
    early=[SETTINGS.index((z,k,'absolute',v))for v in (*t.WITNESSES,.35,.45)
           for z in t.RISK for k in t.CODES]
    return list(dict.fromkeys((*prefix,*early,*range(len(NAMES)))))


def run(workers,verify):
    global CTX
    stamp=check()
    data,quant=t.support()
    tables={k:checked_csv(OUT/(k+'.csv'),rows,verify)for k,rows in
            [('directions',t.labels()),('quantiles',quant)]}
    base=run_dir(TAG)if verify else allocate(TAG,[run_dir(k).name for k in PARENTS],
                  stamp=stamp,signals=len(NAMES),directions=len(ACTIONS))
    s.rs.fixed(base/'inputs.json',dict(stamp=stamp,run=base.name,config=hashfile(base/'config.json'),
                    tables=tables,datasets=data[2]),verify)
    CTX=data,stamp,base,probe.expected(),verify
    totals=Counter()
    specs={}
    marks={}
    start=time.time()
    try:
        with mp.get_context('fork').Pool(workers)as pool:
            for j,(i,row,sha,stats,elapsed)in enumerate(pool.imap_unordered(task,order()),1):
                require(i not in specs and row['name']==NAMES[i],'index')
                specs[i]=row
                marks[NAMES[i]]=sha
                totals.update(stats)
                if j<=32 or j%5==0 or j==len(NAMES):
                    print('signal',j,len(NAMES),row['name'],elapsed,round(time.time()-start,1),
                        {k:totals[k]for k in ('states','raw','spare_iso_omit','drop_fp','drop_both','bytes')},flush=True)
    finally:
        CTX=None
    table=checked_csv(OUT/'signals.csv',[specs[i]for i in range(len(SETTINGS))],verify)
    require(len(marks)==len(NAMES) and totals['states']==sum(v['states']for v in specs.values())
           and stamp==check(),'complete P31')
    s.rs.fixed(base/'accepted.json',dict(run=base.name,stamp=stamp,inputs=hashfile(base/'inputs.json'),
                  table=table,signals=marks,stats=dict(totals)),verify)
    print('accepted',verify,stamp,dict(totals),flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('action',choices=['seal','check','run'])
    cli.add_argument('--workers',type=int,default=18)
    cli.add_argument('--verify',action='store_true')
    arg=cli.parse_args()
    install()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and 1<=arg.workers<=32,'cpu execution')
    suite=unittest.defaultTestLoader.loadTestsFromName('test_rg')
    require(unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful(),'P31 tests')
    ROOT.mkdir(exist_ok=True,parents=True)
    if arg.action=='check':
        print(check())
    else:
        with (ROOT/'run.lock').open('a')as fd:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if arg.action=='seal':
                seal()
            else:
                run(arg.workers,arg.verify)
