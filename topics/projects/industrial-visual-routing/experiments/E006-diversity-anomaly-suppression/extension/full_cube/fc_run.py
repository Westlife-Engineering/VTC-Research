"""P40. Signed full branch expansion with per-gate restart and deterministic verification."""
from argparse import ArgumentParser
from collections import Counter
import fcntl, json, os, time, shutil
import multiprocessing as mp
import numpy as np
import fc_scan as scan
import fc_panel
from fc_scan import (native,f,h,p,ev,DS,ARMS,REF,WIDTH,GATES,FIELDS,PREFIX,OUT,ROOT,LOCK,
                     key,HERE,require,hashfile,digest,run_dir,load,R)
from authority import AUTH,END,allocate

FILES=('PLAN.md','fc_panel.cpp','fc_panel.py','fc_inputs.py','fc_kernel.py','fc_kernel.cpp','fc_scan.py','fc_run.py',
       'test_fc_inputs.py','test_fc_kernel.py','test_fc_scan.py','test_fc_panel.py',
       '../threshold_surface/su_grid.py','../threshold_surface/su_run.py','../risk_crossing/rg_data.py',
       '../risk_crossing/rg_extract.py','../tri_everywhere/te_points.cpp',
       '../host_frontier/hf_inputs.py','../host_frontier/hf_omit.py','../gate_precision/precision.py',
       '../gate_limits/limit_screen.py','../gate_limits/resilience.py',
       '../authority.py','../operations/control.py','../../analysis6.py')
PARENTS=('host-frontier-'+h.hf.SIGNALS[0],h.TAG,h.g.TAG,
         *[stage+'-assessment-'+d for stage in ('site','coverage') for d in DS])
STATE=None


def design():
    spec=dict(source={k:hashfile(HERE/k)for k in FILES},parents={k:hashfile(run_dir(k)/'accepted.json')for k in PARENTS},
        protocol=f.protocol(),kernel=native.kernel()[1],panel=fc_panel.kernel()[1],authorization=AUTH,fields=FIELDS,controls=REF,
        readings=f.READINGS,axes=[key(i)for i in range(len(GATES))],score_columns=[*f.STATIC_COUNTS,*f.STATIC_RANK],
        batch=scan.TILE,spot=12,seed=619239,chunk=scan.CHECK,targets=WIDTH**3*len(GATES),
        prior=hashfile(h.pre.DEST/'accepted.json'),order=['low','concentrated','diffuse'])
    return json.loads(json.dumps(spec,allow_nan=False))


def check():
    rec=load(LOCK)
    require(rec['definition']==design()and digest(rec['definition'])==rec['stamp'],'P40 identity')
    return rec['stamp']


def order():
    # Interleave both definitions. Timing and early results never choose later axes.
    first=[37,126,53,102,13,86]
    others=[i+j for i in range(72) for j in (0,72)]
    return list(dict.fromkeys(first+others))


def arm_labels():
    return [dict(**{k:v for k,v in row.items()if k!='parameters'},
                 parameters=json.dumps(row['parameters'],ensure_ascii=False,sort_keys=True,allow_nan=False))
            for row in f.catalog()]


def file_for(root,index):
    return root/'gates'/('%03d'%index)


def task(index):
    data,ready,dest,verify,stamp=STATE
    start=time.time()
    t0=time.process_time()
    folder=file_for(dest,index)
    scope=dict(**key(index),stamp=stamp)
    path,marker=folder/'scores.npz',folder/'accepted.json'
    require(start<END and shutil.disk_usage(R).free>10*2**30,'P40 availability')
    if marker.exists()and not verify:
        prev=load(marker)
        require(prev['scope']==scope and prev['archive']==hashfile(path),'P40 existing partial')
        return index,prev['stats'],hashfile(marker),0.
    arrays,stats,proof=scan.evaluate(data,index,ready)
    sig=p.compress(path,arrays,verify)
    stats['bytes']=path.stat().st_size
    elapsed=load(marker)['usage'] if verify else dict(start=start,end=time.time(),cpu=time.process_time()-t0)
    h.s.rs.fixed(marker,dict(scope=scope,usage=elapsed,stats=stats,archive=sig,readouts=proof),verify)
    return index,stats,hashfile(marker),time.time()-start


def run(workers,verify):
    global STATE
    start=time.time()
    stamp=check()
    data=f.inputs()
    ready=scan.prepare(data)
    scan.controls()
    for axis in range(3):
        scan.earlier(axis,.36)
    jobs=order()
    require(len(jobs)==len(GATES) and sorted(jobs)==list(range(len(jobs))),'P40 task order')
    dest=run_dir(PREFIX) if verify else allocate(PREFIX,[run_dir(k).name for k in PARENTS],stamp=stamp)
    inventory=h.checked_csv(OUT/'endpoints.csv',arm_labels(),verify)
    pre=dict(run=dest.name,config=hashfile(dest/'config.json'),stamp=stamp,order=jobs,
             inventory=inventory,active=WIDTH,gate_count=len(GATES))
    h.s.rs.fixed(dest/'inputs.json',pre,verify)
    totals=Counter(); rows={}; entries={}; error=0.
    STATE=data,ready,dest,verify,stamp
    print('starting',len(jobs),workers,stamp,flush=True)
    try:
        with mp.get_context('fork').Pool(workers)as group:
            for step,(idx,row,token,seconds)in enumerate(group.imap_unordered(task,jobs),1):
                rows[idx]=row;entries[str(idx)]=token
                error=max(error,row['delta'])
                totals.update({k:v for k,v in row.items()if k!='delta'})
                print('gate',step,len(jobs),idx,round(seconds,2),round(time.time()-start,2),
                       {k:totals[k]for k in ('states','raw','spare_iso_omit','drop_fp','drop_both','prior','bytes')},flush=True)
    finally:
        STATE=None
    require(check()==stamp and len(rows)==len(GATES) and totals['prior']==72*(8+540)and
            totals['states']==len(GATES)*WIDTH**3 and totals['diagonal']==len(GATES)*WIDTH,'P40 coverage')
    table=h.checked_csv(OUT/'gates.csv',[dict(**key(i),**rows[i])for i in range(len(jobs))],verify)
    rec=dict(stamp=stamp,run=dest.name,inputs=hashfile(dest/'inputs.json'),summary=table,receipts=entries,
             stats=dict(totals),delta=error)
    h.s.rs.fixed(dest/'accepted.json',rec,verify)
    print('accepted',verify,stamp,rec['stats'],error,flush=True)


def open_grid():
    stamp=check()
    base=run_dir(PREFIX)
    rec=load(base/'accepted.json')
    config=load(base/'inputs.json')
    require(rec['stamp']==stamp==config['stamp']and base.name==rec['run']==config['run']and
       rec['inputs']==hashfile(base/'inputs.json')and config['config']==hashfile(base/'config.json')
       and config['order']==order()and set(rec['receipts'])==set(map(str,order()))and
       hashfile(OUT/'gates.csv')==rec['summary']['sha256']and
       hashfile(OUT/'endpoints.csv')==config['inventory']['sha256'],'P40 outputs')
    return base,rec


def read(grid,index,fields=None):
    base,rec=grid
    folder=file_for(base,index)
    path,marker=folder/'scores.npz',folder/'accepted.json'
    require(hashfile(marker)==rec['receipts'][str(index)],'P40 receipt')
    mark=load(marker)
    require(mark['scope']==dict(**key(index),stamp=rec['stamp'])and mark['archive']==hashfile(path),'P40 tile')
    with np.load(path,allow_pickle=False)as z:
        return {k:z[k]for k in fields or z.files}


if __name__=='__main__':
    pars=ArgumentParser()
    pars.add_argument('action',choices=('seal','check','run','definition'))
    pars.add_argument('--verify',action='store_true')
    pars.add_argument('--workers',type=int,default=12)
    args=pars.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 1<=args.workers<=28,'P40 resources')
    h.install()
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/'census.lock').open('a')as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action=='seal':
            rec=design()
            h.s.rs.fixed(LOCK,dict(definition=rec,stamp=digest(rec)),args.verify)
            print('sealed',check(),flush=True)
        elif args.action=='check':
            print(check(),flush=True)
        elif args.action=='definition':
            print('definition',digest(design()),len(arm_labels()))
        else:
            run(args.workers,args.verify)
