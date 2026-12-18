"""Paired results, spatial checks and offset diagnostics with separate comparison families."""
import argparse
import os
import time

import numpy as np

from analysis6 import checked_csv
from common6 import ALL, DS, csv_rows, digest, hashfile, load, put, require, run_dir
import routing as r
from replay_context import check, data, install, read_calibration, tag
from cache_maps import ORDERS, open_column
from policy_statistics import estimates, REPS, SEED
from paired_subset import paired


def planned():
    return dict(mechanism=list(r.NEGATIVES),
                offset=[p for a in r.PRIMARY for p in
                        ((a,'ONLY_'+a),('REM_'+a,'AP192'),(a,'REM_'+a))],
                primary=[(a,'AP192') for a in r.PRIMARY],
                experts=[(a,'AnomalyDINO672') for a in r.DET],
                visual=[(a,'VIS_16x6') for a in r.DET if a!='VIS_16x6'])


def coverage(ds,query,choices,offsets,scores,cal):
    """Use gold geometry strictly after scoring. Compare unrounded overlap mass."""
    lookup=np.full(len(ALL),-1)
    lookup[r.COLS]=r.ORDER_COLUMNS
    orders=open_column(ds,'test','order')
    arms=r.ACTIVE
    base=ALL.index('AP192')
    ix=np.array([r.ARM_IDS.index(a) for a in arms])
    cut=np.array([[cal.cuts[x['category']][a] for a in arms] for x in query])
    flag=scores[:,ix]>cut
    previous=scores[:,base]>[cal.cuts[x['category']]['AP192'] for x in query]
    micro=np.array([bool(s.get('micro')) for s in query])
    normal=np.array([not s['gold'] for s in query])
    change=flag[micro].astype(int)-previous[micro,None]
    before=[]
    after=[]
    k=[]
    total=[]
    for i in np.flatnonzero(micro):
        ids,w=query[i]['target']
        work=np.zeros(576,dtype=np.float64)
        work[ids]=w
        z=work[orders[i]]
        mass=z.sum(1)
        n=(z>0).sum(1)
        after.append(mass[lookup[choices[i]]])
        before.append(mass[lookup[base]])
        k.append(n[lookup[choices[i]]]==len(ids))
        total.append(np.sum(w,dtype=np.float64))
    area=np.array(after)
    denom=np.array(total)
    delta=area-np.array(before)[:,None]
    kept=np.array(k)
    for j,a in enumerate(arms):
        gain=change[:,j]>0
        loss=change[:,j]<0
        yield dict(dataset=ds,arm=a,n=len(query),non_anchor=int((choices[:,j]!=base).sum()),
                   micro=int(micro.sum()),mean_area=float((area[:,j]/denom).mean()),
                   hit=int((area[:,j]>0).sum()),all_cells=int(kept[:,j].sum()),
                   retained_but_missed=int((kept[:,j]&~flag[micro,j]).sum()),
                   micro_tp=int(flag[micro,j].sum()),micro_gain=int(gain.sum()),micro_loss=int(loss.sum()),
                   gain_more=int((gain&(delta[:,j]>0)).sum()),gain_less=int((gain&(delta[:,j]<0)).sum()),
                   loss_more=int((loss&(delta[:,j]>0)).sum()),loss_less=int((loss&(delta[:,j]<0)).sum()),
                   offset_normal=float(offsets[normal,j].mean()),offset_micro=float(offsets[micro,j].mean()),
                   offset_positive=float(offsets[~normal,j].mean()))


def path(ds):
    return r.RUN/'statistics'/ds


def read(ds,key):
    loc=path(ds)
    rec=load(loc/'accepted.json')
    where=loc/(key+'.csv')
    require(rec['stamp']==check() and rec['files'][key]['sha256']==hashfile(where),'context table identity')
    return list(csv_rows(where))


def run(ds,verify):
    install()
    start=time.time()
    cpu=time.process_time()
    stamp=check()
    cq,cs,_,_=data('cal',ds)
    tq,ts,choices,offsets=data('test',ds)
    where=run_dir(tag('cal',ds))/'cuts.json'
    require(hashfile(where)==load(run_dir(tag('test',ds))/'accepted.json')['cuts'],'threshold seal')
    cal=read_calibration(where)
    out=estimates(ds,r.ARM_IDS,cq,cs,tq,ts,cal,r.ADDED,r.ACTIVE,r.PRIMARY)
    out['planned']=paired(ds,r.ARM_IDS,cq,cs,tq,ts,cal,planned(),out['gaps'])
    out['coverage']=list(coverage(ds,tq,choices,offsets,ts,cal))
    actual={row['arm']:row for row in out['quality']}
    require(all(row['micro_tp']==actual[row['arm']]['micro_tp'] and
            row['micro_gain']-row['micro_loss']==actual[row['arm']]['AP192_gain']
            for row in out['coverage']),'mask linkage')
    destination=path(ds)
    files={name:checked_csv(destination/(name+'.csv'),rows,verify) for name,rows in out.items()}
    meta=dict(stamp=stamp,dataset=ds,files=files,seed=SEED,repetitions=REPS,
              parents={tag(p,ds):hashfile(run_dir(tag(p,ds))/'accepted.json') for p in ('cal','test')})
    receipt=destination/'accepted.json'
    if not verify and not receipt.exists():
        put(receipt,dict(**meta,start=start,end=time.time(),cpu_seconds=time.process_time()-cpu))
    require(all(load(receipt)[k]==v for k,v in meta.items()) and check()==stamp,'statistics drift')
    print('verified context',ds,digest(meta),time.time(),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset',choices=DS)
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--audit',action='store_true')
    args=ap.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    if args.audit:
        from cross_audit import audit
        install()
        ds=args.dataset
        audit(ds,r.ARM_IDS,*data('cal',ds)[:2],*data('test',ds)[:2],lambda k: read(ds,k))
    else:
        run(args.dataset,args.verify)
