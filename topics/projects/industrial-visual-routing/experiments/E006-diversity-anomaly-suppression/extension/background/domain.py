"""Exact ordering regions for the full real line of 12 A-background contrasts."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np

from analysis6 import checked_csv, keyed
from common6 import DS, allocate, csv_rows, digest, hashfile, load, require, run_dir
from verification.archived import install
from crossings import column, METRICS, segment, sweep, integer_rows

DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent/'map_shape'))
import assess_map as parent
from assess_map import m, rs
from cache_maps import open_column
from normal_support import reference
from policy_run import fixed

NAME='amplitude-line'
K=(1,3,6,12)
BANDS=(.005,.01,.02)
REF=rs.STANDARD
GAINS=tuple(sorted(set(m.GAIN)|{s*2.**j for j in range(-10,17) for s in (1,-1)}
             |{.125*i for i in range(-32,33)}))
OUT=DIR/'results'
INSTANCES={}
P9={}


def process(ds,phase,stamp):
    q,x=parent.study.data(phase,ds,stamp)
    refs=parent.study.cohort(ds,phase)[0]
    raw=open_column(ds,phase,'input')
    for cat in sorted(refs):
        idx=[i for i,t in enumerate(q) if t['category']==cat]
        norm=reference(ds,cat)
        n=len(norm)
        u=np.concatenate((norm,raw[idx,:4])).astype(np.float64)
        z=m.risk.normalized(u,n,(0,2))
        labels=np.array([bool(q[i]['gold']) for i in idx])
        micro=np.array([bool(q[i].get('micro')) for i in idx])
        require(phase=='test' or not np.any(labels),'wrong calibration labels')
        for layer,ix in m.LAYERS.items():
            field=z[:,ix].mean(1)[n:]
            background=field.mean(1)
            ordered=np.sort(field,axis=1)
            for k in K:
                tail=ordered[:,-k:].mean(1)
                for g in m.GAIN:
                    name=m.INDEX['tail',layer,k,g]
                    require(np.array_equal(tail-g*background,x[idx,m.ARMS.index(name)]),
                            f'parent score mismatch {name}')
                INSTANCES.setdefault((ds,layer,k),{}).setdefault(cat,{})[phase]=(tail,background,labels,micro)
    return len(q)


def groups(ds,layer,k):
    items=[]
    for cat,phases in INSTANCES[ds,layer,k].items():
        a,b,_,_=phases['cal']
        x,y,labels,flag=phases['test']
        pairs=integer_rows(np.r_[a,x],np.r_[b,y])
        cal=pairs[:len(a)]
        test=[(s,t,bool(p),bool(u)) for (s,t),p,u in zip(pairs[len(a):],labels,flag,strict=True)]
        items.append((cal,test))
    return items


def spans(use):
    ed=np.flatnonzero(np.diff(np.r_[False,use,False]))
    return list(zip(ed[::2].tolist(),(ed[1::2]-1).tolist(),strict=True))


def maxima(keys,state,label):
    idx=METRICS.index
    out=defaultdict(list)
    # Threshold crossing order and AUROC ties are exact. The tolerance concerns AP summation only.
    for metric in ('micro_tp','fp','tp','auroc','ap'):
        val=state[:,idx(metric)]
        minimum=val.min()
        maximum=val.max()
        out['envelope'].append(dict(**label,metric=metric,minimum=minimum,maximum=maximum,
            low_tail=val[0],high_tail=val[-1],finite_events=len(keys),
            on_knots=int(np.sum(np.abs(np.diff(val)[::2])>1.e-12)),
            inside=int(np.sum(np.abs(np.diff(val[::2]))>1.e-12))))
        if metric=='fp':
            continue
        for loss in ((0.,*BANDS) if metric in ('auroc','ap') else (0.,)):
            use=val>=maximum-loss-1.e-12
            ranges=spans(use)
            total=len(ranges)
            for j,(a,b) in enumerate(ranges):
                out['ranges'].append(dict(**label,metric=metric,loss=loss,best=maximum,index=j,regions=total,
                    min_fp=state[a:b+1,1].min(),max_fp=state[a:b+1,1].max(),**segment(keys,a,b)))
    ds=label['dataset']
    base=P9[ds][parent.EXPERT]
    cap=int(float(base['fp']))
    usable=state[:,1]<=cap
    strict=usable&(state[:,0]>float(base['micro_tp']))&(state[:,3]>=float(base['auroc'])-1.e-12)
    eligible=state[usable,0]
    limits=dict(**label,expert_fp=cap,eligible=int(usable.sum()),states=len(usable),
            expert_strict_states=int(strict.sum()),expert_strict_regions=len(spans(strict)),
            top_micro_under_cap=eligible.max() if len(eligible) else '',
            top_micro_strict=state[strict,0].max() if strict.any() else '')
    out['screen'].append(limits)
    return out


def worker(job):
    start,cpu=time.time(),time.process_time()
    ds,layer,k=job
    keys,y=sweep(groups(*job))
    require(np.isfinite(y).all() and (y[:,:3]>=0).all() and (y[:,3:]>=-1.e-12).all()
            and (y[:,3:]<=1.+1.e-12).all() and (y[:,0]<=y[:,2]).all(),'ranking metric bounds')
    label=dict(dataset=ds,field=layer,k=k)
    out=maxima(keys,y,label)
    worst=0.
    for v in GAINS:
        at=column(keys,v)
        values=y[at]
        a=m.INDEX['tail',layer,k,v] if v in m.GAIN else ''
        if a:
            old=P9[ds][a]
            diff=max(abs(x-float(old[field])) for x,field in zip(values,METRICS,strict=True))
            require(diff<1.e-11,f'grid mismatch {a} {diff}')
            worst=max(worst,diff)
        out['curve'].append(dict(**label,g=v,knot=at%2,parent=a,**dict(zip(METRICS,values,strict=True))))
    sha=hashlib.sha256()
    for n,d in keys:
        sha.update(f'{n}/{d}\n'.encode())
    sha.update(np.ascontiguousarray(y,dtype='<f8'))
    out['audit'].append(dict(**label,knots=len(keys),states=len(y),anchors=len(m.GAIN),
            observed=len(GAINS),maximum_error=worst,trajectory_sha256=sha.hexdigest()))
    print('checked',*job,len(keys),round(time.time()-start,3),'error',worst,flush=True)
    return dict(out),time.process_time()-cpu


def run(workers,verify,trial):
    start,cpu=time.time(),time.process_time()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and 1<=workers<=12,'CPU only')
    install()
    stamp=parent.study.check()
    names=[parent.NAME+d for d in DS]
    spec=dict(parent=stamp,study={n:hashfile(run_dir(n)/'report/accepted.json') for n in names},
            k=list(K),bands=list(BANDS),grid=list(GAINS),sources={k:hashfile(DIR/k) for k in (
            'crossings.py','domain.py','test_crossings.py','PLAN.md')},numpy=np.__version__)
    if not trial:
        ids=[run_dir(n).name for n in names]
        folder=run_dir(NAME) if verify else allocate(NAME,ids,spec=spec)
        cfg=load(folder/'config.json')
        require(cfg['scope']==dict(spec=spec) and cfg['parents']==ids,'run drift')
    n=0
    for ds in DS:
        P9[ds]=keyed(rs.read(parent.NAME+ds,'quality',stamp),'arm')
        for p in ('cal','test'):
            n+=process(ds,p,stamp)
    require(n==16399 and len(INSTANCES)==len(K)*len(m.LAYERS)*3,'image coverage')
    jobs=list(product(DS,m.LAYERS,K))
    if trial:
        jobs=[(d,'three',3) for d in DS]
    effort=0.
    tables=defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork')) as pool:
        for parts,used in pool.map(worker,jobs,chunksize=1):
            effort+=used
            for k,items in parts.items():
                tables[k].extend(items)
    require(stamp==parent.study.check() and all(hashfile(DIR/k)==v for k,v in spec['sources'].items())
            and len(tables['audit'])==len(jobs),'source changes')
    if not trial:
        files={k:checked_csv(OUT/(k+'.csv'),rows,verify) for k,rows in tables.items()}
        fixed(folder/'accepted.json',dict(design=digest(spec),name=folder.name,
                test_cal=n,paths=len(jobs),tables=files),verify)
        print('accepted',folder.name,files,flush=True)
    print('complete',len(jobs),'worker_cpu',effort,'cpu',time.process_time()-cpu,'wall',time.time()-start)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--trial',action='store_true')
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    run(a.workers,a.verify,a.trial)
