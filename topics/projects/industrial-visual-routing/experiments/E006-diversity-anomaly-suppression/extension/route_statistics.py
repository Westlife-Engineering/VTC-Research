"""Shared, source-bound column blocks and metrics for large matched routing studies."""
from pathlib import Path
import multiprocessing as mp
import os
import sys
import time

import numpy as np
from analysis6 import checked_csv
from common6 import (ALL, HERE, allocate, csv_rows, digest, hashfile, load, put,
                     require, run_dir)
from statistics6 import _prepare, calibrate
from stats_bootstrap6 import SEED, REPS, intervals
from paired_subset import bands

DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR/'conditional'))
from resample import METRICS, RAW, evaluate
from normal_support import stable_array
from policy_run import fixed

DATA=None
CHUNK=192
STANDARD=('AP192','AN','ST','D','V','AN16','D1_neighbors_10','AnomalyDINO672','PatchCore224')


def pieces(n,size=CHUNK):
    return tuple((i,min(i+size,n)) for i in range(0,n,size))


def load_part(where,key,verify):
    rec=load(where/'accepted.json')
    require(rec['key']==key and all(hashfile(where/(k+'.npy'))==v for k,v in rec['arrays'].items()),
            'draws do not match accepted batch')
    if verify:
        return tuple(np.load(where/(k+'.npy'),mmap_mode='r',allow_pickle=False)
                     for k in ('draws','summary'))


def estimate(bounds):
    a,b=bounds
    cal,test,cuts,folder,version,verify=DATA
    path=folder/'batches'/f'{a:05}'
    key=digest([version,a,b,*cal.arm_ids[a:b]])
    if (path/'accepted.json').exists() and not verify:
        load_part(path,key,False)
        return
    start,cpu=time.time(),time.process_time()
    large,small=evaluate(cal,test,cuts,a,b)
    arr={k:stable_array(path/(k+'.npy'),v,verify) for k,v in (('draws',large),('summary',small))}
    if not (path/'accepted.json').exists() and not verify:
        put(path/'accepted.json',dict(key=key,arrays=arr,start=start,end=time.time(),
                cpu=time.process_time()-cpu,shape=list(large.shape)))
    require(load(path/'accepted.json')['arrays']==arr,'bootstrap variation')
    load_part(path,key,False)
    print('block',folder.name,a,b,'wall',round(time.time()-start,3),
          'cpu',round(time.process_time()-cpu,3),flush=True)


def versioned(ds,arms,stamp,inputs):
    return dict(dataset=ds,arms=list(arms),stamp=stamp,parents={
                k:hashfile(run_dir(k)/'accepted.json') for k in inputs},
                seed=SEED,repetitions=REPS,block=CHUNK,hash=hashfile(__file__))


def bootstrap(name,ds,arms,caldata,testdata,calibration,stamp,inputs,workers,verify):
    global DATA
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and 1<=workers<=24 and DATA is None,
            'CPU workers')
    config=versioned(ds,arms,stamp,inputs)
    folder=run_dir(name) if verify else allocate(name,[run_dir(k).name for k in inputs],**config)
    require(load(folder/'config.json')['scope']==config,'wrong source config')
    cal=_prepare(ds,'cal',*caldata,arms,None)
    test=_prepare(ds,'test',*testdata,arms,None)
    require(calibration.arm_ids==tuple(arms) and calibrate(ds,*caldata,arm_ids=arms)==calibration,
            'calibration differs')
    cal.scores.flags.writeable=False
    test.scores.flags.writeable=False
    slices=pieces(len(arms))
    start=time.time()
    DATA=cal,test,calibration.cuts,folder,digest(config),verify
    print('bootstrapping',name,len(arms),len(slices),workers,start,flush=True)
    try:
        if workers==1:
            for pair in slices:
                estimate(pair)
        else:
            with mp.get_context('fork').Pool(workers) as pool:
                pool.map(estimate,slices,chunksize=1)
    finally:
        DATA=None
    info=dict(config=config,run=folder.name,categories=list(test.products),
              inputs=cal.sha256,outputs=test.sha256,thresholds=calibration.digest,
              batches={str(i):hashfile(folder/'batches'/f'{i:05}'/'accepted.json') for i,_ in slices})
    require(versioned(ds,arms,stamp,inputs)==config,'changed receipts')
    fixed(folder/'accepted.json',info,verify)
    print('verified draws',name,digest(info),time.time()-start,flush=True)


def read_draws(name,ds,arms,stamp,inputs):
    config=versioned(ds,arms,stamp,inputs)
    folder=run_dir(name)
    rec=load(folder/'accepted.json')
    require(rec['config']==config and rec['run']==folder.name,'wrong draws')
    arrays=[]
    version=digest(config)
    for a,b in pieces(len(arms)):
        path=folder/'batches'/f'{a:05}'
        require(hashfile(path/'accepted.json')==rec['batches'][str(a)],'batch rebind')
        arrays.append(load_part(path,digest([version,a,b,*arms[a:b]]),True))
    v,s=(np.concatenate(group,axis=2) for group in zip(*arrays,strict=True))
    require(v.shape==(len(METRICS),REPS+1,len(arms)) and
            s.shape==(len(rec['categories']),len(RAW),len(arms)),'bad matrix')
    return dict(zip(METRICS,v,strict=True)),dict(zip(RAW,s.swapaxes(0,1),strict=True)),rec['categories']


def strict(micro,fp,auroc,j):
    return (micro>micro[j])&(fp<=fp[j])&(auroc>=auroc[j]-4*np.finfo(float).eps)


def alarms(test,scores,arms,cuts):
    masks=np.zeros_like(scores,dtype=bool)
    cats=np.asarray([r['category'] for r in test])
    for k in set(cats):
        use=cats==k
        masks[use]=scores[use]>np.array([cuts[k][a] for a in arms])
    return masks


def tables(ds,arms,q,x,cal,est,product,categories,targets=STANDARD):
    base=arms.index('AP192')
    point={k:z[0] for k,z in est.items()}
    micro=np.array([bool(s.get('micro')) for s in q])
    normal=np.array([not s['gold'] for s in q])
    texture=np.array([s.get('texture')=='high' for s in q])&normal
    cats=np.array([s['category'] for s in q])
    require(categories==sorted(set(cats)) and len(arms)==x.shape[1] and len(q)==len(x),'order')
    flags=alarms(q,x,arms,cal.cuts)
    local=[]
    shift=np.zeros((2,2,len(arms)),dtype=np.int64)
    for i,k in enumerate(categories):
        ix=cats==k
        threshold=np.asarray([cal.cuts[k][a] for a in arms])
        for j,epsilon in enumerate((-1.e-6,1.e-6)):
            pred=x[ix]>threshold+epsilon
            shift[j,0]+=pred[micro[ix]].sum(0)
            shift[j,1]+=pred[normal[ix]].sum(0)
        local.extend(dict(dataset=ds,category=k,arm=a,
            **{field:float(p[i,j]) for field,p in product.items()}) for j,a in enumerate(arms))
    extra={}
    for label,ref in (('micro_tp',micro),('fp',normal),('tp',~normal)):
        z=flags[ref]
        require(np.array_equal(z.sum(0),point[label]) and
                np.array_equal(product[label].sum(0),point[label]),'alarm mismatch')
        extra[label+'_plus']=(z&~z[:,[base]]).sum(0)
        extra[label+'_minus']=(~z&z[:,[base]]).sum(0)
    m,f,u=point['micro_tp'],point['fp'],point['auroc']
    for target in targets:
        j=arms.index(target)
        extra[target+'_strict']=strict(m,f,u,j)
        extra[target+'_passes']=(m>m[j])&(f<=f[j]+9)&(u>=u[j]-.005-4*np.finfo(float).eps)
    margins=[shift[0],(m,f),shift[1]]
    count=sum(strict(m1,f1,u,base).astype(np.int32) for m1,f1 in margins)
    cross=sum(((m1>m2[base])&(f1<=f2[base])&(u>=u[base]-4*np.finfo(float).eps)).astype(np.int32)
              for m1,f1 in margins for m2,f2 in margins)
    extra.update(high_texture_fp=flags[texture].sum(0),micro_lower=shift[0,0],micro_upper=shift[1,0],
                 fp_lower=shift[0,1],fp_upper=shift[1,1],same_epsilon=count,cross_epsilon=cross)
    if len(categories)>1:
        omits=[]
        for i,_ in enumerate(categories):
            part=np.delete(product['auroc'],i,axis=0).mean(0)
            omits.append(strict(m-product['micro_tp'][i],f-product['fp'][i],part,base))
        extra['omitted_strict']=np.sum(omits,axis=0)
    quality=[dict(dataset=ds,category='ALL',arm=a,normal=int(normal.sum()),positive=int((~normal).sum()),
         micro=int(micro.sum()),micro_tp_at_05=float(point['micro_at_05'][j]*micro.sum()),
         **{k:float(v[j]) for k,v in point.items()},**{k:int(v[j]) for k,v in extra.items()})
         for j,a in enumerate(arms)]
    return dict(quality=quality,by_product=local,thresholds=list(cal.rows))


def parent_check(ds,quality):
    source={v['arm']:v for v in csv_rows(HERE/'results/quality.csv') if v['dataset']==ds}
    new={v['arm']:v for v in quality}
    require(set(source)==set(ALL) and all(
        abs(float(source[a][k])-new[a][k])<1.e-12 for a in ALL
        for k in (*METRICS,'high_texture_fp','micro_tp_at_05')),'parent metric drift')


def comparisons(ds,arms,est,families):
    for family,pairs in families.items():
        yield from bands(ds,arms,est,pairs,family)


def higher_order(ds,arms,est,terms,family,metrics=METRICS):
    """One row per prespecified linear contrast and metric, paired across every draw."""
    lookup={a:i for i,a in enumerate(arms)}
    for k in metrics:
        x=est[k]
        coef=np.stack([sum(w*x[:,lookup[a]] for a,w in parts) for _,parts in terms],axis=1)
        p=coef[0]
        lo,hi,n=intervals(coef)
        rad=np.quantile(np.abs(coef[1:]-p).max(1),.95,method='linear')
        for j,(tag,_) in enumerate(terms):
            yield dict(dataset=ds,group=family,contrast=tag,metric=k,delta=p[j],low=lo[j],high=hi[j],
                    valid=int(n[j]),radius=rad,joint_low=p[j]-rad,joint_high=p[j]+rad,family=len(terms))


def save(name,tables,stamp,verify):
    folder=run_dir(name)
    dest=folder/'report'
    files={k:checked_csv(dest/(k+'.csv'),v,verify) for k,v in tables.items()}
    fixed(dest/'accepted.json',dict(stamp=stamp,source=hashfile(folder/'accepted.json'),files=files),verify)


def read(name,key,stamp):
    folder=run_dir(name)
    where=folder/'report'/(key+'.csv')
    rec=load(where.parent/'accepted.json')
    require(rec['stamp']==stamp and rec['source']==hashfile(folder/'accepted.json') and
            rec['files'][key]['sha256']==hashfile(where),'published analysis changed')
    return csv_rows(where)
