"""Independent slices of one matched, paired bootstrap on 9,087 columns."""
import argparse
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from common6 import DS, allocate, digest, hashfile, load, put, require, run_dir
import grid as g
from prepare import LOCK, check, fixed, get, install, stable_array, tag
from statistics6 import _prepare, read_calibration
from stats_bootstrap6 import REPS, SEED, product_estimates, aggregate

METRICS=('micro_tp','fp','tp','auroc','ap','micro_at_05')
RAW=('micro_tp','fp','tp','micro_tp_at_05','tp_at_05','auroc','ap','micro','normal','positive')
WIDTH=288
BATCHES=tuple((i,min(i+WIDTH,len(g.ARMS))) for i in range(0,len(g.ARMS),WIDTH))
DATA=None


def name(ds):
    return 'conditional-stat-'+ds


def sources(ds,stamp):
    cuts=run_dir(tag('cal',ds))/'cuts.json'
    lookup={tag(p,ds):hashfile(run_dir(tag(p,ds))/'accepted.json') for p in ('cal','test')}
    require(hashfile(cuts)==load(run_dir(tag('test',ds))/'accepted.json')['cuts'],'cut signature')
    return dict(dataset=ds,experiment=stamp,receipts=lookup,manifest=hashfile(LOCK),
                cuts=hashfile(cuts),width=WIDTH,metrics=list(METRICS),raw=list(RAW),seed=SEED,reps=REPS)


def evaluate(cal,test,cuts,begin,end,reps=REPS):
    """Same group draws, order statistics and tie handling for every slice."""
    require(cal.arm_ids==test.arm_ids and set(cal.products)==set(test.products)
            and not (test.ids&cal.ids or test.groups&cal.groups),'splits')
    arms=cal.arm_ids[begin:end]
    outputs=[]
    observed=[]
    gen=map(np.random.default_rng,np.random.SeedSequence(SEED).spawn(2))
    rc,rt=gen
    for cat,ti in test.products.items():
        ci=cal.products[cat]
        threshold=np.asarray([cuts[cat][a] for a in arms])
        obj=product_estimates(cal.scores[ci,begin:end],test.scores[ti,begin:end],test.labels[ti],
              [cal.samples[j]['group_id'] for j in ci],[test.samples[j]['group_id'] for j in ti],
              threshold,reps,rc,rt)
        outputs.append(obj)
        observed.append(np.vstack((obj.counts[0].T,obj.auroc[0],obj.ap[0],
                                   np.repeat(obj.totals[0,:,None],len(arms),axis=1))))
    vals=aggregate(outputs)
    combined=np.stack([vals[k] for k in METRICS])
    raw=np.stack(observed)
    require(raw.shape==(len(outputs),len(RAW),end-begin) and combined.shape==
            (len(METRICS),reps+1,end-begin) and np.isfinite(combined).all()
            and np.isfinite(raw).all(),'missing observed or bootstrap values')
    return combined,raw


def one(batch):
    cal,test,cuts,folder,stamp,verify=DATA
    begin,end=batch
    out=folder/'tiles'/str(begin)
    path=out/'accepted.json'
    base=dict(stamp=stamp,start_column=begin,end_column=end,labels=digest(list(g.ARMS[begin:end])))
    if not verify and path.is_file():
        load_tile(folder,batch,stamp)
        print('retained',folder.name,begin,flush=True)
        return
    start=time.time()
    cpu=time.process_time()
    draws,raw=evaluate(cal,test,cuts,begin,end)
    hashes={k:stable_array(out/(k+'.npy'),v,verify) for k,v in (('draws',draws),('products',raw))}
    info=dict(**base,files=hashes)
    if not verify and not path.is_file():
        put(path,dict(**info,begin=start,end=time.time(),cpu_seconds=time.process_time()-cpu))
    require(all(load(path)[k]==v for k,v in info.items()),'conditional batch mismatch')
    print('tile',folder.name,begin,end,round(time.time()-start,2),time.time(),flush=True)


def load_tile(folder,batch,stamp):
    begin,end=batch
    out=folder/'tiles'/str(begin)
    info=load(out/'accepted.json')
    require((info['start_column'],info['end_column'])==batch and info['stamp']==stamp and
            info['labels']==digest(list(g.ARMS[begin:end])) and set(info['files'])=={'draws','products'}
            and all(hashfile(out/(k+'.npy'))==h for k,h in info['files'].items()),'invalid tile')
    return tuple(np.load(out/(k+'.npy'),allow_pickle=False,mmap_mode='r') for k in ('draws','products'))


def matrix(ds,stamp):
    folder=run_dir(name(ds))
    info=load(folder/'accepted.json')
    require(info['spec']==sources(ds,stamp) and all(
        info['receipts'][str(b)]==hashfile(folder/'tiles'/str(b)/'accepted.json') for b,_ in BATCHES),
        'conditional statistics signature')
    raws=[load_tile(folder,batch,stamp) for batch in BATCHES]
    data=np.concatenate([v[0] for v in raws],axis=2)
    products=np.concatenate([v[1] for v in raws],axis=2)
    return dict(zip(METRICS,data,strict=True)),dict(zip(RAW,products.swapaxes(0,1),strict=True)),info['categories']


def run(ds,workers,verify):
    global DATA
    install()
    stamp=check()
    meta=sources(ds,stamp)
    folder=run_dir(name(ds)) if verify else allocate(name(ds),
           [run_dir(t).name for t in meta['receipts']],**meta)
    require(load(folder/'config.json')['scope']==meta and 1<=workers<=24,'config')
    cal=_prepare(ds,'cal',*get('cal',ds,stamp),g.ARMS,None)
    test=_prepare(ds,'test',*get('test',ds,stamp),g.ARMS,None)
    cuts=read_calibration(run_dir(tag('cal',ds))/'cuts.json')
    require(cuts.arm_ids==g.ARMS and cuts.input_sha256==cal.sha256,'conditional calibration data')
    cal.scores.flags.writeable=False
    test.scores.flags.writeable=False
    DATA=cal,test,cuts.cuts,folder,stamp,verify
    print('resampling',ds,len(BATCHES),len(g.ARMS),workers,time.time(),flush=True)
    if workers>1:
        # CPU only, data inherited read-only. Each process has independent
        # generators with the same seeds and consumes every category in order.
        with mp.get_context('fork').Pool(workers) as pool:
            pool.map(one,BATCHES,chunksize=1)
    else:
        for batch in BATCHES:
            one(batch)
    DATA=None
    receipts={str(b):hashfile(folder/'tiles'/str(b)/'accepted.json') for b,_ in BATCHES}
    info=dict(spec=meta,run=folder.name,receipts=receipts,categories=list(test.products),
              columns=len(g.ARMS),slices=len(BATCHES),order=digest(list(g.ARMS)))
    require(check()==stamp,'source changes during resampling')
    rec=fixed(folder/'accepted.json',info,verify)
    print('verified conditional statistics',ds,folder.name,rec['sealed'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset',choices=DS)
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    run(args.dataset,args.workers,args.verify)
