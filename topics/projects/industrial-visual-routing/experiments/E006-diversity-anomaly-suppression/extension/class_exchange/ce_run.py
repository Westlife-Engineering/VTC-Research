"""P28e. Recover every archived exchange, then condition on the assigned label mixture."""
from argparse import ArgumentParser
from pathlib import Path
import fcntl
import multiprocessing as mp
import os
import sys
import time

import numpy as np

import ce_pairs as match
from ce_pairs import DOSES,STRATEGIES,RULES
import tx_run as tx
from tx_run import it,mt,load,require,hashfile,install,replay,DS,K,RANK,DRAWS,SEED,TOL,TRAITS
from common6 import digest

HERE=Path(__file__).resolve().parent
BASE=tx.BASE.parent/'class_exchange'
DEST=BASE/'assignments'
OUT=HERE/'results'
SIGNED='ba1d6cbe610297265dd847fbc068d535e9f61a1416a946d4fec955dd2fb6ac08'
BIND=('PLAN.md','ce_run.py','ce_pairs.py','test_ce_pairs.py','../tail_exchange/tx_run.py',
      '../tail_exchange/tx_pairs.py','../tail_reassignment/ta_interval.py','../transmission/thresholds.py',
      '../operations/control.py')
SCORES=('auc','ap','rounded_auc','rounded_ap')
COL=[TRAITS.index(k)for k in SCORES]
REFERENCE=('G','W')
PHASE='test'
FIELDS=('distance','changed','choices','same')
TASKS=None


def inputs():
    rec=load(tx.DEST/'accepted.json')
    libs,rows,config,files=tx.input_data()
    require(hashfile(tx.DEST/'accepted.json')==SIGNED and rec['protocol']==hashfile(tx.DEST/'protocol.json'),
           'signed P28d')
    replay.s.rs.fixed(tx.DEST/'protocol.json',config,True)
    lib=libs[K]
    rows0,values=lib['test']
    y=lib['cohort']['labels']
    require(len(y)==1004 and len(set(r['group_id']for r in rows0))==len(y)and len(rows)==14 and
            (y==1).sum()==8 and (y>0).sum()==110 and len(lib['cohort']['products'])==1,'KSDD2 source')
    design=dict(parent=SIGNED,files={k:hashfile(HERE/k)for k in BIND},authorization=replay.AUTH,labels=['normal','micro','other'],
           cases=[r['case']for r in rows],draws=DRAWS,rank=list(RANK),methods=list(STRATEGIES),doses=list(DOSES),
           rules=list(RULES),metrics=list(SCORES),diag=list(FIELDS),original=list(REFERENCE),
           groups=tx.keyset(rows0),seed=SEED,strict_stream=match.STRICT_STREAM,numpy=np.__version__)
    return (rows,rows0,values,y,rec['files'],files),design


def read(key,base,files):
    path=base/key
    require(hashfile(path)==files[key],'archive '+key)
    return np.load(path,allow_pickle=False)


def decode(arr,n):
    return np.unpackbits(arr,count=n,bitorder='little',axis=-1).astype(bool)


def checked(rule,data,h,actual,y,bins,classes):
    masks,diag=data
    count=diag['changed']
    require(masks.dtype==bool and masks.shape==(3,4,DRAWS,len(y))and np.all(masks.sum(-1)==actual.sum())
        and not masks[...,~h].any() and np.array_equal(count,(masks!=actual).sum(-1))
        and np.all(count==count[:1,:,:1]) and np.all((masks[:,:-1]==actual)|(masks[:,1:]!=actual))
        and np.isfinite(np.stack([diag[k]for k in FIELDS])).all() and
        np.all((diag['same']>=0)&(diag['same']<=1))and np.all(diag['choices']>=(count>0)),'volume '+rule)
    for x in np.unique(bins[h]):
        ok=h&(bins==x)
        require(np.all(masks[...,ok].sum(-1)==actual[ok].sum()),'rank identity')
        if rule=='target':
            for w in range(3):
                use=ok&(y==w)
                vol=masks[...,use].sum(-1)
                require(np.all(vol==vol[:1]),'same mixture and rank')
        if rule in classes:
            for w in range(3):
                use=ok&(y==w)
                require(np.all(masks[...,use].sum(-1)==actual[use].sum()),'strict composition')
                if w not in classes[rule]:
                    require((masks[...,use]==actual[use]).all(),'partition frozen')


def evaluate(U,base,upper,y,cut):
    """Read out each different U set once and invert back to strategy/dose/draw."""
    masks=U.reshape(-1,U.shape[-1])
    ids,back=np.unique(masks,axis=0,return_inverse=True)
    a=[]
    for low in range(0,len(ids),512):
        z=decode(ids[low:low+512],len(y))
        v=np.where(z,upper,base)
        scores=it.reading(v,np.full(len(v),cut),y)[0]
        a.append(scores[:,COL])
    return np.concatenate(a)[back.ravel()].reshape(*U.shape[:-1],len(COL)),len(ids)


def compute(idx,level):
    rows,inputs,values,y,old,files=TASKS[0]
    row=rows[idx]
    case=row['case']
    key=f'{K}/{case}-L01.npz'
    with read(key,mt.FOLDER,files)as src:
        h=decode(src['test_H'],len(y))
        actual=decode(src['test_U'][0],len(y))
        risk=src['test_risk']
    key=f'{K}/{case}-{RANK[level]}.npz'
    with read(key,tx.DEST,old)as ref:
        oldU=ref['test_U']
        oldtest=ref['scores'][:,:,:,0 if level else 1]
        oldvals=oldtest[...,COL]
        original=ref['original'][:,COL]
        cut=ref['base_cuts'][1,0]
        require(np.array_equal(y,ref['labels']),'labels signed')
        priordist=ref['test_distance']
        priorchange=ref['test_changed']
    low,high=values[row['low']],values[row['high']]
    g=np.where(h,high,low)
    w=np.where(actual,high,low)
    ctrl=it.reading(np.stack([g,w]),np.array([cut,cut]),y)[0][:,COL]
    require(np.allclose(ctrl,original,atol=TOL,rtol=0),'original ranking')
    buckets=tx.equal_rank(g,h,level)
    seed=np.random.SeedSequence(SEED,spawn_key=(int(case[2:]),DS.index(K),1,level))
    methods=match.assignments(inputs,h,actual,risk,y,DRAWS,seed,buckets)
    classes=dict(normal=(0,),micro=(1,),other=(2,),positive=(1,2),all=(0,1,2))
    bins=np.zeros_like(y) if buckets is None else buckets
    require(np.array_equal(decode(oldU,len(y)),methods['free'][0])and
          np.array_equal(methods['free'][0][-1],methods['target'][0][-1]) and
          np.array_equal(methods['free'][1]['changed'],priorchange)and
          np.allclose(methods['free'][1]['distance'],priordist,atol=TOL,rtol=0),
          'signed exchange stream')
    by_label=np.stack([actual[y==w].sum()for w in range(3)])
    u=[]
    classes_in=[]
    diag=[]
    for r in RULES:
        checked(r,methods[r],h,actual,y,bins,classes)
        masks,fields=methods[r]
        u.append(np.packbits(masks,axis=-1,bitorder='little'))
        diag.append(np.stack([fields[k]for k in FIELDS],axis=-1))
        classes_in.append(np.stack([masks[...,y==w].sum(-1)for w in range(3)],axis=-1))
    diag=np.stack(diag)
    merged=np.stack(u)
    mix=np.stack(classes_in)
    for a,b in [('target','free'),('all','same_volume')]:
        require(np.array_equal(methods[a][1]['changed'],methods[b][1]['changed']),'coverage')
    for j,name in enumerate(('normal','micro','other')):
        require(np.array_equal(methods[name][0][...,y==j],methods['all'][0][...,y==j]),'component subset')
    require(np.array_equal(methods['positive'][0][...,y>0],methods['all'][0][...,y>0]),'whole abnormal')
    scores,n=evaluate(merged,low,high,y,cut)
    require(np.allclose(scores[0],oldvals,atol=TOL,rtol=0)and np.array_equal(scores[1,-1],scores[0,-1]),
           'signed response')
    return dict(original=original,scores=scores,H=h,actual=actual,labels=y,source_classes=by_label,bins=bins,risk=risk,
           classes=mix.astype(np.int16),diag=diag,test_U=merged,unique=np.asarray(n,np.int32))


def worker(job):
    idx,level=job
    inputs,verify,smoke=TASKS
    name=inputs[0][idx]['case']+'-'+RANK[level]
    start=time.time()
    out=compute(idx,level)
    fp='' if smoke else it.write_array(DEST/(name+'.npz'),out,verify,False)
    print('assignments',name,int(out['unique']),round(time.time()-start,2),flush=True)
    return name,fp


def main(n,verify,smoke):
    global TASKS
    lib,design=inputs()
    jobs=[(j,k)for j in range(14)for k in range(8)] if not smoke else [(13,0),(0,1),(4,4),(8,7)]
    if not smoke:
        it.write_json(DEST/'protocol.json',design,verify,False)
    TASKS=lib,verify,smoke
    try:
        with mp.get_context('fork').Pool(min(n,len(jobs)))as pool:
            files=dict(pool.imap_unordered(worker,jobs))
    finally:
        TASKS=None
    require(len(files)==len(jobs),'case inventory')
    if not smoke:
        rec=dict(protocol=hashfile(DEST/'protocol.json'),files=files)
        it.write_json(DEST/'accepted.json',dict(**rec,stamp=digest(rec)),verify,False)
    print('accepted',len(files),verify,smoke,flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--workers',type=int,default=8)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--smoke',action='store_true')
    mode.add_argument('--verify',action='store_true')
    a=cli.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only')
    install()
    BASE.mkdir(exist_ok=True,parents=True)
    with (BASE/'current.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(a.workers,a.verify,a.smoke)
