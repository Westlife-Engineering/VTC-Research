"""P11. Score the geometry of completed token sets, before decoding any answer."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import os
import multiprocessing as mp
import sys
import time

import numpy as np
from common6 import (R, ALL, cohort, allocate, hashfile, keyset, load, require, run_dir)
from verification.archived import install
from contract6 import read_row, unpack, unpack_edges
from stage6 import read_index
from penalty6 import NEIGHBOR, VALID
from analysis6 import checked_csv

DIR=Path(__file__).resolve().parent
OUT=DIR/'results'
RUN=R/'extension/matched'
for part in (DIR.parent,DIR.parent/'elastic'):
    sys.path.insert(0,str(part))
import replay_elastic as prior
from profiles import HOST, FORMULA, ANCHOR, reference, risk
from policy_run import fixed, SPLITS
from cache_maps import open_column, ORDERS, path_for
from normal_support import stable_array

NAME='matched-utilities'
HOST_COL=np.array([ORDERS.index(a) for a in FORMULA])
LEVEL=(0.,.1,1.,8.,64.)
MIX=(.25,1.,4.,16.,'only')
A=('base','three')
SUPPORT=(1,3,6,12,24,48,96,192)
CRITERIA={}
KEY={}
for raw,penalty,weight in [('none',0.,0.)]+list(product(A,LEVEL,MIX)):
    tag=f'U{len(KEY):02}'
    CRITERIA[tag]=dict(utility=tag,anomaly=raw,beta=penalty,weight=weight)
    KEY[raw,penalty,weight]=tag
for k in SUPPORT:
    tag=f'U{len(KEY):02}'
    CRITERIA[tag]=dict(utility=tag,anomaly='top',beta=0.,weight=k)
    KEY['top',0.,k]=tag
OPS=tuple(CRITERIA)
NEAR=np.minimum(NEIGHBOR,575)
Y,X=np.nonzero(VALID)
REVERSE=np.array([7,6,5,4,3,2,1,0])
require(np.array_equal(NEIGHBOR[NEIGHBOR[Y,X],REVERSE[X]],Y),'edge reciprocity')
REFERENCE=None


def grid(a0,order,edges,selected,descending):
    """Return rows of the proxy matrix. Coverage for j -> i uses the archived directed edge."""
    n=len(order)
    require(a0.shape==(n,576) and order.shape==(n,576) and edges.shape==(n,576,8)
            and selected.shape==(n,len(FORMULA),192) and descending.shape==order.shape,'utility inputs')
    require(np.array_equal(np.sort(order),np.broadcast_to(np.arange(576),order.shape))
            and (np.diff(np.sort(selected),axis=-1)>0).all() and selected.min()>=0
            and selected.max()<576 and (edges[:,~VALID]==0).all(),'indices or padding')
    a=a0.astype(np.float64)
    # Columns index the entering source; NEAR is only a gather index for off-grid entries.
    weights=np.maximum(edges[:,NEAR,REVERSE].astype(np.float64),0.)*VALID
    covered=np.zeros((n,len(FORMULA),576),bool)
    np.put_along_axis(covered,selected,True,axis=2)
    incoming=covered[:,:,NEAR]*weights[:,None]
    diversity=1.-(incoming.sum(3)*covered).sum(2)/(8.*192)
    coverage=(incoming*a[:,None,NEAR]).max(3)
    remap=np.empty_like(a)
    np.put_along_axis(remap,order,np.sort(a,axis=1),axis=1)
    channels=[diversity]
    for u in (a,remap):
        total=u.sum(1)[:,None]
        require(np.all(total>0),'empty mass')
        for b in LEVEL:
            mass=1.-(np.maximum(u[:,None]-b*coverage,0.)*(~covered)).sum(2)/total
            require(mass.min()>=-1.e-12 and mass.max()<=1.+1.e-12,'mass outside unit range')
            for w in MIX:
                channels.append(mass if w=='only' else diversity+w*mass)
    for k in SUPPORT:
        ids=descending[:,:k]
        channels.append(np.take_along_axis(covered,ids[:,None],axis=2).mean(2))
    data=np.stack(channels,axis=1)
    require(data.shape==(n,len(OPS),len(FORMULA)) and np.isfinite(data).all(),'grid mismatch')
    return data


def compute(job):
    begin,cpu=time.time(),time.process_time()
    phase,ds=job
    refs,q=cohort(ds,phase)
    maps=open_column(ds,phase,'input')
    sel=open_column(ds,phase,'order')
    ids=read_index(path_for(ds,phase).name,REFERENCE)
    scores=np.full((len(q),len(OPS),len(FORMULA)),np.nan)
    for cat in sorted(refs):
        jx=[i for i,t in enumerate(q) if t['category']==cat]
        norm=reference(ds,cat)
        require(not {t['group_id'] for t in refs[cat]}&{q[i]['group_id'] for i in jx},'group leak')
        z=risk.normalized(np.concatenate([norm,maps[jx,:4]]).astype(np.float64),len(norm),(0,2))
        signal=z[len(norm):,1:4].mean(1)
        order=np.argsort(signal,axis=1,kind='stable')
        desc=np.argsort(-signal,axis=1,kind='stable')
        for start in range(0,len(jx),32):
            use=jx[start:start+32]
            e=[]
            for i in use:
                t=q[i]
                saved=read_row(ids[t['id']])
                require(saved['stamp']==REFERENCE and saved['image']==t['sha256']
                        and saved['id']==t['id'] and saved['group_id']==t['group_id']
                        and saved['category']==cat and saved['split']==phase
                        and np.array_equal(maps[i,0],unpack(saved['signals']['a0'])),'query drift')
                e.append(unpack_edges(saved['neighbor_cosines']))
            scores[use]=grid(maps[use,0],order[start:start+32],np.stack(e),
                             sel[np.ix_(use,HOST_COL)],desc[start:start+32])
    require(np.isfinite(scores).all(),'missing rows')
    print('computed',phase,ds,len(q),time.time()-begin,flush=True)
    return phase,ds,scores,time.process_time()-cpu


def source():
    return dict(parent=prior.check(),criteria=list(CRITERIA.values()),
                files={k:hashfile(DIR/k) for k in ('utilities.py','test_utilities.py','../../penalty6.py',
                      '../../contract6.py','../adaptive/cache_maps.py','../severity/risk.py')},
                raw={path_for(d,p).name:hashfile(run_dir(path_for(d,p).name)/'accepted.json') for p,d in SPLITS})


def read(phase,ds):
    folder=run_dir(NAME)
    path=folder/(path_for(ds,phase).name+'.npy')
    rec=load(folder/'accepted.json')
    require(rec['design']==source() and rec['outputs'][path.name]==hashfile(path)
            and rec['keys'][path.name]==keyset(cohort(ds,phase)[1]),'bad utility matrix')
    return np.load(path,mmap_mode='r',allow_pickle=False)


def run(workers,verify,smoke):
    global REFERENCE
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and 1<=workers<=7,'CPU only')
    REFERENCE=install()
    start,cpu=time.time(),time.process_time()
    spec=source()
    if not smoke:
        folder=run_dir(NAME) if verify else allocate(NAME,[run_dir(k).name for k in spec['raw']],design=spec)
        require(load(folder/'config.json')['scope']==dict(design=spec),'source drift')
    data={}
    keys={}
    cost=0.
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork')) as pool:
        jobs=SPLITS[:1] if smoke else SPLITS
        for phase,ds,matrix,elapsed in pool.map(compute,jobs,chunksize=1):
            cost+=elapsed
            if not smoke:
                name=path_for(ds,phase).name+'.npy'
                data[name]=stable_array(folder/name,matrix,verify)
                keys[name]=keyset(cohort(ds,phase)[1])
    if not smoke:
        require(source()==spec and len(data)==7,'incomplete utilities')
        table=checked_csv(OUT/'utilities.csv',list(CRITERIA.values()),verify)
        fixed(folder/'accepted.json',dict(design=spec,outputs=data,keys=keys,table=table),verify)
    print('complete',time.time()-start,'cpu',time.process_time()-cpu,'worker_cpu',cost,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--smoke',action='store_true')
    a.add_argument('--verify',action='store_true')
    a.add_argument('--workers',type=int,default=4)
    opts=a.parse_args()
    run(opts.workers,opts.verify,opts.smoke)
