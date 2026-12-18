"""Validate historical selectors and expose a feature-only interface for adaptive routes."""
import argparse
import os
import time
import numpy as np

from common6 import (ALL, DS, EXTERNAL, cohort, digest, hashfile, keyset, load, put, require, run_dir)
from contract6 import read_row, unpack
from history6 import Archive
from stage6 import read_index, load_scores
from normal_support import AR, MAP_ORDER, stable_array
from verification.archived import install

# No calibration labels, thresholds, readout, mask, direct expert, expert heatmap
# or historical selection order is used as a routing signal.
MAPS=(*MAP_ORDER,'ap192')
HOSTS=ALL[1:59]
ORDERS=HOSTS+EXTERNAL
DEV='dev'


def path_for(ds,phase):
    require(ds in DS and (phase in ('cal','test') or (phase==DEV and ds=='KSDD2')),'split')
    return AR/'maps'/(DEV if phase==DEV else phase+'-'+ds)


def open_column(ds,phase,column):
    folder=path_for(ds,phase)
    rec=load(folder/'receipt.json')
    path=folder/(column+'.npy')
    q=cohort(ds,phase)[1]
    require(rec['keys']==keyset(q) and rec['sources']==hashfile(__file__)
            and rec['maps']==list(MAPS) and rec['orders']==list(ORDERS)
            and rec['parent']==hashfile(run_dir(folder.name)/'accepted.json')
            and rec[column+'_sha256']==hashfile(path),'wrong map or provenance')
    return np.load(path,mmap_mode='r',allow_pickle=False)


def extract(ds,phase,stamp,history,verify):
    folder=path_for(ds,phase)
    dest=folder/'receipt.json'
    if dest.is_file() and not verify:
        for key in ('input','order'):
            open_column(ds,phase,key)
        print('verified cache',folder.name,flush=True)
        return
    start=time.time()
    cpu=time.process_time()
    query,scores=load_scores(folder.name,stamp)
    index=read_index(folder.name,stamp)
    data=np.empty((len(query),len(MAPS),576),dtype=np.float32)
    orders=np.empty((len(query),len(ORDERS),192),dtype=np.int16)
    columns=[ALL.index(a) for a in ORDERS]
    for i,s in enumerate(query):
        receipt=index[s['id']]
        saved=read_row(receipt)
        old=history.get(s)
        require(saved['image']==s['sha256'] and saved['mapping']==old['mapping'] and
                saved['bank']==old['bank'] and saved['split']==s['split']==phase and
                saved['category']==s['category'] and saved['source']==s['source']==ds and
                saved['stamp']==stamp and saved['group_id']==s['group_id'],'image identity')
        x=np.stack([unpack(saved['signals'][key]) for key in MAPS])
        require(x.dtype==np.float32 and np.isfinite(x).all() and np.min(x)>=0 and np.max(x)<=2,
                'raw cosine distance')
        data[i]=x
        output={**old['arms'],**saved['outputs']}
        require(np.array_equal(scores[i,columns],[output[a]['s'] for a in ORDERS]),'score binding')
        orders[i]=np.array([output[a]['selection_order'] for a in ORDERS])
        for arm,key in (('AN','a0'),('AN16','a2_block16'),('AP192','ap192')):
            require(np.array_equal(np.argsort(-x[MAPS.index(key)],kind='stable')[:192],
                                   orders[i,ORDERS.index(arm)]),'selector drift')
        if (i+1)%1000==0:
            print('imported',folder.name,i+1,flush=True)
    require(np.min(orders)>=0 and np.max(orders)<576 and
            (np.diff(np.sort(orders,axis=-1),axis=-1)>0).all(),'duplicate or invalid tokens')
    meta=dict(parent=hashfile(run_dir(folder.name)/'accepted.json'),keys=keyset(query),images=len(query),
              sources=hashfile(__file__),maps=list(MAPS),orders=list(ORDERS),
              input_sha256=stable_array(folder/'input.npy',data,verify),
              order_sha256=stable_array(folder/'order.npy',orders,verify))
    if not verify and not dest.exists():
        put(dest,dict(**meta,start=start,end=time.time(),cpu_seconds=time.process_time()-cpu))
    require(all(load(dest)[k]==v for k,v in meta.items()),'mismatch on reconstruction')
    print('verified',folder.name,len(query),round(time.time()-start,2),digest(meta),flush=True)


def run(phase,verify):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    origin=install()
    archive=Archive(validate=True)
    for d in (('KSDD2',) if phase==DEV else DS):
        extract(d,phase,origin,archive,verify)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=(DEV,'cal','test'))
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    run(args.phase,args.verify)
