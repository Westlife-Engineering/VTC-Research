"""Trace every sampled reversal in V/AN equality with frozen distances, and rescore in FP64."""
from collections import defaultdict
import argparse
import time

import numpy as np
import torch
from safetensors.torch import load_file
from analysis6 import checked_csv
from common6 import csv_rows, digest, hashfile, load, require, run_dir
from features6 import normalize, tensor_hash
import weight_path as w

PATH=w.DIR/'results'


def direct(d,a,v,dtype):
    weight=dtype(v)
    m=w.initial(d).astype(dtype)
    score=a.astype(dtype)
    take=np.zeros(len(m),bool)
    result=[]
    for t in range(w.K):
        priority=m+weight*score
        priority[take]=-np.inf
        win=priority.argmax()
        result.append(win)
        take[win]=True
        m=d[win].astype(dtype) if t==0 else np.minimum(m,d[win].astype(dtype))
    return np.array(result)


def cases(pt):
    g=defaultdict(list)
    for v in csv_rows(pt):
        g[v['id']].append(v)
    count=0
    for name,rows in g.items():
        require(tuple(float(v['level']) for v in rows)==w.LEVELS,'missing levels')
        for field in ('same_order','same_set','v_same_order','v_same_set'):
            reverse=field.startswith('v_')
            # Actual direction is towards the reference E006 operator.
            series=list(reversed(rows)) if reverse else rows
            bad=[j for j in range(1,len(series)) if int(series[j][field])<int(series[j-1][field])]
            if bad:
                count+=len(bad)
                yield name,field,rows
    print('reversal events',count,flush=True)


def parent(x,refs,stamp):
    ds,cat,i=x['dataset'],x['category'],int(x['image'])
    item=w.read_row(refs[f'{ds}/{cat}/{i}'])
    require(item['id']==x['id'] and item['excluded']==i,'wrong archival index')
    loc,check=w.bank_source(ds,cat,stamp)
    meta=load(loc/'bank.json')
    require(hashfile(loc/'bank.json')==check and meta['sha256']==item['library']
            and hashfile(loc/'bank.safetensors')==meta['sha256'],'changed support')
    m=load_file(str(loc/'bank.safetensors'),device='cpu')['merger']
    require(tensor_hash(m)==meta['tensors']['merger']['sha'],'wrong embedding')
    y=normalize(m).reshape(-1,576,m.shape[-1])[i]
    gram=(y@y.T).numpy()
    return w.routes._image_scores(gram,w.unpack(item['maps']['a0']))


def evaluate(verify):
    begin=time.process_time()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    stamp=w.install()
    folder=run_dir(w.NAME)
    accept=load(folder/'accepted.json')
    table=folder/'scan.csv'
    require(accept['raw']['scan']['sha256']==hashfile(table)
        and accept['scope']['normal']==hashfile(run_dir(w.NORMAL)/'accepted.json')
        and accept['scope']['index']==hashfile(run_dir(w.NORMAL)/'index.json')
        and all(hashfile(w.DIR/n)==h for n,h in accept['scope']['files'].items()),'receipt drift')
    refs=load(run_dir(w.NORMAL)/'index.json')
    results=[]
    for name,k,rows in cases(table):
        x=rows[0]
        gram,d,a=parent(x,refs,stamp)
        vf='V' if k.startswith('v') else 'AN'
        ref=direct(d,a,0.,np.float32) if vf=='V' else np.argsort(-a,kind='stable')[:w.K]
        rank=np.argsort(np.argsort(-a,kind='stable'))+1
        for row in rows:
            v=float(row['level'])
            f32=w.routes._trajectory(gram,d,a,k=w.K,lam=v)[0]
            f64=direct(d,a,v,np.float64)
            require(np.array_equal(f32,direct(d,a,v,np.float32)),'independent path')
            rec=dict(dataset=x['dataset'],category=x['category'],image=x['image'],sample=name,
                     criterion=k,reference=vf,level=v,order_digest=digest(f32.tolist()))
            for method,seq in [('fp32',f32),('fp64',f64)]:
                diff=w.difference(seq,ref)
                if method=='fp32':
                    require(diff[k.removeprefix('v_')]==int(row[k]),'archived equality')
                missing=sorted(set(ref)-set(seq))
                pos=np.flatnonzero(~np.isin(seq,ref))
                i=int(pos[0]) if len(pos) else None
                rec.update({method+'_'+key:z for key,z in diff.items()})
                rec.update({method+'_earliest_outside':i+1 if i is not None else None,
                   method+'_first_outside_rank':int(rank[seq[i]]) if i is not None else None,
                   method+'_best_excluded_rank':int(rank[missing].min()) if missing else None})
            rec.update({'precision_'+key:z for key,z in w.difference(f32,f64).items()})
            results.append(rec)
    require(load(folder/'accepted.json')==accept,'accepted rows moved')
    data=checked_csv(PATH/'weight_reversals.csv',results,verify)
    print(data,'CPU',time.process_time()-begin,flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--verify',action='store_true')
    evaluate(args.parse_args().verify)
