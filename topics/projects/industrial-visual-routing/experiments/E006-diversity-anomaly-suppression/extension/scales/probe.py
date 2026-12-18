"""Frozen-bank operator probes. Check CPU-to-GPU anchor differences rather than asserting identity."""
import argparse
import itertools
import os
import sys
import time
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import torch
from safetensors.torch import load_file
from analysis6 import checked_csv
from common6 import (DS, R, allocate, cohort, hashfile, keyset, load, require, run_dir)
from contract6 import bank_source, read_row, unpack
from features6 import tensor_hash, normalize
import geometry as g
from verification.archived import install

DIR=Path(__file__).resolve().parent
OUT=DIR/'results'
RUN=R/'extension/scales'
sys.path.insert(0,str(DIR.parent/'adaptive'))
from response_plan import TAG
from policy_run import fixed

NAME='normal-scale-geometry'
ANCHORS={('anchor',0):'ST',('anchor',1):'AN',('weight',0):'V',
         ('D2',1.5):'D2_slope_1p5',('linear',.2):'B_progress_linear_max_0p2',
         ('fixed',1):'DY',('fixed',.1):'B1',('local',2):'B_local_count_scale_2',
         ('A3',.75):'A3_mid_weight_0p75',('A3',1.):'A2_block_16',('D1_scale',1.):'D1_neighbors_10'}
ARCHIVE=None
INDEX=None


def one(unit,index,row):
    n=len(unit)
    x=unit[index]
    bank=torch.cat((unit[:index],unit[index+1:])).view(-1,x.shape[1])
    require(n>=12 and len(bank)==(n-1)*576,'wrong bank dimensions')
    gram=x@x.T
    a0,mid=[unpack(row['maps'][k]) for k in ('a0','a2_block16')]
    means,resid,ten=g.neighbors(x,bank,index<4)
    err=np.abs(means[1]-a0)
    require(err.max()<1.e-4,'normal neighbor discrepancy')
    orders={(k,v):seq for k,v,seq in g.scan(x,gram,a0,mid,means,resid,ten)}
    table=g.collect(orders)
    prefix=list(g.prefix_records(gram.numpy(),1.-gram.numpy(),a0,orders['anchor',0]))
    match=[]
    for k,a in ANCHORS.items():
        gpu=np.array(row['outputs'][a]['selection_order'],dtype=np.int64)
        current=orders[k]
        match.append(dict(arm=a,same_order=int(np.array_equal(current,gpu)),
                    different_cells=int(round(g.change(current,gpu)*192)),max_a0_err=float(err.max())))
    return dict(trajectory=table,prefix=prefix,anchor=match)


@torch.inference_mode()
def worker(job):
    ds,cat,smoke=job
    torch.set_num_threads(1)
    start,cpu=time.time(),time.process_time()
    where,fp=bank_source(ds,cat,ARCHIVE)
    meta=load(where/'bank.json')
    refs=cohort(ds,'cal')[0][cat]
    require(hashfile(where/'bank.json')==fp and meta['protocol']==ARCHIVE and
            meta['keyset']==keyset(refs) and meta['sha256']==hashfile(where/'bank.safetensors')
            and not any(s['gold'] for s in refs) and len({s['group_id'] for s in refs})==len(refs),
            'reference identity')
    bank=load_file(str(where/'bank.safetensors'),device='cpu')['merger']
    require(tensor_hash(bank)==meta['tensors']['merger']['sha'],'merger hash')
    unit=normalize(bank).reshape(len(refs),576,-1)
    out=defaultdict(list)
    for i in ((0,4) if smoke else range(len(refs))):
        item=read_row(INDEX[f'{ds}/{cat}/{i}'])
        require(item['id']==refs[i]['id'] and item['image']==refs[i]['sha256'] and
                item['excluded']==i and item['membership']==keyset(refs[:i]+refs[i+1:]),
                'normal index drift')
        for kind,rows in one(unit,i,item).items():
            out[kind].extend(dict(dataset=ds,category=cat,image=i,**v) for v in rows)
        if i in (0,3,15):
            print('level',ds,cat,i+1,round(time.time()-start,2),flush=True)
    print('product',ds,cat,len(out['trajectory']),round(time.time()-start,2),flush=True)
    return dict(out),time.process_time()-cpu


def summarize(rows,keys):
    groups=defaultdict(list)
    for r in rows:
        for cat in ('ALL',r['category']):
            groups[(r['dataset'],cat,*[r[k] for k in keys])].append(r)
    for signature,items in groups.items():
        label=('dataset','category',*keys)
        row={**dict(zip(label,signature,strict=True)), 'n':len(items)}
        for k in items[0]:
            if k not in label and k!='image':
                vals=np.array([r[k] for r in items],np.float64)
                v=vals[np.isfinite(vals)]
                if not len(v):
                    low=median=high=mean=''
                else:
                    low,median,high=np.quantile(v,[.1,.5,.9],method='linear')
                    mean=v.mean()
                for q,t in zip(('p10','p50','p90','mean'),(low,median,high,mean)):
                    row[k+'_'+q]=t
                row[k+'_finite']=len(v)
        yield row


def run(smoke,workers,verify):
    global ARCHIVE,INDEX
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and 1<=workers<=12,'CPU only')
    torch.set_num_threads(1)
    ARCHIVE=install()
    start,cpu=time.time(),time.process_time()
    path=run_dir(TAG)/'index.json'
    record=load(run_dir(TAG)/'accepted.json')
    require(record['index_sha256']==hashfile(path),'response integrity')
    INDEX=load(path)
    jobs=[(d,c,smoke) for d in DS for c in sorted(cohort(d,'cal')[0])]
    if smoke:
        jobs=[jobs[0],min(jobs,key=lambda x:len(cohort(x[0],'cal')[0][x[1]]))]
    def config():
        return dict(source={k:hashfile(DIR/k) for k in ('geometry.py','probe.py','../../routes.py',
                    '../../routes.cpp','../../features6.py')},
                    receipt=hashfile(run_dir(TAG)/'accepted.json'),root=ARCHIVE,threads=1)
    spec=config()
    if not smoke:
        folder=run_dir(NAME) if verify else allocate(NAME,[run_dir(TAG).name],probe=spec)
        require(load(folder/'config.json')['scope']['probe']==spec,'source mismatch')
    rows=defaultdict(list)
    effort=0.
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork')) as pool:
        for outcome,elapsed in pool.map(worker,jobs,chunksize=1):
            effort+=elapsed
            for key,part in outcome.items():
                rows[key].extend(part)
    require(len(rows['prefix'])==(4 if smoke else 876)*len(g.STEPS) and spec==config(),'incomplete')
    if smoke:
        for k in ('trajectory','prefix','anchor'):
            print(k,len(rows[k]),rows[k][-1])
    else:
        raw={}
        public={}
        for k,keys in (('trajectory',('axis','value')),('prefix',('step',)),('anchor',('arm',))):
            # Undefined local ratios and absent predecessors remain explicit missing values.
            items=[{f:(v if not isinstance(v,(float,np.floating)) or np.isfinite(v) else '')
                    for f,v in r.items()} for r in rows[k]]
            raw[k]=checked_csv(folder/(k+'.csv'),items,verify)
            public[k]=checked_csv(OUT/('geometry_'+k+'.csv'),list(summarize(rows[k],keys)),verify)
        fixed(folder/'accepted.json',dict(spec=spec,raw=raw,public=public),verify)
        print('accepted',folder.name,public,flush=True)
    print('wall',time.time()-start,'worker_cpu',effort,'parent_cpu',time.process_time()-cpu,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    run(a.smoke,a.workers,a.verify)
