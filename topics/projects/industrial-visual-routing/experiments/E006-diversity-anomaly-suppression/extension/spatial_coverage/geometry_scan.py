"""Normal-only CPU probe of the range of spatial weighting and marginal utility."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from functools import lru_cache
import argparse
import multiprocessing as mp
import math
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

from extension.spatial_coverage import wc_plan as wc, cover
from analysis6 import checked_csv
from common6 import R, digest, hashfile, load, put, require, run_dir
from contract6 import bank_source, unpack, read_row
from features6 import normalize, tensor_hash
import site_plan as p
from site_session import LAYERS, AP192, Parents, identity, nested_signal, normal_geometry
from novel_routes import facility
from verification.archived import install

BASE=Path(__file__).resolve().parent
WORK=R/'extension/spatial_coverage'
V=(2**-9,2**-7,2**-6,2**-5,.0625,.125,.25,.5,.75,1.5,3,6,12,24,48,96,192,
   384,768,3072,12288,2**16,2**22,2**30,2**50,np.inf)
RHO=(0.,2**-20,2**-12,2**-8,2**-6,2**-4,.125,.25,.5,.75,1-2**-4,1-2**-8,1-2**-24,1-2**-48,1.)
K=(1,3,6,12,24,48,96,144,192,256,384,576)
LAM=(0.,*(2.**i for i in range(-24,31,2)))
BETA=(0.,*(2.**i for i in range(-16,25,2)))
OBS=None


def sources():
    return dict(base=p.original_stamp(),p1=hashfile(run_dir(p.NORMAL)/'accepted.json'),
                script=hashfile(__file__),kernel=hashfile(WORK/'cover.so'),
                implementation=hashfile(BASE/'cover.py'),p5=hashfile(run_dir(p.P5)/'accepted.json'))


def cases():
    design=[]
    def add(axis,tag,keys):
        for j,(level,key) in enumerate(keys):
            design.append((axis,tag,j,level,key))
    for name,bandwidth in [('broad',np.inf),('local',3)]:
        for signal in (True,False):
            label=name+('_map' if signal else '_ap')
            add('lambda',label,[(u,(bandwidth,6,0,signal,u,0.,False)) for u in LAM])
            for local in (True,False):
                add('beta',label+('_near' if local else '_all'),
                    [(u,(bandwidth,6,0,signal,4.,u,local)) for u in BETA])
            for k in (6,96,384):
                add('rho',label+f'_{k}',[(z,(bandwidth,k,z,signal,0.,0.,False)) for z in RHO])
            for y in (.125,.5,.9375):
                add('k',label+f'_{y}',[(k,(bandwidth,k,y,signal,0.,0.,False)) for k in K])
    for tag,rho,lam in [('pure',0.,0.),('weighted',.5,0.),('combined',.5,4.)]:
        add('v',tag,[(v,(v,6,rho,True,lam,0.,False)) for v in V])
    return design


def geometry(ds,cat,held):
    stamp,idx=OBS
    folder,mhash=bank_source(ds,cat,stamp)
    meta=load(folder/'bank.json')
    sample=p.products()[ds,cat][held]
    key=p.reference_key(sample,held)
    row=read_row(idx[key])
    order=row['outputs']['AP192']['selection_order']
    with safe_open(folder/'bank.safetensors',framework='pt',device='cpu') as bank:
        merger=bank.get_slice('merger')[held*576:(held+1)*576]
        x=normalize(merger)
        g=(x@x.T).numpy()
        require(meta['order'][held]['id']==sample['id'] and
                meta['order'][held]['visual_hash']==tensor_hash(merger)
                and meta['order'][1-held]['id']==row['template']
                and row['excluded']==held and identity(sample,row),'normal source')
        patches=bank.get_slice('layer16')[:4608]
        cols=normalize(patches).view(2,2304,-1)
        scores=(cols[held]@cols[1-held].T).reshape(576,4,2304)
        template=scores.amax(dim=(1,2)).clamp(-1,1).numpy()
    normal,scales,where=normal_geometry(ds,cat)
    maps={k:unpack(row['maps'][k]) for k in ('a2_block8','a2_block16','a2_block24')}
    np.testing.assert_allclose(normal[held,1:],np.stack(list(maps.values())),rtol=0,atol=1.e-4)
    signal=nested_signal(maps,scales[held+1])
    ap=AP192(maps['a2_block16'],template)
    require(ap.min()>=0 and np.isfinite(ap).all(),'invalid AP constraint')
    ap_base=np.argsort(-ap,kind='stable')[:192]
    return g,ap,signal,dict(dataset=ds,category=cat,held=held,identity=sample['id'],bank=mhash,
        source=idx[key]['sha'],gram=tensor_hash(torch.from_numpy(g)),template=tensor_hash(patches),
        ap_min=float(ap.min()),ap_max=float(ap.max()),order_changed=int(ap_base.tolist()!=order),
        difference=int(len(set(order)-set(ap_base))),**where)


def profile(task):
    t0=time.perf_counter()
    ds,cat,held=task
    raw,ap,signal,meta=geometry(ds,cat,held)
    old=facility(raw)[0]
    geo=cover.prepare(raw)
    a_order=np.argsort(-ap,kind='stable')
    s_order=np.argsort(-signal,kind='stable')
    remap=np.empty(576)
    remap[s_order]=ap[a_order]
    @lru_cache(maxsize=5)
    def kernel(v):
        return geo.kernel(v)

    @lru_cache(maxsize=None)
    def compute(v,k,rho,alt,lam,beta,local):
        z=np.full(576,1.-rho)
        support=s_order if alt else a_order
        z[support[:k]]+=rho*576/k
        order,info=kernel(v).select(z,remap if alt else ap,lam=lam,beta=beta,local=local)
        sel=set(order)
        return order,sel,dict(objective=float(info['weighted_coverage'][-1]/576),
              mass=float(info['coverage'].mean()),top6=len(sel&set(s_order[:6])),
              ap_out=len(sel-set(a_order[:192])),signal_out=len(sel-set(s_order[:192])),
              plain_out=len(sel-set(old)),zero=int(np.count_nonzero(info['score']==0.)),
              d_last=float(info['D'][-1]),score_last=float(info['score'][-1]))

    rows=[]
    previous=None
    sets={}
    for axis,tag,j,u,spec in cases():
        answer=compute(*spec)
        order,current,extras=answer
        if j==0:
            previous=first=answer
        record=dict(dataset=ds,category=cat,held=held,axis=axis,tag=tag,level=u,ordinal=j,
                    changed=len(current-previous[1]),from_low=len(current-first[1]),
                    seq_diff=int(np.count_nonzero(previous[0]!=order)),**extras)
        sets.setdefault((axis,tag),[]).append(current)
        rows.append(record)
        previous=answer
    for r in rows:
        r['from_high']=len(sets[r['axis'],r['tag']][-1]-sets[r['axis'],r['tag']][r['ordinal']])
        if not np.isfinite(r['level']):
            r['level']='inf'
    print('profiled',ds,cat,held,len(rows),compute.cache_info().currsize,round(time.perf_counter()-t0,3),flush=True)
    return meta,rows


def main(trial,workers,verify):
    global OBS
    from authority import allocate
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 1<=workers<=12,'bounded CPU probe')
    start=time.time()
    torch.set_num_threads(1)
    install()
    src=sources()
    index=Parents(src['base'],None).index(p.NORMAL)
    OBS=src['base'],index
    plan=[(ds,cat,i) for ds,cat in p.products() for i in (0,1)]
    require(len(plan)==56 and len(index)==876,'source index')
    if trial:
        m,rows=profile(('KSDD2','surface',0))
        print(m,'examples',rows[0],rows[-1])
        return
    tag='coverage-normal-geometry'
    ids=[run_dir(t).name for t in ('banks',p.NORMAL,p.P5)]
    config=dict(files=src,torch=torch.__version__,numpy=np.__version__,plan=[list(t) for t in plan])
    folder=run_dir(tag) if verify else allocate(tag,ids,**config)
    cfg=load(folder/'config.json')
    require(cfg['scope']==config and cfg['parents']==ids and cfg['run']==folder.name,'profile identity')
    with mp.get_context('fork').Pool(workers) as pool:
        data=pool.map(profile,plan,chunksize=1)
    meta=[m for m,_ in data]
    raw=[v for _,rows in data for v in rows]
    table=defaultdict(list)
    for r in raw:
        table[(r['axis'],r['tag'],r['ordinal'],r['level'])].append(r)
    summary=[]
    for (axis,tag0,ordinal,level),records in table.items():
        require(len(records)==56,'all normal images')
        row=dict(axis=axis,condition=tag0,ordinal=ordinal,level=level,n=len(records))
        for k in ('changed','from_low','from_high','seq_diff','top6','ap_out','signal_out',
                  'plain_out','mass','objective','zero','d_last','score_last'):
            v=np.asarray([a[k] for a in records])
            row[k]=float(v.mean())
            if k in ('changed','from_low','from_high','zero','plain_out','ap_out','signal_out'):
                row[k+'_n']=int((v>0).sum())
                row[k+'_max']=int(v.max())
        summary.append(row)
    require(len(summary)==len(cases()) and src==sources(),'profile drift')
    files={k:checked_csv(folder/(k+'.csv'),v,verify) for k,v in
           [('normal',meta),('doses',raw),('geometry',summary)]}
    rec=dict(files=files,config=hashfile(folder/'config.json'),run=folder.name)
    lock=folder/'accepted.json'
    if not verify and not lock.exists():
        put(lock,dict(**rec,start=start,elapsed=time.time()-start,workers=workers),pretty=True)
    require(all(load(lock)[k]==v for k,v in rec.items()),'profile verification')
    print('geometry',folder.name,len(summary),len(raw),files['geometry'],
          checked_csv(BASE/'results/geometry.csv',summary,verify),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--trial',action='store_true')
    cli.add_argument('--workers',type=int,default=8)
    cli.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    main(args.trial,args.workers,args.verify)

