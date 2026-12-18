"""Bounds on the small- and large-lambda regimes of frozen FP32 greedy selection."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import hashlib
import multiprocessing as mp
import os
import time

import numpy as np
import routes
from common6 import (DS, R, allocate, cohort, digest, hashfile, keyset, load, put, require, run_dir)
from contract6 import bank_source, read_row, unpack
from analysis6 import checked_csv
from limit_path import difference, _summaries, _suffix_level
from verification.archived import install

DIR=Path(__file__).resolve().parent
NAME='normal-weight-path'
NORMAL='adaptive-normal-responses'
F=np.float32
K=192
CEILING=2.**60
STEP=2.**-22
SAFE=2.**-20
LEVELS=tuple(sorted([0.,3.,6.,12.,*(2.**k for k in range(-30,35))]))


def bits(v):
    return int(F(v).view(np.uint32))


def value(code):
    return float(np.uint32(code).view(F))


def search(cond,high):
    """First successful FP32 certificate on the high side or last on the low side."""
    left,right=0,bits(CEILING)
    if high:
        if not cond(CEILING):
            return None
        if cond(0.):
            return 0.
    else:
        require(cond(0.),'inconsistent V order')
        if cond(CEILING):
            return CEILING
    while right-left>1:
        mid=(left+right)//2
        if bool(cond(value(mid)))==bool(high):
            right=mid
        else:
            left=mid
    require(bool(cond(value(right)))==bool(high)!=bool(cond(value(left))),'neighboring certificate levels')
    return value(right if high else left)


def initial(d):
    a=d.copy()
    np.fill_diagonal(a,np.inf)
    return a.min(0)


def rivals(d,a,order):
    """For a given path return the winner and all live rivals at each step."""
    n=len(a)
    div=np.vstack([initial(d)[None],np.minimum.accumulate(d[order[:-1]],axis=0)])
    inverse=np.full(n,len(order))
    inverse[order]=np.arange(len(order))
    t,r=np.nonzero(inverse[None]>np.arange(len(order))[:,None])
    win=order[t]
    return a[win],div[t,win],a[r],div[t,r],r<win


def bottom(d,a,order):
    """Dominance of the lambda=0 winner's frozen floor over each rival at all smaller weights."""
    _,floor,ar,dr,strict=rivals(d,a,order)
    def ok(v):
        actual=dr+F(v)*ar
        return not np.any((actual>floor)|(strict&(actual==floor)))
    return search(ok,False)


def lower(v,a,d):
    # Slopes (1 +/- 2^-22)*a are exact in binary64 for any binary32 input.
    ninf=-np.inf
    x=np.nextafter(((1.-STEP)*a)*v,ninf)
    return np.nextafter(np.nextafter(x+d,ninf)-SAFE,ninf)


def upper(v,a,d):
    x=np.nextafter(((1.+STEP)*a)*v,np.inf)
    return np.nextafter(np.nextafter(x+d,np.inf)+SAFE,np.inf)


def support(d,a,target):
    """Envelope for every possible prefix consisting of t elements of the target set."""
    inner=np.asarray(target,dtype=int)
    ks=len(inner)
    outside=np.setdiff1d(np.arange(len(a)),inner)
    require(len(inner)<len(a) and len(outside)==len(a)-ks and ks>1 and
        a.dtype==d.dtype==F and np.isfinite(d).all() and np.max(abs(d))<=4
        and (a>=0.).all() and (a<=2.).all(),'finite E006 range')
    ai=a[inner].astype(float)
    ao=a[outside].astype(float)
    require(ai.min()>=ao.max(),'target is not top-k')
    d0=initial(d).astype(float)
    block=d[np.ix_(inner,inner)].copy()
    np.fill_diagonal(block,np.inf)
    di=block.min(0).astype(float)
    # For m missing rows there must be at least one selected row among the m+1
    # nearest members of T to outsider j. m=1..k-1, giving sort indices 1..k-1.
    do=np.sort(d[np.ix_(inner,outside)],axis=0)[1:].astype(float)
    return ai,ao,d0[inner],d0[outside],di,do


def fp_set(v,s):
    ai,ao,wi,wo,di,do=s
    def score(d,a):
        return d.astype(F)+F(v)*a.astype(F)
    first=score(wi,ai).max()>score(wo,ao).max()
    # Strict ordering is sufficient, independently of the raster tie rule.
    floors=np.sort(score(di,ai))[:-1]
    ceilings=score(do,ao).max(1)
    return bool(first and np.all(floors>ceilings))


def high_set(s):
    ai,ao,wi,wo,di,do=s
    if (1.-STEP)*ai.min()<=(1.+STEP)*ao.max():
        return None
    def ok(v):
        if lower(v,ai,wi).max()<=upper(v,ao,wo).max():
            return False
        floors=np.sort(lower(v,ai,di))[:-1]
        ceilings=upper(v,ao,do).max(1)
        return bool(np.all(floors>ceilings))
    return search(ok,True)


def high_order(d,a,order):
    aw,dw,ar,dr,_=rivals(d,a,order)
    # A strict positive slope margin makes all pairwise inequalities persistent.
    aw,dw,ar,dr=(v.astype(float) for v in (aw,dw,ar,dr))
    denom=(1.-STEP)*aw-(1.+STEP)*ar
    if denom.min()<=0:
        return None
    # Locate a candidate and verify with outward-rounded bounds on the actual inequalities.
    need=np.max((dr-dw+2*SAFE)/denom)
    x=F(max(0.,need))
    for j in range(6):
        if float(x)>CEILING:
            return None
        if np.all(lower(float(x),aw,dw)>upper(float(x),ar,dr)):
            return float(x)
        x=F(1.e-10) if x<1.e-10 else np.nextafter(x,F(np.inf))
    return None


def analyze(gram,a,outputs):
    gram,d,a=routes._image_scores(gram,a)
    def pick(v):
        return routes._trajectory(gram,d,a,k=K,lam=v)[0]
    an=routes._stable_top(a,K)
    v=pick(0.)
    target=support(d,a,an)
    lo=bottom(d,a,v)
    high=high_set(target)
    high_full=high_order(d,a,an)
    gap=target[0].min()-target[1].max()
    require(np.array_equal(pick(lo),v),'V guarantee fails at stated bound')
    if high is not None:
        require(difference(pick(high),an)['same_set'],'AN set certificate failed')
    if high_full is not None:
        require(np.array_equal(pick(high_full),an),'AN order certificate failed')
    anchors=[dict(arm=k,**difference(x,np.array(outputs[k]['selection_order'])))
             for k,x in [('V',v),('ST',pick(4.)),('AN',an)]]
    rows=[]
    past=None
    for level in LEVELS:
        p=pick(level)
        same=fp_set(level,target)
        top=difference(p,an)
        low=difference(p,v)
        if same or high is not None and level>=high:
            require(top['same_set'],'violated high set')
        if high_full is not None and level>=high_full:
            require(top['same_order'],'violated high order')
        if level<=lo:
            require(low['same_order'],'violated low order')
        rows.append(dict(level=level,certified=int(same),certified_all_above=int(high is not None and level>=high),
                         certified_below=int(level<=lo),**top,**{'v_'+k:b for k,b in low.items()},
                         changed_previous=difference(p,past)['different_cells'] if past is not None else None))
        past=p
    flipped=list(reversed(rows))
    info=dict(a_gap=gap,ideal_generic=2./gap if gap>0 else None,
              floor_v=lo,all_above_an_set=high,all_above_an_order=high_full,
              observed_v_order=_suffix_level(flipped,'v_same_order'),
              observed_v_set=_suffix_level(flipped,'v_same_set'),
              observed_an_set=_suffix_level(rows,'same_set'),observed_an_order=_suffix_level(rows,'same_order'))
    return info,rows,anchors


def perform(job,stamp,normal):
    import torch
    from safetensors.torch import load_file
    from features6 import normalize,tensor_hash
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    start=time.process_time()
    ds,cat,ids=job
    folder,meta_sha=bank_source(ds,cat,stamp)
    bank=load(folder/'bank.json')
    refs=cohort(ds,'cal')[0][cat]
    require(hashfile(folder/'bank.json')==meta_sha and bank['protocol']==stamp and
          bank['keyset']==keyset(refs) and hashfile(folder/'bank.safetensors')==bank['sha256']
          and len({v['group_id'] for v in refs})==len(refs),'bank order')
    t=defaultdict(list)
    with torch.inference_mode():
        merger=load_file(str(folder/'bank.safetensors'),device='cpu')['merger']
        require(tensor_hash(merger)==bank['tensors']['merger']['sha'],'frozen inputs')
        x=normalize(merger).view(len(refs),576,-1)
        for j,ref in enumerate(ids):
            s=refs[j]
            q=read_row(ref)
            require(q['run']==normal['run'] and q['experiment']==normal['stamp']
                   and q['excluded']==j and q['library']==bank['sha256'] and q['image']==s['sha256']
                   and q['membership']==keyset(refs[:j]+refs[j+1:]) and s['official']=='train' and not s['gold']
                   and all(q[k]==s[k] for k in ('source','split','category','id','group_id')),'identity')
            a=unpack(q['maps']['a0'])
            gram=(x[j]@x[j].T).numpy()
            info,scan,anchors=analyze(gram,a,q['outputs'])
            label=dict(dataset=ds,category=cat,id=s['id'],image=j)
            t['bounds'].append(dict(**label,row_sha256=ref['sha'],**info))
            t['scan'].extend(dict(**label,**r) for r in scan)
            t['anchors'].extend(dict(**label,**r) for r in anchors)
    return ds+'/'+cat,t,time.process_time()-start


def run(workers,verify,smoke):
    import torch
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and not (smoke and verify),'CPU only')
    stamp=install()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    normal=load(run_dir(NORMAL)/'accepted.json')
    index=load(run_dir(NORMAL)/'index.json')
    require(normal['index_sha256']==hashfile(run_dir(NORMAL)/'index.json') and
            len(index)==normal['images']==876,'normal index')
    jobs=[]
    for d in DS:
        for cat,refs in sorted(cohort(d,'cal')[0].items()):
            jobs.append((d,cat,[index[f'{d}/{cat}/{i}'] for i in range(1 if smoke else len(refs))]))
            if smoke:
                break
    code=('weight_path.py','test_weight_path.py','WEIGHT.md','limit_path.py','../../routes.py',
          '../../routes.cpp','../../features6.py','../../contract6.py')
    hashes={k:hashfile(DIR/k) for k in code}
    kernel=routes.prepare_kernel()
    scope=dict(archive=stamp,normal=hashfile(run_dir(NORMAL)/'accepted.json'),index=normal['index_sha256'],
          files=hashes,levels=list(LEVELS),checksum=hashfile(kernel),k=K,numpy=np.__version__,torch=str(torch.__version__))
    if not smoke:
        folder=run_dir(NAME) if verify else allocate(NAME,[run_dir(k).name for k in ('banks',NORMAL)],design=scope)
        require(load(folder/'config.json')['scope']==dict(design=scope),'version')
    start,cpu=time.time(),time.process_time()
    cost=0.
    result=defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork')) as pool:
        for cat,rows,seconds in pool.map(partial(perform,stamp=stamp,normal=normal),jobs,chunksize=1):
            for name,v in rows.items():
                result[name].extend(v)
            cost+=seconds
            print('processed',cat,len(rows['bounds']),seconds,flush=True)
    n=3 if smoke else 876
    require(len(result['bounds'])==n and len(result['scan'])==n*len(LEVELS) and
            len(result['anchors'])==3*n and hashes=={k:hashfile(DIR/k) for k in code}
            and hashfile(kernel)==scope['checksum'],'incomplete simulation')
    if smoke:
        print(result['bounds'])
    else:
        raw={k:checked_csv(folder/(k+'.csv'),v,verify) for k,v in result.items()}
        pub={k:checked_csv(DIR/'results'/('weight_'+k+'.csv'),list(_summaries(result[k],keys)),verify)
               for k,keys in [('bounds',()),('anchors',('arm',)),('scan',('level',))]}
        rec=dict(scope=scope,raw=raw,public=pub,rows=n)
        if not verify and not (folder/'accepted.json').exists():
            put(folder/'accepted.json',rec)
        require(load(folder/'accepted.json')==rec,'certificate drift')
        print('accepted',folder.name,digest(rec),flush=True)
    print('wall',time.time()-start,'cpu',time.process_time()-cpu,'worker',cost,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--workers',type=int,choices=range(1,9),default=5)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    run(args.workers,args.verify,args.smoke)
