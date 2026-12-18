"""Memory-bounded joint comparisons, with an independent P34 comparison on all retained rows."""
import ctypes as ct
from functools import lru_cache
import os,subprocess
from tempfile import TemporaryDirectory
import numpy as np
import fc_scan as s
from fc_scan import (h,p,ev,f,native,TOL,EPS,DS,V,M,K,WIDTH,REF,hashfile,digest,HERE,R,require)

SOURCE=HERE/'fc_panel.cpp'
LIMIT=2048


@lru_cache(maxsize=1)
def kernel():
    build=native.kernel()[1]
    info=dict(compiler=build['compiler'],flags=build['flags'],source=hashfile(SOURCE),version=build['version'])
    folder=R/'tmp/full-cube-kernel'
    lib=folder/(digest(info)+'.so')
    if not lib.exists():
        with TemporaryDirectory(dir=folder)as t:
            dest=lib.__class__(t)/'panel.so'
            subprocess.run([info['compiler'],*info['flags'],str(SOURCE),'-o',str(dest)],check=True)
            dest.chmod(0o500)
            try:os.link(dest,lib)
            except FileExistsError:require(hashfile(lib)==hashfile(dest),'coincident builds')
    fn=ct.CDLL(str(lib)).fc_panel
    fn.argtypes=[ct.c_int]*4+[ct.c_double]+[
         np.ctypeslib.ndpointer(dtype=d,flags=('ALIGNED','C_CONTIGUOUS'))for d in
         (np.int16,np.int16,np.float64,np.float64,np.float64,np.float64,np.uint32,np.float64,np.uint32,
          np.uint32,np.uint64)]
    fn.restype=ct.c_int
    return fn,dict(**info,binary=hashfile(lib))


def prepare(data):
    tags=[];base=[]
    for d in (V,M):
        ref=data.references[d]
        for mode in (0,2,1):
            for j,kind in enumerate(('gt','le')):
                tags.append(ev.masks(ref['alarm'][mode,j],kind)(np.arange(LIMIT)))
        base.extend(ref['auc']-TOL)
    base.extend(data.references[K]['ap'])
    ref=np.asarray(base)
    order=np.argsort(ref,axis=1,kind='stable')
    thresholds=np.take_along_axis(ref,order,axis=1)
    masks=np.zeros((6,25),np.uint32)
    masks[:,1:]=np.bitwise_or.accumulate(ev.BITS[order],axis=1)
    items=(np.stack(tags),thresholds,masks,np.array(list(ev.GROUPS.values()),np.uint32))
    require(items[0].shape==(12,LIMIT) and thresholds.shape==(6,24)and masks.shape==(6,25)and
            items[-1].shape==(3,), 'fast P40 control shapes')
    return items


def select(counts,ranking,triples):
    l,u,b=triples.astype(np.int64).T
    out={}
    for d in (V,M):
        v=np.column_stack([(z[0,l,u]+z[1,u,b])+z[2,b,l]for z in ranking[d]])
        out[d]=(counts[d][l,u,b],v)
    out[K]=np.column_stack([r[l,u,b]for r in ranking[K]])
    return out


def simple(data,groups,values,triples,cache):
    packed=None;raw=None;logs={}
    for d in (V,M):
        x,r=values[d]
        matrix=np.column_stack((x[:,:2],np.zeros(len(x),np.int16),x[:,2:]))
        m=p.levels(data.references[d],matrix[:,None,:],r[:,None,:1],r[:,None,1:])
        original=m[:,0,0]&m[:,0,3]
        tags=p.pack(m,d)[:,:,0]
        if raw is None:
            raw=original;packed=tags
        else:
            raw&=original;packed&=tags
    k=[]
    for j in range(2):
        decision,stats=s.k_decisions(data,groups[K][0],triples,values[K][:,j],j,cache[j])
        k.append(decision)
        logs['ties%d'%j],logs['changes%d'%j]=stats
    raw&=k[0]
    packed&=p.pack(np.column_stack(k)[:,None,:],K)[:,:,0]
    q=raw.astype(np.uint64)
    for j,tag in enumerate(ev.GROUPS.values()):
        require(np.array_equal((raw&tag)==tag,(packed[j]&1)>0),'P40 raw/control consistency')
        q|=packed[j].astype(np.uint64)<<(24+12*j)
    return q,logs


def segment(data,groups,counts,ranking,ready,lo,hi,tables,cache,rng,whole=False):
    start=lo*WIDTH*WIDTH
    n=(hi-lo)*WIDTH*WIDTH
    q=np.empty(n,np.uint64)
    require(kernel()[0](WIDTH,lo,hi,LIMIT,EPS,counts[V][lo:hi],counts[M][lo:hi],
            ranking[V],ranking[M],ranking[K][0][lo:hi],ranking[K][1][lo:hi],
            *tables,q)==0,'P40 decision kernel')
    # Any near tie, even if not a 24-way pass in floating point, enters the integer replay.
    uncertain=(q>>60)!=0
    match=np.flatnonzero(((q&ev.FULL)==ev.FULL)|uncertain)
    diag=np.arange(lo,hi)
    diag_idx=(diag-lo)*WIDTH*WIDTH+diag*WIDTH+diag
    spot=rng.integers(0,n,size=12)
    chosen=np.unique(np.r_[match,diag_idx,spot]) if not whole else np.arange(n)
    coords=s.coordinates(chosen+start)
    current=select(counts,ranking,coords)
    reference,stats=simple(data,groups,current,coords,cache)
    unsure=uncertain[chosen]
    require(np.array_equal(q[chosen[~unsure]],reference[~unsure])and
        all(stats['ties%d'%j]==np.count_nonzero(q&(1<<(60+j)))for j in range(2)),
        'fast comparison disagrees with P34 code')
    q[chosen[unsure]]=reference[unsure]
    require(not np.any(q>>60),'remove scratch bits')
    # Independent replay includes diagonal, random triples, AP ties and every raw survivor.
    arr,bits,error=s.proof(data,groups,ready,coords,((reference>>48)&p.ALL)==p.ALL,current)
    on_diag=np.searchsorted(chosen,diag_idx)
    for d in DS:
        v=arr[d][on_diag]; w=data.static[d][diag]
        require(np.array_equal(v[:,:7],w[:,:7]) and np.allclose(v[:,7:],w[:,7:],atol=TOL,rtol=0),
                'all static endpoint reads')
    raw=(reference&ev.FULL)==ev.FULL
    require(raw.sum()==np.count_nonzero((q&ev.FULL)==ev.FULL),'P40 raw coverage')
    return q,chosen[raw],{k:v[raw]for k,v in arr.items()},bits[raw],error,stats
