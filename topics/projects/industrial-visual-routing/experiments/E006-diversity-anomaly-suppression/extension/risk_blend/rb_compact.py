"""Record decisions at every point, all counters and exact scores of hits, with hash replay of all ranks."""
from hashlib import sha256
import numpy as np
import rb_data as t
from rb_data import summary,co,DS,V,M,K,require,p,pr

EXTRA=('drop_fp','drop_both')
PANEL=(*summary.PANEL,*EXTRA)
FULL=PANEL.index('spare_iso_omit')
RAW=PANEL.index('raw')


def fingerprint(v):
    c=np.ascontiguousarray(v)
    require(not c.dtype.hasobject and c.dtype.itemsize<=8,'portable continuous digest')
    return dict(shape=list(c.shape),dtype=c.dtype.str,sha256=sha256(memoryview(c.ravel()).cast('B')).hexdigest())


def runs(x):
    index,val=p.compressed_runs(x)
    check=p.expand_runs(index,val,x.shape[:2])
    require(np.array_equal(check,x),'lossless projection')
    return index,val


def flags(f,ix):
    v=f['diagnoses'][:,-1]
    spare=v.copy()
    both=v.copy()
    numbers={}
    for d in (V,M):
        q=f[d+'_held']
        fail=~pr.rs.ok(q)
        mask=(fail.astype(np.uint16)@(1<<np.arange(q.shape[1],dtype=np.uint16)))
        numbers[d+'_missed']=mask
        weak=q.min(1)
        numbers[d+'_minimum']=weak[v]
        spare&=weak[:,1]>=1
        both&=(weak[:,1]>=1)&(weak[:,0]>=2)
    return np.column_stack((spare,both)),numbers


def compact(f,axes,ix,n):
    z=axes['joint']
    size=len(z)
    data=summary.compact(f,n,size)
    line,state=f['line'].astype(np.int32),f['state'].astype(np.int32)
    extra,out=flags(f,ix)
    spans=summary.spans(line,state,extra)
    spans[:,1]+=len(summary.PANEL)-2
    cuts=np.vstack((data['segments'],spans))
    counts=np.zeros((n,len(PANEL)),np.int32)
    events=np.zeros_like(counts)
    i,j,a,b=cuts.T
    np.add.at(counts,(i,j),b-a+1)
    np.add.at(events,(i,j),1)
    require(np.array_equal(counts[:,:-2],data['counts'])and np.array_equal(events[:,:-2],data['runs'])and
            np.array_equal(counts[:,-2:].sum(0),extra.sum(0))and np.all(counts[:,FULL]>=counts[:,-2]) and
            np.all(counts[:,-2]>=counts[:,-1]),'pressure subset')
    ordered,_,_=summary.validate(z,cuts,counts)
    require(ordered.max(initial=0)<65536,'interval width')
    for key in ('control','histogram','failed_omit','rules','retained'):
        out[key]=data[key].astype(np.uint16)
    out.update(counts=counts.astype(np.uint16),runs=events.astype(np.uint16),
               segments=ordered.astype(np.uint16),line=f['line'],state=f['state'])
    ii=np.arange(n)[:,None]
    fixed=axes['fixed']
    thresholds=np.zeros((n,len(fixed)),np.uint32)
    for j in range(len(PANEL)):
        for k,x in enumerate(fixed):
            a=ordered[(ordered[:,1]==j)&(ordered[:,2]<=x)&(x<=ordered[:,3]),0]
            thresholds[a,k]|=np.uint32(1<<j)
    out['fixed']=thresholds
    for d in DS:
        c,r=f[d+'_counts'],f[d+'_rank']
        out[d+'_step'],out[d+'_alarms']=runs(c)
        out[d+'_ranks']=r[line,ix[d][state]]
        out[d+'_fixed']=np.concatenate((c[ii,ix[d][fixed]],r[ii,ix[d][fixed]]),axis=-1)
        out[d+'_first']=f[d+'_first']
        out[d+'_values']=f[d+'_values']
    out['joint_first']=f['joint_first']
    out['joint_values']=f['joint_values']
    require(len(line)==counts[:,RAW].sum()and
        np.array_equal(f['diagnoses'][:,-1].sum(),counts[:,FULL].sum()),'all original winners')
    return out,{k:fingerprint(v)for k,v in f.items()}
