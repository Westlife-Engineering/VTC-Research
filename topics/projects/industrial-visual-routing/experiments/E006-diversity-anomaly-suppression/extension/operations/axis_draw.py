"""Paired whole-group bootstrap with exact, cross-configuration sharing inside a product."""
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np

from axis_fold import NREF
from common6 import require,load,hashfile,digest,run_dir
from stats_bootstrap6 import (REPS,SEED,BATCH,groups_for,row_weights,product_estimates)
from route_statistics import fixed,stable_array,load_part

TILE=128
DRAWS=REPS+1
FIELDS=('best24','best21','AP192','pass_micro','pass_fp','pass_auc','only_fp','single_min')
SHARED=None


def reset():
    return tuple(map(np.random.default_rng,np.random.SeedSequence(SEED).spawn(2)))


def state_order(parts,reps=REPS):
    """Advance by the original layout of every category, including the unresampled row."""
    rc,rt=reset()
    checkpoints=[]
    for item in parts:
        checkpoints.append((rc.bit_generator.state,rt.bit_generator.state))
        a=groups_for(item.calgroups,np.zeros(item.n,np.int8))
        b=groups_for(item.testgroups,item.y)
        for start in range(0,reps+1,BATCH):
            end=min(start+BATCH,reps+1)
            row_weights(a,rc,start,end)
            row_weights(b,rt,start,end)
    return checkpoints


def estimates(part,codes,states,ksdd,reps=REPS):
    scores=part.recover(codes)
    cal,test=scores[:part.n],scores[part.n:]
    pos=(95*part.n+99)//100-1
    cut=np.partition(cal,pos,axis=0)[pos]
    rc,rt=reset()
    rc.bit_generator.state,rt.bit_generator.state=states
    raw=product_estimates(cal,test,part.y,part.calgroups,part.testgroups,cut,reps,rc,rt)
    merge=lambda v:np.rint(8*v)/8.
    c,t,h=map(merge,(cal,test,cut))
    a,b=reset()
    rounded=product_estimates(c,t,part.y,part.calgroups,part.testgroups,h,0,a,b)
    inclusive=t>=h
    detail=np.column_stack((raw.counts[0,:,:3],
            inclusive[part.y==1].sum(0),inclusive[part.y==0].sum(0),rounded.counts[0,:,:2],
            raw.auroc[0],raw.ap[0],raw.counts[0,:,3],rounded.auroc[0],rounded.ap[0],
            rounded.counts[0,:,3],cut))
    rank=np.ascontiguousarray((raw.ap if ksdd else raw.auroc).T)
    require(np.isfinite(rank).all()and np.isfinite(detail).all(),'non-finite product value')
    result={'detail':detail,'rank':rank}
    if not ksdd:
        counts=raw.counts[:,:,:2].transpose(1,0,2)
        result['alarms']=np.ascontiguousarray(counts,dtype=np.uint16)
        require(np.array_equal(counts,result['alarms']),'count precision')
    return result


def publish(path,arrays,verify):
    return {key:stable_array(path/(key+'.npy'),value,verify)for key,value in arrays.items()}


def reopen(path,files):
    out={}
    for key,proof in files.items():
        p=path/(key+'.npy')
        require(hashfile(p)==proof,'array digest '+str(p))
        out[key]=np.load(p,mmap_mode='r',allow_pickle=False)
    return out


def work(block):
    i,start,stop=block
    parts,codes,states,folder,base,ksdd,verify=SHARED
    path=folder/'products'/f'{i:02}'/f'{start:07}'
    meta=dict(stamp=base,index=i,first=start,stop=stop)
    if not verify and (path/'accepted.json').exists():
        rec=load(path/'accepted.json')
        require(rec['spec']==meta,'product metadata')
        reopen(path,rec['files'])
    else:
        v=estimates(parts[i],codes[i][start:stop],states[i],ksdd)
        files=publish(path,v,verify)
        fixed(path/'accepted.json',dict(spec=meta,files=files),verify)
    return block,hashfile(path/'accepted.json')


def pool_map(fn,tasks,workers):
    if workers==1:
        yield from map(fn,tasks)
    else:
        with mp.get_context('fork').Pool(workers)as pool:
            yield from pool.imap_unordered(fn,tasks,chunksize=1)


def stream(parts,codes,folder,stamp,ksdd,workers,verify):
    global SHARED
    require(SHARED is None,'clean product workers')
    states=state_order(parts)
    SHARED=parts,codes,states,folder,stamp,ksdd,verify
    blocks=[(i,j,min(j+TILE,len(x)))for i,x in enumerate(codes)for j in range(0,len(x),TILE)]
    blocks.sort(key=lambda b:(len(parts[b[0]].seq)*(b[2]-b[1])),reverse=True)
    start=time.time()
    marks={}
    try:
        for j,(key,receipt)in enumerate(pool_map(work,blocks,workers),1):
            marks[key]=receipt
            if j%20==0 or j<=2 or j==len(blocks):
                print('product estimates',j,len(blocks),key,round(time.time()-start,1),flush=True)
    finally:
        SHARED=None
    require(len(marks)==len(blocks),'all bootstrap products')
    tree={f'{i:02}/{j:07}':marks[i,j,k]for i,j,k in sorted(blocks)}
    return tree


def load_products(folder,stamp,codes,marks,ksdd):
    # Read only the required full draw metrics. All thirteen point metrics are rechecked separately.
    seen=set()
    tables=[]
    for i,x in enumerate(codes):
        data={'rank':np.empty((len(x),DRAWS)), 'detail':np.empty((len(x),14))}
        if not ksdd:
            data['alarms']=np.empty((len(x),DRAWS,2),np.uint16)
        for a in range(0,len(x),TILE):
            b=min(a+TILE,len(x))
            key=f'{i:02}/{a:07}'
            path=folder/'products'/key
            rec=load(path/'accepted.json')
            require(rec['spec']==dict(stamp=stamp,index=i,first=a,stop=b)and
                  hashfile(path/'accepted.json')==marks[key] and set(rec['files'])==set(data),'draw receipt')
            seen.add(key)
            for k,v in reopen(path,rec['files']).items():
                require(v.shape==data[k][a:b].shape and v.dtype==data[k].dtype,'draw block shape')
                data[k][a:b]=v
        tables.append(data)
    require(set(marks)==seen,'all product draws')
    return tables


def point_summary(details,den):
    out=np.sum(details[:,:,:13],axis=0)
    out[:,[7,8,10,11]]/=len(details)
    out[:,[9,12]]/=den
    return out


def minimum(details,controls):
    total=details[:,:,[0,1,7]].sum(axis=0)
    left=total[None,:,:]-details[:,:,[0,1,7]]
    left[:,:,2]/=len(details)-1
    margin=(left-controls[:,None,:])*np.array([1,-1,1])
    return np.min(margin,0)


def verify_points(t,d,tables,index,expected,least):
    """Every selected point against the separately signed dense original scan, including omissions."""
    def lookup(x):
        return np.stack([a['detail'][col]for a,col in zip(tables,x,strict=True)])
    base=lookup(index[:,:NREF])
    den=t.hf.DEN[d]
    ref=point_summary(base,den)
    if d!=t.K:
        areas=base[:,:,[0,1,7]]
        left=areas.sum(0)-areas
        controls=np.column_stack((left[:,:,0].max(1),left[:,:,1].min(1),left[:,:,2].max(1)/(len(tables)-1)))
    max_delta=np.zeros(2)
    for a in range(0,len(expected),8192):
        b=min(a+8192,len(expected))
        raw=lookup(index[:,NREF+a:NREF+b])
        point=point_summary(raw,den)
        diff=np.abs(point-expected[a:b])
        max_delta[0]=max(max_delta[0],diff.max())
        require(diff[:,:7].max()==0 and diff.max()<=t.TOL,'native raw and 1/8 mismatch '+str(diff.max(0)))
        if d!=t.K:
            err=np.abs(minimum(raw,controls)-least[a:b])
            require(err[:,:2].max()==0 and err.max()<=t.TOL,'product omission mismatch '+str(err.max(0)))
            max_delta[1]=max(max_delta[1],err.max())
    return ref,max_delta.tolist()


def gather(tables,cols,ksdd):
    """Keep the product summation order of stats_bootstrap6.aggregate."""
    rank=np.zeros((cols.shape[1],tables[0]['rank'].shape[1]),np.float64)
    if not ksdd:
        alarm=np.zeros((*rank.shape,2),np.int32)
    for t,idx in zip(tables,cols,strict=True):
        rank+=t['rank'][idx]
        if not ksdd:
            alarm+=t['alarms'][idx]
    rank/=len(tables)
    return (rank,)if ksdd else (alarm[:,:,0],alarm[:,:,1],rank)


def reference(d,labels):
    path=run_dir('tri-frontier-paired-'+d)
    rec=load(path/'accepted.json')
    cfg=rec['config']
    first=path/'batches'/'00000'
    require(hashfile(first/'accepted.json')==rec['batches']['0'] and cfg['arms'][:NREF]==list(labels)
       and cfg['seed']==SEED and cfg['repetitions']==REPS,'P29c signed comparison')
    stop=cfg['block']
    key=digest([digest(cfg),0,stop,*cfg['arms'][:stop]])
    v,_=load_part(first,key,True)
    return v[:,:,:NREF]


def compare(v,baseline):
    if len(v)==1:
        return v[0]>baseline[0]
    return (v[0]>baseline[0])&(v[1]<=baseline[1])&(v[2]-baseline[2]>=-1.e-14)


def extrema(ref,group):
    return tuple((np.min if i==1 else np.max)(val[group],axis=0)for i,val in enumerate(ref))


def compare_all(v,ref,labels):
    all_ctrl=extrema(ref,np.arange(len(labels)))
    host=extrema(ref,[j for j,v in enumerate(labels)if v not in ('DINO192','PC_MAP_1','PC_MAP_5')])
    joint=compare(v,all_ctrl)
    require(joint[:,0].all(),'observed selected state')
    each=np.stack([compare(v,base)[:,1:].sum(1)for base in zip(*ref,strict=True)],1)
    n=joint[:,1:].sum(1)
    if len(v)==1:
        facets=[np.full_like(n,-1)]*4
    else:
        k,f,r=v[0]>all_ctrl[0],v[1]<=all_ctrl[1],v[2]-all_ctrl[2]>=-1.e-14
        facets=[q[:,1:].sum(1)for q in (k,f,r,k&~f&r)]
    packed=np.packbits(joint[:,1:],axis=1)
    counts=np.column_stack((n,compare(v,host)[:,1:].sum(1),each[:,labels.index('AP192')],*facets,each.min(1)))
    require(np.all(counts[:,0]<=counts[:,1])and np.all(counts[:,0]<=counts[:,-1]),'comparison nesting')
    return counts.astype(np.int16),each.astype(np.int16),packed


def tally(pair):
    tables,cols,ref,labels,ksdd=SHARED
    first,stop=pair
    values=gather(tables,cols[:,first:stop],ksdd)
    return first,stop,compare_all(values,ref,labels)


def evaluate(t,d,index,owners,tables,workers):
    global SHARED
    ksdd=d==t.K
    ref=gather(tables,index[:,:NREF],ksdd)
    prior=reference(d,t.REF)
    for val,key in zip(ref,([4]if ksdd else [0,1,3]),strict=True):
        require(np.array_equal(val,prior[key].T),'P29c reference bootstrap '+str(key))
    cols=index[:,NREF+owners]
    n=len(owners)
    SHARED=tables,cols,ref,t.REF,ksdd
    pairs=[(i,min(i+TILE,n))for i in range(0,n,TILE)]
    out=(np.empty((n,len(FIELDS)),np.int16),np.empty((n,NREF),np.int16),np.empty((n,REPS//8),np.uint8))
    start=time.time()
    try:
        for j,(first,stop,vec)in enumerate(pool_map(tally,pairs,workers),1):
            for target,block in zip(out,vec,strict=True):
                target[first:stop]=block
            if j%200==0 or j==len(pairs):
                print('reduced',j,len(pairs),round(time.time()-start,2),flush=True)
    finally:
        SHARED=None
    require(np.array_equal(np.unpackbits(out[2],axis=1).sum(1),out[0][:,0]),'outcome checksum')
    return dict(zip(('counts','against','mask'),out,strict=True))
