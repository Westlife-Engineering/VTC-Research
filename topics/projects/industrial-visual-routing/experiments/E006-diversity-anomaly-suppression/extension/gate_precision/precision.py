"""P23b matched sensitivity. No changes to the original risk or answer scores."""
import io
import math
from pathlib import Path
import sys
import time
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'gate_limits'))
import witness_run as w
from rebuild import pick
from witness_run import (DS,KEYS,SIGNALS,REF,ev,s,scan,g,p4,checked_csv,csv_rows,require,
                         run_dir,hashfile,load,digest,install)
from common6 import R,sha,publish
from authority import AUTH,allocate

BASE=R/'extension/gate_precision'
OUT=HERE/'results'
LOCK=BASE/'seal.json'
V,M,K=DS
PANEL=tuple(ev.GROUPS)
ALERT=('original','strict','inclusive')
RANK=('original','merged')
RULES=tuple(f'{x}_{y}_{z}' for x in ALERT for y in RANK for z in RANK)
ACTIVE=sorted(set(g.LEFT)|set(g.RIGHT))
RAW=1
STRICT=1<<7
INCLUSIVE=1<<11
BOTH=RAW|STRICT|INCLUSIVE
ALL=(1<<12)-1
BITS=np.array([1<<j for j in range(12)],dtype=np.uint16)
ALERT_TAG=tuple(sum(int(BITS[i]) for i in range(12) if i//4==j)for j in range(3))
AUC_TAG=tuple(sum(int(BITS[i]) for i in range(12) if (i//2)%2==j)for j in range(2))
AP_TAG=tuple(sum(int(BITS[i]) for i in range(12) if i%2==j)for j in range(2))


def merge(a):
    return np.rint(8*a)/8


def resolution(a,tag):
    error=np.abs(a-merge(a))
    require(np.isfinite(a).all() and error.max()<5.e-7,'resolution '+tag)
    return float(error.max())


def controls(d):
    inp=[pick(d,phase,()) for phase in ('cal','test')]
    c,q=inp
    y=np.array([bool(r['gold'])for r in q[0]])
    raw,w0,_=w.score(d,REF,*inp)
    smooth,w1,_=w.score(d,REF,*[(u,merge(a)) for u,a in inp])
    for cat in raw.cuts:
        require(all(smooth.cuts[cat][k]==merge(raw.cuts[cat][k])for k in REF),'threshold monotonicity')
    labels=np.array([0 if not r['gold'] else 1 if r.get('micro',False) else 2 for r in q[0]])
    cuts=np.array([[raw.cuts[r['category']][k]for k in REF]for r in q[0]])
    high=merge(q[1])>=merge(cuts)
    low=merge(q[1])>merge(cuts)
    require(np.array_equal(q[1]>cuts+1.e-6,low) and np.array_equal(q[1]>cuts-1.e-6,high),'control threshold')
    rows=np.stack([np.stack([r[labels==1].sum(0),r[labels==0].sum(0)])for r in (q[1]>cuts,low,high)])
    ref=ev.controls(d)
    require(np.array_equal(rows,ref['trigger'][[1,2,0]]) and np.allclose(
            ref['full'],w0[[0,1,3,4]],rtol=0,atol=1.e-14) and np.array_equal(w1[:2],rows[1]),'24 historical')
    return dict(alarm=rows,auc=np.stack([w0[3],w1[3]]),ap=np.stack([w0[4],w1[4]]),
             error=max(resolution(x[1],d)for x in inp),rounded=merge(q[1]),y=y)


def read_data():
    stamp=scan.check()
    screen=w.source()
    prior=p4.check()
    data={d:scan.inp.products(d,prior)for d in DS}
    refs={d:controls(d)for d in DS}
    audits=[]
    scaled={}
    for d in DS:
        prod={}
        for cat,(a,b,y,c,x,t,i,j) in data[d].items():
            audit=dict(dataset=d,product=cat,cal=len(i),test=len(j),roles=len(ACTIVE),
               cal_distance=resolution(c[:,ACTIVE],cat),test_distance=resolution(x[:,ACTIVE],cat),
               control_distance=refs[d]['error'])
            audits.append(audit)
            prod[cat]=a,b,y,merge(c),merge(x),merge(t),i,j
        scaled[d]=prod
    keys=scaled[K]
    require(len(keys)==1,'single K product')
    zc,zt,labels,_,x,_,_,order=next(iter(keys.values()))
    y=refs[K]['y']
    require(np.array_equal(order,np.arange(len(y))) and np.array_equal(y,labels>0),'KSDD2 order')
    lcm=math.lcm(*range(1,len(y)+1))
    scale=[0]+[lcm//i for i in range(1,len(y)+1)]
    base=[ev.num(a,y,scale)for a in refs[K]['rounded'].T]
    den=lcm*int(y.sum())
    require(np.max(np.abs(np.asarray([i/den for i in base])-refs[K]['ap'][1]))<ev.EPS,'K exact AP')
    ctx=y,zt,x,scale,base,den
    axes={name:ev.axis(name,stamp)for name in SIGNALS}
    return scaled,refs,screen,axes,ctx,audits


def compress(root,arrays,verify):
    """A deterministic ZIP of arrays, each numeric. Hash-gated and written at most once."""
    stream=io.BytesIO()
    np.savez_compressed(stream,**arrays)
    data=stream.getvalue()
    if not verify and not root.exists():
        root.parent.mkdir(parents=True,exist_ok=True)
        temp=root.with_name(f'.{root.name}.{time.time_ns()}')
        temp.write_bytes(data)
        temp.chmod(0o400)
        publish(temp,root)
    require(hashfile(root)==sha(data),'archive mismatch '+str(root))
    return sha(data)


def levels(ref,ct,rv,merged):
    score=np.stack([rv[:,:,0],merged[:,:,0]])
    alarms=ct[:,:,[0,1,5,6,3,4]].reshape(*ct.shape[:2],3,2).transpose(2,0,1,3)
    masks=np.empty((*ct.shape[:2],5),np.uint32)
    for i,(m,f) in enumerate(ref['alarm']):
        masks[:,:,i]=ev.masks(m,'gt')(alarms[i,:,:,0]) & ev.masks(f,'le')(alarms[i,:,:,1])
    for j,cuts in enumerate(ref['auc']):
        masks[:,:,3+j]=ev.masks(cuts-ev.TOL,'ge')(score[j])
    return masks


def pack(masks,d):
    tag=np.empty((len(PANEL),*masks.shape[:2]),np.uint16)
    for k,cut in enumerate(ev.GROUPS.values()):
        passed=(masks&cut)==cut
        a=np.zeros(masks.shape[:2],np.uint16)
        if d==K:
            for i,bit in enumerate(AP_TAG):
                np.bitwise_or(a,np.uint16(bit),out=a,where=passed[:,:,i])
        else:
            u=np.zeros_like(a)
            for i,bit in enumerate(ALERT_TAG):
                np.bitwise_or(u,np.uint16(bit),out=u,where=passed[:,:,i])
            for i,bit in enumerate(AUC_TAG):
                np.bitwise_or(a,np.uint16(bit),out=a,where=passed[:,:,3+i])
            a&=u
        tag[k]=a
    return tag


def compressed_runs(v):
    """Keep every value beginning a run. Always mark the first cell of every row."""
    retain=np.ones(v.shape[:2],bool)
    retain[:,1:]=(v[:,1:]!=v[:,:-1]).any(axis=2)
    start=np.flatnonzero(retain).astype(np.int32)
    return start,v[retain]


def expand_runs(starts,data,shape):
    require(len(starts)==len(data) and starts[0]==0,'run headers')
    lengths=np.diff(starts,append=np.prod(shape))
    require(lengths.min()>=1,'bad starts')
    return np.repeat(data,lengths,axis=0).reshape(*shape,-1)


def joined(modes,ix):
    result=modes[V][:,:,ix[V]].copy()
    for d in (M,K):
        result&=modes[d][:,:,ix[d]]
    return result


def analyze(sig,a,b,context,spot=True):
    data,refs,screen,axes,ctx,_=context
    name=SIGNALS[sig]
    store,rec,axis,grid,ix=axes[name]
    path,proof=w.piece(name,a,screen)
    outputs={}
    native={}
    coverage={}
    for d in DS:
        p=path/(d+'.npy')
        require(hashfile(p)==proof['files'][d],'P23 original bits')
        src=np.load(p,mmap_mode='r',allow_pickle=False)
        ct,rv=ev.native(store,rec,a,b,d)
        col=slice(a,b)
        prod={k:(l,t,y,c,x,v[col],i,j)for k,(l,t,y,c,x,v,i,j)in data[d].items()}
        counts,rank=scan.assemble(prod,g.LEFT[col],g.RIGHT[col],axis[d],sig,spot=spot)
        require(np.array_equal(ct[:,:,[5,6]],counts[:,:,:2]) and np.array_equal(ct[:,:,[3,4]],counts[:,:,3:5])
               and np.array_equal(counts[:,:,5:7],counts[:,:,:2]),'threshold invariants '+d)
        if d==K:
            alt,nt,nc=ev.exact_gate(refs[K]['ap'][1],rank[:,:,1],axis[d],a,sig,ctx)
            masks=np.stack((src,alt),axis=2)
            values=np.stack((rv[:,:,1],rank[:,:,1]),axis=2)
            coverage.update(ties=int(nt),changed=int(nc))
        else:
            masks=levels(refs[d],ct,rv,rank)
            require(np.array_equal(src,masks[:,:,0]&masks[:,:,3]),'P23 reference decision '+d)
            values=np.stack((rv[:,:,0],rank[:,:,0]),axis=2)
            outputs[d+'_alarms']=ct[:,:,[0,1,5,6,3,4]]
        outputs[d+'_rank']=values
        native[d]=pack(masks,d)
        starts,states=compressed_runs(masks)
        outputs[d+'_first']=starts
        outputs[d+'_values']=states
        require(np.array_equal(expand_runs(starts,states,src.shape),masks),'lossless masks')
    q=joined(native,ix)
    require(hashfile(path/'joint.npy')==proof['files']['joint'],'original joint')
    joint=np.load(path/'joint.npy',mmap_mode='r',allow_pickle=False)
    for i,k in enumerate(ev.GROUPS.values()):
        require(np.array_equal((q[i]&RAW)!=0,(joint&k)==k),'full mask '+name)
    outputs['joint_first'],outputs['joint_values']=compressed_runs(q.transpose(1,2,0))
    require(np.array_equal(expand_runs(outputs['joint_first'],outputs['joint_values'],joint.shape),
                    q.transpose(1,2,0)),'joint codec')
    coverage.update(full=int(np.count_nonzero(q[-1]&RAW)),states=int(joint.size),
                   strict=int(np.count_nonzero(q[-1]&STRICT)),inclusive=int(np.count_nonzero(q[-1]&INCLUSIVE)),
                   all_12=int((q[-1]==ALL).sum()))
    return outputs,coverage
