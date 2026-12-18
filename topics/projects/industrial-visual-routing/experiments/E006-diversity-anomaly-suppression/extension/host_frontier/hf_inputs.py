"""P26 common readouts. No access to a query label from the gate or either endpoint."""
from itertools import permutations
import math
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'switch_effects'))
import se_cases as se
from se_cases import (p,pr,s,w,scan,g,DS,SIGNALS,install,hashfile,load,run_dir,digest,require,
           csv_rows,checked_csv,V,M,K,ev,R,AUTH,allocate,REF)
from common6 import keyset

ARMS=tuple(s.b.ARMS)
OLD=tuple((r['low'],r['high'])for r in g.PROBES.values() if r['low'] in ARMS and r['high'] in ARMS)
STALE=set(OLD)
PAIRS=OLD+tuple(v for v in permutations(ARMS,2) if v not in STALE)
NUM={k:j for j,k in enumerate(PAIRS)}
IDS=np.array([(ARMS.index(k),ARMS.index(v))for k,v in PAIRS],np.int32)
BATCH=96
CHUNKS=tuple((a,min(a+BATCH,len(PAIRS)))for a in range(0,len(PAIRS),BATCH))
ROOT=R/'extension/host_frontier'
LOCK=ROOT/'protocol.json'
OUT=HERE/'results'
DEN={V:722,M:123,K:8}
STEMS=('input','gain')
TOL=ev.TOL
EPS=ev.EPS
require(len(OLD)==8434 and len(ARMS)==225 and len(PAIRS)==len(NUM)==50400 and len(CHUNKS)==525,
        'P26 membership')


def family(k):
    i=ARMS.index(k)
    if k in g.GRID:
        return 'grid'
    if k in REF:
        return 'earlier_control' if k not in s.b.p5.ARMS else 'challenger'
    if i<58:
        return 'initial'
    if i<109:
        return 'extra_axis'
    return 'bridge'


def catalog():
    out=[]
    for i,(a,b) in enumerate(PAIRS):
        old=g.NAMES.get((a,b),'')
        row=dict(index=i,arm=f'HF{i+1:05d}',low=a,high=b,left=ARMS.index(a),right=ARMS.index(b),
            low_family=family(a),high_family=family(b),reverse=NUM[b,a],p23=old,
            changes=g.PROBES[old]['changes']if old else '')
        out.append(row)
    return out


def parents():
    return tuple(sorted(set((*pr.pr.parents(),*(pr.pr.name(k) for k in SIGNALS),
                        *(f'pressure-grid-{d}'for d in DS)))))


def load_products(ds,arms,reader=w.read):
    c,z,u=reader(ds,'cal')
    q,r,x=reader(ds,'test')
    require(len({s['id']for s in c+q})==len(c)+len(q) and
       not {t['group_id']for t in c}&{t['group_id']for t in q} and not any(t['gold']for t in c),
       'calibration/test identity')
    for col in (u,x):
        require(set(arms)<=set(col) and set(REF)<=set(col),'missing response')
    both=tuple(dict.fromkeys((*arms,*REF)))
    cal=np.stack([u[a]for a in both],axis=-1)
    obs=np.stack([x[a]for a in both],axis=-1)
    for block in (cal,obs):
        require(block.dtype==np.float64 and np.all(np.isfinite(block)),'response precision')
        p.resolution(block,ds)
    a=np.stack([z[k]for k in SIGNALS],axis=-1)
    b=np.stack([r[k]for k in SIGNALS],axis=-1)
    label=np.array([0 if not s['gold']else 1 if s.get('micro',False) else 2 for s in q],np.int8)
    cats=sorted({m['category']for m in c})
    require(cats==sorted({m['category']for m in q}) and (label==1).sum()==DEN[ds],'test inventory')
    originals={}
    for k in cats:
        i=np.flatnonzero([m['category']==k for m in c])
        j=np.flatnonzero([m['category']==k for m in q])
        originals[k]=(a[i],b[j],label[j],cal[i],obs[j],None,i,j)
    info=dict(cal=keyset(c),test=keyset(q),arm_count=len(arms),columns=list(both),cats=cats)
    return originals,info


def rounded(items):
    return {k:(a,b,y,p.merge(c),p.merge(x),None,i,j)
                      for k,(a,b,y,c,x,t,i,j) in items.items()}


def static(ds,items,names):
    idx=[names.index(a)for a in REF]
    rows=[]
    for k,(_,_,y,c,x,_,_,_) in items.items():
        cut=np.sort(c,axis=0)[(95*len(c)+99)//100-1]
        cols=scan.th.metrics(x.T,cut,y)
        scale=scan.th.metrics(p.merge(x.T),p.merge(cut),y)
        jobs=[cols[:,:3]]
        for offset in (-1.e-6,1.e-6):
            alarm=x>cut+offset
            jobs.append(np.stack([alarm[y==1].sum(0),alarm[y==0].sum(0)],axis=1))
            require(np.array_equal(alarm,p.merge(x)>=p.merge(cut)if offset<0 else
                                p.merge(x)>p.merge(cut)),'threshold resolution')
        counts=np.concatenate(jobs,axis=1)
        require(np.array_equal(scale[:,:2],counts[:,5:]),'merged strict')
        rows.append(np.column_stack((counts,cols[:,3:],scale[:,3:])))
    data=np.stack(rows)
    combined=data.sum(0)
    combined[:,[7,8,10,11]]/=len(items)
    combined[:,[9,12]]/=DEN[ds]
    require(np.isfinite(combined).all(),'static controls')
    m=combined[idx]
    ref=dict(alarm=m[:,[0,1,5,6,3,4]].reshape(len(idx),3,2).transpose(1,2,0),
         auc=m[:,[7,10]].T,ap=m[:,[8,11]].T,iso=m[:,9],omission=data[:,idx][:,:,[0,1,7]])
    return combined,ref


def validate_static(d,data,ref):
    old=p.controls(d)
    for key in ('alarm','auc','ap'):
        require(np.allclose(ref[key],old[key],rtol=0.,atol=TOL),'control '+key)
    known=ev.controls(d)
    require(np.allclose(ref['iso'],known['iso'],rtol=0.,atol=TOL),'control 5%')
    ids=set(ARMS)
    q=ev.table(d,'quality',ids)
    c=ev.table(d,'check',ids)
    proof=run_dir('pressure-grid-'+d)
    path=proof/'alarms.npy'
    require(hashfile(path)==load(proof/'accepted.json')['files']['alarms'],'P22 alarms')
    heights=np.load(path,mmap_mode='r').sum(0)
    found=np.array([int(q[k]['index'])for k in ARMS])
    require(all(q[k]['index']==c[k]['index'] for k in ARMS),'P22 identity')
    base=np.column_stack([heights[1].T[found],heights[0,:2].T[found],heights[2,:2].T[found],
                          np.array([[float(q[k]['auroc']),float(q[k]['ap']),float(c[k]['micro_at_05'])]
                             for k in ARMS])])
    require(np.allclose(data[:len(ARMS),:10],base,atol=TOL,rtol=0),'P22 endpoints')


def exact_base(items,columns):
    require(len(items)==1,'KSDD2')
    _,risk,y,_,x,_,_,order=next(iter(items.values()))
    require(np.array_equal(order,np.arange(len(y))),'K order')
    truth=y>0
    divider=math.lcm(*range(1,len(y)+1))
    weights=[0]+[divider//i for i in range(1,len(y)+1)]
    ref=[ev.num(x[:,columns.index(k)],truth,weights) for k in REF]
    return truth,risk,x,weights,ref,int(truth.sum())*divider


def axes(items):
    out={}
    for j,k in enumerate(SIGNALS):
        native={d:scan.axis(items[d],j) for d in DS}
        z=np.unique(np.concatenate(list(native.values())))
        require(len(z)==16400 and z[-1]==np.inf,'state space')
        ix={d:np.searchsorted(native[d],z)for d in DS}
        out[k]=(z,native,ix)
    return out


def evidence():
    original,meta,scaled,ref,fixed={},{},{},{},{}
    stamp=pr.pr.check()
    for d in DS:
        original[d],meta[d]=load_products(d,ARMS)
        scaled[d]=rounded(original[d])
        fixed[d],ref[d]=static(d,original[d],meta[d]['columns'])
        validate_static(d,fixed[d],ref[d])
    grids=axes(original)
    historical={}
    for name,(z,native,ix)in grids.items():
        root,rec,shared,prior,where=pr.signed(name,stamp)
        require(np.array_equal(shared,z) and all(np.array_equal(native[d],prior[d])for d in DS),
              'P23 axes')
        historical[name]=(root,rec)
    ctx=(exact_base(original[K],meta[K]['columns']),exact_base(scaled[K],meta[K]['columns']))
    for mode,x in enumerate(ctx):
        require(np.max(abs(np.asarray([v/x[5]for v in x[4]])-ref[K]['ap'][mode]))<TOL,'K exact')
    return original,scaled,meta,fixed,ref,grids,historical,ctx


if __name__=='__main__':
    install()
    data=evidence()
    print(len(catalog()),len(CHUNKS),{d:data[3][d].shape for d in DS})
