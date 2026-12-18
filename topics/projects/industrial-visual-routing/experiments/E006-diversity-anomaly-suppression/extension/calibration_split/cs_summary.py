"""P26d. Source-sensitive paired contrasts with all recalibrations and ordered substitutions."""
from argparse import ArgumentParser
import time
import numpy as np
import cs_run as c
from cs_run import (DS,s,hd,digest,load,hashfile,require,run_dir,checked_csv,p,pi,REF,
      METRICS,RAW,REPS,SEED,AUTH,allocate,R,ROOT,OUT,LOCK,MODES,prior,pr,cf,tag,span,check)
PANEL=ROOT/'panels'
COMPARE=('Bm','AP192','best24')
EST=('observed','p025','p975','mean','std','pass','reverse','zero','tie_break')
SPREAD=('fixed','cal','test','joint','interaction')
TOL=1e-14
FOCUS=(*pr.FOCUS,'HP00308','HP00558','HP01387','HP01477')
V,M,K=DS


def receive(d,stamp):
    root=run_dir(tag(d))
    info=load(root/'accepted.json')
    orig=load(run_dir(pr.source(d))/'accepted.json')
    require(info['run']==root.name and info['dataset']==d and info['stamp']==stamp and
            hashfile(root/'config.json')==info['config'] and
            info['columns']==orig['columns'] and info['products']==orig['categories'],'P26d scope')
    n=len(info['columns'])
    cats=info['products']
    parts=set()
    def row(kind,a,b):
        path=root/kind/f'{a:04d}.json'
        rec=load(path)
        key=str(path.relative_to(root))
        file=path.with_suffix('.npz')
        require(hashfile(path)==info['pieces'][key]and rec['dataset']==d and rec['kind']==kind
           and rec['first']==a and rec['stop']==b and rec['stamp']==stamp and
           hashfile(file)==rec['archive']and file.stat().st_size==rec['bytes'],'piece integrity')
        parts.add(key)
        return np.load(file,allow_pickle=False)
    values=np.empty((n,4,6,REPS+1),np.float64)
    for a,b in span(n):
        with row('bootstrap',a,b) as f:
            x=f['aggregate']
            require(np.array_equal(x[:,:3],f['per_product'].sum(0,dtype=np.int32)),'product totals')
            values[a:b]=x.transpose(3,0,1,2)
    group=[]
    for i in range(len(cats)):
        with row('hybrid',i,i+1)as f:
            group.append({k:f[k]for k in f.files})
    require(parts==set(info['pieces']),'unused block')
    g={k:np.stack([a[k]for a in group])for k in group[0]}
    return info,values,g


def score(d,x):
    # x shape (W,mode,metric,draw) in natural units W minus competitor
    q=x[...,1:]
    v=q*np.array([1,-1,1,1,1,1])[None,None,:,None]
    passes=v>0
    passes[:,:,1]=q[:,:,1]<=0
    passes[:,:,3]=q[:,:,3]>=-TOL
    obs=x[...,:1]
    inv=q*obs<0
    zero=q==0
    untie=(obs==0)&~zero
    bounds=np.quantile(q,[.025,.975],axis=-1)
    z=np.stack((obs[...,0],*bounds,q.mean(-1),q.std(-1),passes.sum(-1),
                 inv.sum(-1),zero.sum(-1),untie.sum(-1)),-1)
    diff=q[:,:,:3]
    h=diff[:,3]-diff[:,2]-diff[:,1]+diff[:,0]
    variability=np.concatenate([diff,h[:,None,:,:]],axis=1).std(-1)
    joint=passes[:,:,4]if d==K else passes[:,:,0]&passes[:,:,1]&passes[:,:,3]
    return z,joint.sum(-1),variability


def contrasts(d,values,old):
    ctrl=values[:24]
    extreme=ctrl.max(0)
    extreme[:,1]=ctrl[:,:,1].min(0)
    pos,valid=old['positions'],old['eligible']
    supported=old['opponents'][:,-1]>=0
    require(np.array_equal(np.flatnonzero(supported),valid),'eligibility')
    all_v=[]
    for j,key in enumerate(COMPARE):
        source=prior.COMP.index(key)
        arrays=[]
        for a,b in span(len(pos)):
            idx=slice(a,b)
            if key=='best24':
                base=extreme
            elif key=='AP192':
                base=values[REF.index(key)]
            else:
                base=values[old['opponents'][idx,source]]
            arrays.append(score(d,values[pos[idx]]-base))
        est,wins,spread=[np.concatenate(v)for v in zip(*arrays,strict=True)]
        valid=np.flatnonzero(supported) if key=='Bm'else np.arange(len(pos))
        require(np.array_equal(wins[valid,-1],old['wins'][valid,source,0])and
          np.allclose(est[valid,-1,:,:3],old['estimate'][valid,source,:,:3],atol=TOL,rtol=0),
          'P26c agreement '+key)
        require(np.all(spread[:,0]==0) and np.all(est[:,1,3:,4]<1.e-12),'draw invariants')
        if key=='Bm':
            est[~supported]=np.nan
            wins[~supported]=-1
            spread[~supported]=np.nan
        all_v.append((est,wins,spread))
    return dict(zip(('effects','passed','spread'),[np.stack(a,axis=1)
                   for a in zip(*all_v,strict=True)],strict=True))


def directional(d,g,old):
    count=g['counts']
    n=len(count)
    idx=old['eligible']
    require(np.all(g['eligible']==idx),'product support')
    denom=count[:,2].sum()
    require(denom==hd.hf.DEN[d],'micro denominator')
    q=g['scenarios']
    sh=g['shapley']
    diff=q[:,:,15]-q[:,:,0]
    scale=np.array([1,1,1,1./n,1./n,1./denom])
    combined=q.sum(0)*scale
    attr=sh.sum(0)*scale
    observed=old['estimate'][idx,-2,:,0]
    require(np.allclose(attr,cf.shapley(combined),rtol=0,atol=1e-12) and
        np.allclose(attr.sum(1),observed,atol=1e-12,rtol=0),'sum of contributions')
    out=dict(eligible=idx,hybrid=combined,attribution=attr,product_delta=diff,
             product_attribution=sh,counts=count)
    if n>1:
        r=np.repeat(scale[None,:],n,axis=0)
        r[:,3:5]=1./(n-1)
        r[:,5]=1./(denom-count[:,2])
        rem=(diff.sum(0)-diff)*r[:,None,:]
        omit_sh=(sh.sum(0)-sh)*r[:,None,None,:]
        require(np.allclose(rem,omit_sh.sum(2),rtol=0,atol=1.e-12),'delete-product additive')
        out.update(omitted=rem,omitted_attribution=omit_sh)
    else:
        out.update(omitted=np.empty((0,len(idx),6)),omitted_attribution=np.empty((0,len(idx),4,6)))
    return out


def bind(d,stamp):
    return dict(stamp=stamp,source=hashfile(__file__),inputs=hashfile(run_dir(tag(d))/'accepted.json'),
      prior=hashfile(prior.PANEL/(d+'.json')),dataset=d,metrics=list(METRICS),modes=list(MODES),
      estimates=list(EST),comparisons=list(COMPARE),variability=list(SPREAD),blocks=list(cf.BLOCKS),
      products=load(run_dir(tag(d))/'accepted.json')['products'])


def panel(d,stamp):
    meta=load(PANEL/(d+'.json'))
    path=PANEL/(d+'.npz')
    require(meta['spec']==bind(d,stamp) and hashfile(path)==meta['archive'],'P26d panel integrity')
    with np.load(path,allow_pickle=False)as f:
        return {k:f[k]for k in f.files}


def compute(d,verify):
    stamp=check()
    before=bind(d,stamp)
    start=time.time()
    old=prior.panel(d,load(LOCK)['design']['parent'])
    info,values,g=receive(d,stamp)
    require(np.array_equal(values[:,0,:,0],old['values']),'point rows')
    print('read',d,len(info['pieces']),time.time()-start,flush=True)
    data=directional(d,g,old)
    data.update(contrasts(d,values,old))
    key=p.compress(PANEL/(d+'.npz'),data,verify)
    require(before==bind(d,stamp)and stamp==check(),'source drift')
    s.rs.fixed(PANEL/(d+'.json'),dict(spec=before,archive=key),verify)
    print('P26d',d,verify,key,time.time()-start,flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('dataset',choices=DS)
    ap.add_argument('--verify',action='store_true')
    a=ap.parse_args()
    compute(a.dataset,a.verify)
