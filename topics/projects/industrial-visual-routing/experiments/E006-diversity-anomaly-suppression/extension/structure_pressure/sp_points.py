"""P35 raw measurement at every product and role, with matched leave-one-product-out comparisons."""
from argparse import ArgumentParser
import os,time
import numpy as np
import sp_outcomes as paired
from sp_outcomes import ix,DS,REF,LABELS,NR,ROOT,HERE,draw,pp,require,digest,hashfile,run_dir,load,s,pos

native=ix.prior.private_stage('te_points')
K=pos.K
TOL=1e-14
DEST=ROOT/'points'
METRICS=('micro','fp','tp','inclusive_micro','inclusive_fp','strict_micro','strict_fp','auc','ap','micro05',
         'rounded_auc','rounded_ap','rounded_micro05')
NUMBERS=('observed','single_delete','against','against_delete','anchor_delete','against24','all_delete','strong')


def inputs(d):
    return dict(index=hashfile(run_dir(ix.tag(d))/'accepted.json'),
       outcomes=hashfile(run_dir(paired.tag(d))/'accepted.json'),plan=ix.check(),
       code=hashfile(__file__),point_python=hashfile(native.HERE/'te_points.py'),point_cpp=hashfile(native.HERE/'te_points.cpp'),
       categories=load(run_dir(ix.tag(d))/'accepted.json')['categories'],
       columns=list(METRICS),roles=list(LABELS),tolerance=TOL,den=pos.h.hf.DEN[d])


def wins(d,values,target):
    if d==K:
        return values[...,2]>target[...,2]
    return (values[...,0]>target[...,0])&(values[...,1]<=target[...,1])&(values[...,2]-target[...,2]>=-TOL)


def batch(d,local,prepared,omissions):
    n,r=local.shape[1:3]
    observed=draw.point_summary(local.reshape(len(local),n*r,14),pos.h.hf.DEN[d]).reshape(n,r,13)
    left=observed[:,:1,[0,1,7 if d!=K else 8]]
    roles=observed[:,:,[0,1,7 if d!=K else 8]]
    base=prepared[:,[0,1,7 if d!=K else 8]]
    ref=np.array([base[:,0].max(),base[:,1].min(),base[:,2].max()])
    raw=wins(d,roles,ref)
    over=wins(d,left,roles)
    under=wins(d,roles,left)
    strong=np.zeros((n,r),bool)
    if d==K:
        diff=lower=np.empty((n,r,0),np.float64)
        omit=np.empty((n,r,0),np.int8)
        other=np.zeros_like(strong)
    else:
        detail=local[:,:,:,[0,1,7]]
        remaining=detail.sum(0,keepdims=True)-detail
        remaining[...,2]/=len(local)-1
        margin=(remaining-omissions[:,None,None,:])*np.array([1.,-1.,1.])
        lower=margin.min(0)
        other=wins(d,remaining,omissions[:,None,None,:]).all(0)
        strong=other&(lower[...,0]>=2)&(lower[...,1]>=1)
        delta=(remaining[:,:,:1]-remaining)*np.array([1.,-1.,1.])
        diff=delta.min(0)
        omit=(wins(d,remaining[:,:,:1],remaining).astype(np.int8)-
              wins(d,remaining,remaining[:,:,:1]).astype(np.int8)).transpose(1,2,0)
    return dict(observed=observed,single_delete=lower,against=over.astype(np.int8)-under.astype(np.int8),
                against_delete=omit,anchor_delete=diff,against24=raw,all_delete=other,strong=strong)


def run(d,verify):
    now=time.monotonic()
    params=inputs(d)
    rec,x=ix.read_index(d)
    _,old=paired.read(d,('observ',))
    _,_,_,parts=ix.library(d)
    target=DEST/d
    target.mkdir(exist_ok=True,parents=True)
    tables=[]
    files={}
    for j,part in enumerate(parts):
        key='product%02d'%j
        values=native.ProductPoints.prepare(part).evaluate(x['code%02d'%j])
        require(np.isfinite(values).all(),'product readout')
        files[key]=s.rs.stable_array(target/(key+'.npy'),values,verify)
        tables.append(values)
    refs,omissions=native.refs(tables,x['index'],pos.h.hf.DEN[d],d!=K)
    files['controls']=s.rs.stable_array(target/'controls.npy',refs,verify)
    n=rec['paths']
    idx=x['index'][:,len(REF):].reshape(len(parts),n,NR)
    data={}
    error=0.
    for a in range(0,n,1024):
        b=min(n,a+1024)
        local=np.stack([t[idx[j,a:b]] for j,t in enumerate(tables)])
        q=batch(d,local,refs,omissions)
        values=q['observed']
        require(np.isfinite(values).all() and q['against24'][:,0].all() and
                (d==K or q['all_delete'][:,0].all()),'W raw full or omissions failed')
        if d!=K:
            require(np.array_equal(values[:,:,:2],old['observ'][a:b,:,:2]),'P35 alarm identity')
        gap=np.max(np.abs(values[:,:,8 if d==K else 7]-old['observ'][a:b,:,2]),initial=0.)
        error=max(error,float(gap))
        require(error<=1e-12,'P35 ranking identity')
        for key,v in q.items():
            if key not in data:
                data[key]=np.empty((n,*v.shape[1:]),v.dtype)
            data[key][a:b]=v
    for key,v in data.items():
        files[key]=s.rs.stable_array(target/(key+'.npy'),v,verify)
    require(inputs(d)==params,'changed P35 sources')
    s.rs.fixed(target/'accepted.json',dict(inputs=params,files=files,paths=n,dataset=d,delta=error),verify)
    print('accepted',d,verify,n,error,data['against24'].sum(0).tolist(),round(time.monotonic()-now,2),flush=True)


def read(d,fields=NUMBERS):
    folder=DEST/d
    rec=load(folder/'accepted.json')
    require(rec['inputs']==inputs(d) and rec['dataset']==d,'P35 raw points')
    return rec,draw.reopen(folder,{k:rec['files'][k]for k in fields})


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('dataset',choices=DS)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU')
    pos.install()
    run(args.dataset,args.verify)
