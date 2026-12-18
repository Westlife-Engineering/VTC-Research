"""Conditional paired intervals, simultaneous bands, worst-control margins and transitions."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from pr_run import (DS,s,REF,pi,hd,digest,load,hashfile,require,run_dir,checked_csv,p,tag,source,
                    ROOT,OUT,METRICS,RAW,REPS,check,keyset)
from pr_input import cohort

COMP=(*REF,'L','U','Bm','best24')
FAMILY=('controls','endpoints','shift')
STRATA=('normal','micro','other')
BANDS=('half95','oriented_bound','joint_lower')
ESTIMATES=('observed','lower','upper','strict','near')
PANEL=ROOT/'panels'
TOL=1.e-14
BLOCK=48


def receive(d,stamp):
    folder=run_dir(source(d))
    record=load(folder/'accepted.json')
    require(record['run']==folder.name and record['stamp']==stamp
      and record['config']==hashfile(folder/'config.json') and
      record['scores']==hashfile(folder/'answers.npz'),'answer receipt')
    cases=pi.rows()
    endpoints,names,idx=pi._columns(cases)
    require(record['columns']==list(names) and len(idx)==1488,'scope')
    v,b,cats=s.rs.read_draws(tag(d),d,names,stamp,[source(d)])
    q=cohort(d,'test')[1]
    require(keyset(q)==record['test'] and cats==record['categories'],'test order')
    y=np.array([0 if not u['gold']else 1 if u.get('micro',False)else 2 for u in q])
    product=np.array([cats.index(u['category'])for u in q])
    with np.load(folder/'answers.npz',allow_pickle=False)as f:
        alarm=f['test']>f['cuts'][product]
    require(np.array_equal(alarm[y==1].sum(0),v['micro_tp'][0]) and
       np.array_equal(alarm[y==0].sum(0),v['fp'][0]) and
       np.array_equal(alarm[y!=0].sum(0),v['tp'][0]),'alarm recovery')
    return cases,endpoints,names,idx,v,b,cats,alarm,y,product


def indices(cases,names,idx):
    pos={n:i for i,n in enumerate(names)}
    left,right,w=[np.array([pos[r[k]]for r in cases])for k in ('low','high','case')]
    bm=np.array([pos.get('BM'+r['case'][2:],-1)for r in cases])
    require(np.array_equal(np.flatnonzero(bm>=0),idx),'mean position support')
    against=np.column_stack((np.broadcast_to(np.arange(len(REF)),(len(w),len(REF))),left,right,bm))
    return w,against


def alerts(a,y,product,cats,w,against):
    out=np.zeros((len(cats),len(w),against.shape[1],3,4),np.int32)
    for i in range(len(cats)):
        for t in range(3):
            use=(y==t)&(product==i)
            size=use.sum()
            if size==0:
                continue
            x=a[use]
            v=x[:,w]
            for j,ref in enumerate(against.T):
                r=x[:,ref]
                up=np.count_nonzero(v&~r,axis=0)
                overlap=(v&r).sum(0)
                down=(r&~v).sum(0)
                out[i,:,j,t]=np.stack((size-overlap-up-down,up,down,overlap),axis=1)
    all_prod=out.sum(0)
    require(np.array_equal(all_prod.sum(-1),np.broadcast_to(np.bincount(y),
                     (len(w),against.shape[1],3))),'transition totals')
    out[:,against[:,-1]<0,-1]=-1
    return out


def orient(k):
    return -1 if k=='fp'else 1


def intervals(delta):
    q=np.quantile(delta[:,:,1:],[.025,.975],axis=2)
    return np.stack((delta[:,:,0],q[0],q[1],np.mean(delta[:,:,1:]>0,axis=2),
          np.mean(abs(delta[:,:,1:])<=TOL,axis=2)),axis=-1)


def rule(d,values):
    # Values are W minus opponent in the natural units of each metric.
    if d==hd.K:
        x=values['ap']
        return np.stack((x>0,x>TOL,x>=-TOL),-1)
    u=values['micro_tp']>0
    f=values['fp']<=0
    a=values['auroc']
    return np.stack((u&f&(a>=-TOL),u&f&(a>TOL),u&f&(a>=-TOL)),-1)


def bands(values,w,bases,idx,k):
    sign=orient(k)
    dev=(values[1:]-values[0])*sign
    target=dev[:,w]
    low=dev[:,:len(REF)].min(1)
    high=dev[:,:len(REF)].max(1)
    q0=(target.max(1)-low,high-target.min(1))
    l=target-dev[:,bases[:,-3]]
    u=target-dev[:,bases[:,-2]]
    q1=(np.maximum(l.max(1),u.max(1)),np.maximum(-l.min(1),-u.min(1)))
    avg=target[:,idx]-dev[:,bases[idx,-1]]
    q2=(avg.max(1),-avg.min(1))
    return np.array([[np.quantile(np.maximum(a,b),.95),np.quantile(a,1.-.05/7.)]for a,b in (q0,q1,q2)])


def estimate(d,cases,v,w,against,idx):
    stats=[]
    wins=[]
    for a in range(0,len(w),BLOCK):
        sl=slice(a,a+BLOCK)
        x={}
        margin=[]
        for k in METRICS:
            ref=v[k][:,:len(REF)]
            extreme=ref.min(1) if k=='fp' else ref.max(1)
            all_x=np.concatenate((v[k][:,against[sl]].transpose(1,2,0),
                                 np.broadcast_to(extreme[None,None,:],(len(w[sl]),1,REPS+1))),1)
            delta=v[k][:,w[sl]].T[:,None,:]-all_x
            a1=intervals(delta)
            if k=='fp':
                a1[:,:,3]=np.mean(delta[:,:,1:]<0,axis=2)
            margin.append(a1)
            if k in ('ap','micro_tp','fp','auroc'):
                x[k]=delta
        masks=rule(d,x)
        require(np.array_equal(masks[:,-1,:],masks[:,:len(REF)].all(1)),'envelope')
        require(np.all(masks[:,:24,0,0]),'original readout')
        wins.append(masks[:,:,1:].sum(2))
        stats.append(np.stack(margin,2))
    scores=np.concatenate(stats)
    passed=np.concatenate(wins)
    missing=against[:,-1]<0
    passed[missing,-2]=-1
    scores[missing,-2]=np.nan
    band=np.stack([bands(v[k],w,against,idx,k) for k in METRICS])
    # For the envelope use the band for all fixed comparisons, not the spread of the empirical maximum.
    family=np.array([0]*len(REF)+[1,1,2,0])
    half=band[:,family,0].T
    bound=band[:,family,1].T
    lower=scores[...,0]*np.array([orient(k)for k in METRICS])-bound
    widths=np.stack([np.broadcast_to(item,lower.shape)for item in (half,bound,lower)],-1)
    widths[missing,-2]=np.nan
    return dict(estimate=scores,wins=passed,common=widths,band=band)


def measure(d,stamp):
    cases,ends,names,idx,v,b,cats,alarm,y,product=receive(d,stamp)
    w,against=indices(cases,names,idx)
    result=estimate(d,cases,v,w,against,idx)
    changes=alerts(alarm,y,product,cats,w,against)
    total=changes.sum(0)
    delta=total[:,:,:,1]-total[:,:,:,2]
    active=against>=0
    require(np.array_equal(delta[:,:,1][active],result['estimate'][:,:-1,0,0][active])and
       np.array_equal(delta[:,:,0][active],result['estimate'][:,:-1,1,0][active])and
       np.array_equal(delta[:,:,1:].sum(-1)[active],result['estimate'][:,:-1,2,0][active]),'paired transitions')
    return dict(eligible=idx,positions=w,opponents=against,transitions=changes,
                values=np.stack([v[k][0]for k in METRICS],axis=1),
                products=np.stack([b[k]for k in RAW],axis=2),**result)


def meta(d,stamp):
    return dict(stamp=stamp,source=hashfile(Path(__file__)),dataset=d,
     receipts={k:hashfile(run_dir(k)/'accepted.json')for k in [source(d),tag(d)]},metrics=list(METRICS),
     per_product=list(RAW),comparison=list(COMP),estimate=list(ESTIMATES),bounds=list(BANDS),
     strata=list(STRATA),families=list(FAMILY))


def panel(d,stamp):
    rec=load(PANEL/(d+'.json'))
    path=PANEL/(d+'.npz')
    require(rec['spec']==meta(d,stamp)and hashfile(path)==rec['archive'],'P26c panel')
    with np.load(path,allow_pickle=False)as f:
        return {k:f[k]for k in f.files}


def main(d,verify):
    stamp=check()
    spec=meta(d,stamp)
    data=measure(d,stamp)
    h=p.compress(PANEL/(d+'.npz'),data,verify)
    require(meta(d,stamp)==spec and stamp==check(),'drift during measurement')
    s.rs.fixed(PANEL/(d+'.json'),dict(spec=spec,archive=h),verify)
    print(d,h,np.percentile(data['wins'][:,-1,0],[0,25,50,75,100])/REPS,flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('dataset',choices=DS)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    main(args.dataset,args.verify)
