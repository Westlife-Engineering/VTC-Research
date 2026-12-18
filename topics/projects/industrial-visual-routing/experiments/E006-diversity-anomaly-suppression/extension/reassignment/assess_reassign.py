"""Validate all native responses. Separate the permutation and paired-bootstrap distributions."""
import argparse
import time
import numpy as np
from common6 import cohort, DS, hashfile, load, require, run_dir
from statistics6 import read_calibration
from verification.archived import install
import run_check as study
from run_check import ARMS, B, EXTRAS, KINDS, MODES, RESULT, SUB, SUBSET, tag, p, from_file
from draw_run import registered
import route_statistics as rs

NAME='reassign-assess-'
MEASURES=tuple(rs.METRICS)
require(MEASURES==p.metric.NAMES,'metric order')


def widths(i,j,k):
    target=f'{p.PATHS[i]}_{KINDS[k%3]}'
    keys=[f'{p.PATHS[i]}_{MODES[j]}_{KINDS[k]}_{u}' for u in range(1,SUBSET+1)]
    return [(target,1.),*((a,-1./SUBSET) for a in keys)]


def comparisons():
    families={}
    for k,key in enumerate(KINDS):
        terms=[]
        for i,j in SUB:
            terms.append((p.PATHS[i]+'_'+MODES[j],widths(i,j,k)))
        families[key]=terms
    split=[]
    for i,j in SUB:
        parts=[*widths(i,j,0),*((u,-w) for u,w in widths(i,j,2))]
        split.append((p.PATHS[i]+'_'+MODES[j],parts))
    families['beyond_only']=split
    cross=[]
    for high,low in ((13,14),(15,16),(17,18),(25,24)):
        for j,m in enumerate(MODES):
            for k,label in enumerate(KINDS):
                key=f'{p.PATHS[high]}-{p.PATHS[low]}_{m}_{label}'
                cross.append((key,[*widths(high,j,k),*((u,-w) for u,w in widths(low,j,k))]))
    families['direction']=cross
    return families


def pack(ds,cat,grid,meta,labels):
    layout=dict(dataset=ds,category=cat,n=len(labels),micro=int((labels==1).sum()),
                normal=int((labels==0).sum()),positive=int((labels>0).sum()))
    rows=[]
    require(np.isfinite(grid).all() and grid.shape==(len(SUB),len(KINDS),p.REPEATS+1,len(RESULT)),
            'permutation data')
    for h,(i,j) in enumerate(SUB):
        a=grid[h,0]
        count=a[:,RESULT.index('changed')]
        mean=count[1:].mean()
        row=dict(**layout,arm=p.PATHS[i],mode=MODES[j],
                 changed=mean,changed_fraction=mean/len(labels),changed_min=count[1:].min(),
                 changed_max=count[1:].max(),nontrivial=int(np.count_nonzero(count[1:])),
                 cross_gate=a[1:,RESULT.index('gate_changed')].mean(),
                 micro_changed=a[1:,RESULT.index('changed_micro')].mean(),
                 risk_difference=a[1:,RESULT.index('risk_abs')].mean()/(mean or 1.),
                 offset_difference=a[1:,RESULT.index('delta_abs')].mean()/(mean or 1.))
        for k in ('area','all_cells'):
            row[k+'_native']=a[0,RESULT.index(k)]
            row[k+'_shuffled']=a[1:,RESULT.index(k)].mean()
        for k in ('rescued','lost','gain_area_up','loss_area_down','alarms_changed'):
            row[k]=a[1:,RESULT.index(k)].mean()
        require(abs(row['rescued']-row['lost']-a[1:,0].mean()+a[0,0])<1.e-9,'transfers')
        if MODES[j] in ('joint','gate'):
            require(row['cross_gate']==0,'gate crossover despite stratum')
        meta.append(row)
        for k,kind in enumerate(KINDS):
            block=grid[h,k,:,:len(MEASURES)]
            delta=block[:1]-block[1:]
            lo,hi=np.quantile(delta,[.025,.975],axis=0)
            for t,name in enumerate(MEASURES):
                values=delta[:,t]
                rows.append(dict(dataset=ds,category=cat,arm=p.PATHS[i],mode=MODES[j],kind=kind,metric=name,
                    native=block[0,t],permuted=block[1:,t].mean(),delta=values.mean(),
                    permutation_low=lo[t],permutation_high=hi[t],permutation_std=values.std(ddof=1),
                    native_above=int((values>1.e-12).sum()),ties=int((np.abs(values)<=1.e-12).sum()),
                    total=len(values),active=row['nontrivial']))
    return rows


def complete(ds,q,info,raw,est,categories):
    folder=run_dir(tag('test',ds))
    totals=None
    local=[]
    metadata=[]
    labels=np.asarray([0 if not t['gold'] else 1 if t.get('micro') else 2 for t in q])
    require(set(categories)=={v['category'] for v in q},'unknown products')
    errors=[]
    for a,cat in enumerate(categories):
        ix,_=p.region(q,cat)
        matrix=from_file(folder,'measures-'+cat,info['certificates'])
        reference=np.stack([raw[k][a] for k in (*MEASURES[:-1],'micro_tp_at_05')],axis=1)
        totals=matrix.copy() if totals is None else totals+matrix
        err=check_rows(matrix,reference)
        errors.append(dict(dataset=ds,category=cat,error=err,rows=len(ARMS)-len(p.ALL)))
        local.extend(pack(ds,cat,matrix,metadata,labels[ix]))
    totals[:,:,:,3:5]/=len(categories)
    totals[:,:,:,5]/=(labels==1).sum()
    reference=np.stack([est[k][0] for k in MEASURES],axis=1)
    errors.append(dict(dataset=ds,category='ALL',error=check_rows(totals,reference),rows=len(ARMS)-len(p.ALL)))
    pooled=pack(ds,'ALL',totals,metadata,labels)
    return dict(checks=errors,conditional=pooled,local=local,movement=metadata)


def check_rows(matrix,ref):
    m=len(MEASURES)
    grid=matrix[:,:,1:SUBSET+1,:m].reshape(-1,m)
    delta=float(np.max(np.abs(grid-ref[B:])))
    for h,(i,j) in enumerate(SUB):
        for k in range(4):
            native=ref[len(p.ALL)+i*3+k%3]
            delta=max(delta,float(np.abs(matrix[h,k,0,:m]-native).max()))
    require(delta<1.e-10,'direct and analytic score mismatch')
    return delta


def assess(ds,mode,w,verify):
    now=time.time()
    install()
    stamp=study.check()
    parents=(tag('cal',ds),tag('test',ds))
    name=NAME+ds
    q,x,info=study.data('test',ds,stamp)
    where=run_dir(parents[0])/'cuts.json'
    require(info['cuts']==hashfile(where),'unsealed controls')
    frozen=read_calibration(where)
    if mode!='tables':
        q0,x0,_=study.data('cal',ds,stamp)
    if mode=='audit':
        from cross_audit import audit
        audit(ds,ARMS,q0,x0,q,x,lambda k:rs.read(name,k,stamp))
        return
    if mode=='run':
        registered(name,ds,ARMS,(q0,x0),(q,x),frozen,stamp,parents,w,verify)
    est,product,categories=rs.read_draws(name,ds,ARMS,stamp,parents)
    tables=rs.tables(ds,ARMS,q,x,frozen,est,product,categories)
    rs.parent_check(ds,tables['quality'])
    for k,terms in comparisons().items():
        tables[k]=list(rs.higher_order(ds,ARMS,est,terms,k))
    tables.update(complete(ds,q,info,product,est,categories))
    require(study.check()==stamp,'changed source')
    rs.save(name,tables,stamp,verify)
    print('accepted',name,len(tables),time.time()-now,time.process_time(),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('dataset',choices=DS)
    a.add_argument('--workers',type=int,default=8)
    a.add_argument('--mode',choices=('run','tables','audit'),default='run')
    a.add_argument('--verify',action='store_true')
    args=a.parse_args()
    assess(args.dataset,args.mode,args.workers,args.verify)
