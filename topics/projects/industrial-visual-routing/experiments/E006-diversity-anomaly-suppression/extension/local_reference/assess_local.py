"""Matched analysis and operator diagnostics for the one-readout P6 experiment."""
import argparse
import time

import numpy as np

from common6 import ALL, DS, load, hashfile, require, run_dir
from mechanism6 import fraction_tables, order_tables
from statistics6 import read_calibration
import choice as c
from replay_local import check, data, tag, install
from cache_maps import ORDERS, open_column
from arm_summary import decompose
import route_statistics as rs

NAME='localref-assess-'
ARMS=c.ARM_IDS


def families():
    core=[k for k,v in c.PROBES.items() if v['group']=='core']
    all_paths=c.PATHS
    pairs=dict(primary=[(a,'AP192') for a in c.PRIMARY],
            AP192=[(a,'AP192') for a in all_paths],
            expert=[(a,'AnomalyDINO672') for a in all_paths],
            previous=[(a,c.P3) for a in all_paths if a!=c.P3],
            matched=[(a,c.local_baseline(a)) for a in all_paths if c.PROBES[a]['mode']!=c.CONTROL],
            offset=[(a,'ONLY_'+a) for a in all_paths],
            removed=[('REM_'+a,'AP192') for a in all_paths],
            endpoints=[(a,c.variant(a,menu='all')) for a,v in c.PROBES.items() if v['group']=='components'],
            limited=[(a,c.variant(a,mode='common')) for a in core if c.PROBES[a]['mode']=='limited'],
            retrieved=[(a,c.variant(a,feature='quantiles',k=6)) for a,v in c.PROBES.items()
                       if v['group']=='neighbors'])
    return pairs


def interactions():
    # Each fixed visual score, center, width and normal endpoint profile is one environment.
    return [(a,((c.variant(a,mode='both'),1.),(c.variant(a,mode='common'),-1.),
               (c.variant(a,mode='relative'),-1.),(a,1.)))
            for a,v in c.PROBES.items() if v['group']=='core' and v['mode']==c.CONTROL]


def average_terms():
    base=[a for a,_ in interactions()]
    result=[]
    for mode in c.MODES:
        if mode==c.CONTROL:
            continue
        w=1./len(base)
        terms=[(c.variant(a,mode=mode),w) for a in base]+[(a,-w) for a in base]
        result.append((mode,terms))
    return result


def mechanisms(ds,q,x,m,cuts,quality):
    base=ALL.index('AP192')
    j=np.arange(len(ALL),len(ALL)+len(c.PATHS))
    flags=rs.alarms(q,x,ARMS,cuts)
    choice=m['choices']
    offset=m['shift']
    aux=m['features']
    normal=np.array([not v['gold'] for v in q])
    micro=np.array([bool(v.get('micro')) for v in q])
    area=np.empty((int(micro.sum()),len(j),3))
    allhit=np.empty(area.shape,dtype=bool)
    anyhit=np.empty_like(allhit)
    diff=np.empty(area.shape[:2])
    orders=open_column(ds,'test','order')
    cols=np.array([ORDERS.index(a) if a in ORDERS else -1 for a in ALL])
    require((cols[choice]>=0).all(),'unavailable trajectory')
    for i,pos in enumerate(np.flatnonzero(micro)):
        ranks=order_tables(orders[pos].astype(np.int64),cols[base])[0]
        fractions=fraction_tables(ranks,*q[pos]['target'])
        selected=cols[choice[pos]]
        area[i],anyhit[i],allhit[i]=[field[selected] for field in fractions]
        diff[i]=area[i,:,-1]-fractions[0][cols[base],-1]
    al=flags[micro][:,j]
    on=flags[micro][:,[base]]
    gain=al&~on
    loss=on&~al
    signals={}
    for name,subset in (('normal',normal),('positive',~normal),('micro',micro)):
        signals['offset_'+name]=offset[subset].mean(0)
        signals['change_'+name]=(choice[subset]!=base).sum(0)
    stats=dict(signals)
    for i,prefix in enumerate((32,64,192)):
        stats['area_'+str(prefix)]=area[:,:,i].mean(0)
        stats['hit_'+str(prefix)]=anyhit[:,:,i].sum(0)
        stats['all_cells_'+str(prefix)]=allhit[:,:,i].sum(0)
    stats.update(micro_tp=al.sum(0),retained_but_missed=(allhit[:,:,-1]&~al).sum(0))
    for key,flag in (('gain',gain),('loss',loss)):
        stats[key]=flag.sum(0)
        stats[key+'_more']=(flag&(diff>1.e-10)).sum(0)
        stats[key+'_less']=(flag&(diff< -1.e-10)).sum(0)
        stats[key+'_same']=(flag&(np.abs(diff)<=1.e-10)).sum(0)
    stats['choice_change_previous']=(choice!=choice[:,[c.PATHS.index(c.P3)]]).sum(0)
    qual={v['arm']:v for v in quality}
    rows=[]
    for i,a in enumerate(c.PATHS):
        rows.append(dict(dataset=ds,arm=a,micro=int(micro.sum()),n=len(q),
                         **{k:v[i] for k,v in stats.items()}))
        require(rows[-1]['micro_tp']==qual[a]['micro_tp'] and rows[-1]['gain']==qual[a]['micro_tp_plus']
                and rows[-1]['loss']==qual[a]['micro_tp_minus'],'micro mismatch')
    variants=dict(actual=c.PATHS,only=c.ONLY,removed=c.REM)
    contributions=decompose(ds,q,ARMS,x,choice,c.PATHS,variants=variants)
    for i,row in enumerate(contributions):
        for k,seq in variants.items():
            delta=qual[seq[i]]['auroc']-qual['AP192']['auroc']
            require(abs(row[k+'_within']+row[k+'_across']-delta)<1.e-12,'AUROC decomposition')
    # Normal-overlap diagnostic after acceptance. It never enters the decision function.
    physical=x[:,c.HOST]
    norm_mean=physical.mean(1)
    categories=np.array([r['category'] for r in q])
    diagnostics=[]
    for cat in sorted(set(categories)):
        use=normal&(categories==cat)
        u=aux[use,0]
        y=norm_mean[use]
        yy=y-y.mean()
        uu=u-u.mean()
        den=np.sqrt((yy@yy)*(uu@uu))
        diagnostics.append(dict(dataset=ds,category=cat,n=int(use.sum()),observed_sd=y.std(),
                predicted_sd=u.std(),explained_slope=(yy@uu)/max(uu@uu,1.e-12),
                corr=(yy@uu)/max(den,1.e-12),residual_sd=(yy-uu).std(),
                mean_u_micro=aux[micro&(categories==cat),0].mean() if np.any(micro&(categories==cat)) else ''))
    return dict(coverage=rows,partition=contributions,diagnostics=diagnostics)


def report(ds,stamp,cal,query,scores,aux,est,product,categories):
    tables=rs.tables(ds,ARMS,query,scores,cal,est,product,categories,(*rs.STANDARD,c.P3))
    rs.parent_check(ds,tables['quality'])
    tables['intervals']=list(rs.comparisons(ds,ARMS,est,families()))
    tables['interactions']=list(rs.higher_order(ds,ARMS,est,interactions(),'interaction'))
    tables['average']=list(rs.higher_order(ds,ARMS,est,average_terms(),'mean'))
    tables.update(mechanisms(ds,query,scores,aux,cal.cuts,tables['quality']))
    return tables


def run(ds,mode,workers,verify):
    start,cpu=time.time(),time.process_time()
    install()
    stamp=check()
    name=NAME+ds
    parents=(tag('cal',ds),tag('test',ds))
    where=run_dir(parents[0])/'cuts.json'
    require(hashfile(where)==load(run_dir(parents[1])/'accepted.json')['cuts'],'sealed thresholds')
    cal=read_calibration(where)
    q,x,m=data('test',ds,stamp)
    if mode in ('run','audit'):
        cq,cx,_=data('cal',ds,stamp)
    if mode=='audit':
        from cross_audit import audit
        audit(ds,ARMS,cq,cx,q,x,lambda k:rs.read(name,k,stamp))
        return
    if mode=='run':
        rs.bootstrap(name,ds,ARMS,(cq,cx),(q,x),cal,stamp,parents,workers,verify)
    estimates=rs.read_draws(name,ds,ARMS,stamp,parents)
    tables=report(ds,stamp,cal,q,x,m,*estimates)
    require(stamp==check(),'drift during analysis')
    rs.save(name,tables,stamp,verify)
    print('verified',ds,name,len(tables),'wall',time.time()-start,'cpu',time.process_time()-cpu,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=DS)
    parser.add_argument('--mode',choices=('run','rebuild','audit'),default='run')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    run(args.dataset,args.mode,args.workers,args.verify)
