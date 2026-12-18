"""Evaluate recorded single-route replays, isolate offsets, and verify product-level effects."""
import time
import numpy as np

from common6 import ALL, DS, hashfile, load, require, run_dir
from mechanism6 import fraction_tables, order_tables
from statistics6 import read_calibration
from verification.archived import install
from arm_summary import decompose
from cache_maps import ORDERS, open_column
from draw_run import registered
import route_statistics as rs


def coverage(ds,p,q,x,meta,cuts,quality):
    base=ALL.index('AP192')
    micros=np.flatnonzero([bool(s.get('micro')) for s in q])
    normal=np.array([not s['gold'] for s in q])
    n=len(p.PATHS)
    chosen=meta['choices']
    require(chosen.shape==(len(q),n) and tuple(p.ARMS[len(ALL):len(ALL)+n])==p.PATHS,'chosen paths')
    flags=rs.alarms(q,x,p.ARMS,cuts)
    matrix=flags[:,len(ALL):len(ALL)+n]
    orders=open_column(ds,'test','order')
    cols=np.array([ORDERS.index(a) if a in ORDERS else -1 for a in ALL])
    require((cols[chosen]>=0).all(),'unknown selector')
    area=np.zeros((3,n))
    hits=np.zeros((3,n),dtype=int)
    full=np.zeros((3,n),dtype=int)
    miss=np.zeros(n,dtype=int)
    diff=np.empty((len(micros),n))
    for i,pos in enumerate(micros):
        ranks=order_tables(orders[pos].astype(np.int64),cols[base])[0]
        values,partial,entire=fraction_tables(ranks,*q[pos]['target'])
        selected=cols[chosen[pos]]
        area+=values[selected].T
        hits+=partial[selected].T
        full+=entire[selected].T
        miss+=entire[selected,-1]&~matrix[pos]
        diff[i]=values[selected,-1]-values[cols[base],-1]
    outputs={}
    for k,mask in (('normal',normal),('positive',~normal),('micro',micros)):
        outputs['offset_'+k]=meta['shift'][mask].mean(0)
        outputs['change_'+k]=(chosen[mask]!=base).sum(0)
    for j,r in enumerate((32,64,192)):
        outputs[f'area_{r}']=area[j]/len(micros)
        outputs[f'hit_{r}']=hits[j]
        outputs[f'all_cells_{r}']=full[j]
    outputs['retained_but_missed']=miss
    outputs['choice_change_previous']=(chosen!=chosen[:,[p.PATHS.index(p.P3)]]).sum(0)
    outputs['micro_tp']=matrix[micros].sum(0)
    for t,ref in (('',base),('prev_',p.ARMS.index(p.P3))):
        target=flags[micros,ref,None]
        for k,u in (('gain',matrix[micros]&~target),('loss',~matrix[micros]&target)):
            outputs[t+k]=u.sum(0)
            if not t:
                outputs[k+'_more']=(u&(diff>1.e-10)).sum(0)
                outputs[k+'_same']=(u&(np.abs(diff)<=1.e-10)).sum(0)
                outputs[k+'_less']=(u&(diff< -1.e-10)).sum(0)
    qual={v['arm']:v for v in quality}
    rows=[]
    for j,a in enumerate(p.PATHS):
        r=dict(dataset=ds,arm=a,micro=len(micros),n=len(q),**{k:v[j] for k,v in outputs.items()})
        require(r['micro_tp']==qual[a]['micro_tp'] and r['gain']==qual[a]['micro_tp_plus']
                and r['loss']==qual[a]['micro_tp_minus']
                and r['prev_gain']-r['prev_loss']==r['micro_tp']-qual[p.P3]['micro_tp']
                and all(r[k+'_more']+r[k+'_less']+r[k+'_same']==r[k] for k in ('gain','loss')),
                'unbalanced transfers')
        rows.append(r)
    variants=dict(actual=p.PATHS,only=p.ONLY,removed=p.REM)
    pairs=decompose(ds,q,p.ARMS,x,chosen,p.PATHS,variants=variants)
    for j,r in enumerate(pairs):
        for k,seq in variants.items():
            d=qual[seq[j]]['auroc']-qual['AP192']['auroc']
            require(abs(r[k+'_within']+r[k+'_across']-d)<1.e-12,'decomposition mismatch')
    return dict(coverage=rows,partition=pairs)


def run(report,ds,mode,workers,verify):
    begin,cpu=time.time(),time.process_time()
    install()
    policy=report.study
    p=policy.design
    stamp=policy.check()
    parents=policy.tag('cal',ds),policy.tag('test',ds)
    name=report.NAME+ds
    where=run_dir(parents[0])/'cuts.json'
    require(hashfile(where)==load(run_dir(parents[1])/'accepted.json')['cuts'],'unsealed calibration')
    cal=read_calibration(where)
    q,x,meta=policy.data('test',ds,stamp)
    if mode!='tables':
        cq,cx,_=policy.data('cal',ds,stamp)
    if mode=='audit':
        from cross_audit import audit
        audit(ds,p.ARMS,cq,cx,q,x,lambda k:rs.read(name,k,stamp))
        return
    if mode=='run':
        registered(name,ds,p.ARMS,(cq,cx),(q,x),cal,stamp,parents,workers,verify)
    require(mode in ('run','tables'),'assessment mode')
    est,product,categories=rs.read_draws(name,ds,p.ARMS,stamp,parents)
    tables=rs.tables(ds,p.ARMS,q,x,cal,est,product,categories,(*rs.STANDARD,p.P3))
    rs.parent_check(ds,tables['quality'])
    tables['intervals']=list(rs.comparisons(ds,p.ARMS,est,report.families()))
    for k,terms in report.contrasts().items():
        tables[k]=list(rs.higher_order(ds,p.ARMS,est,terms,k))
    tables.update(coverage(ds,p,q,x,meta,cal.cuts,tables['quality']))
    tables.update(report.diagnostics(ds,q,x,meta,est))
    require(stamp==policy.check(),'version mismatch')
    rs.save(name,tables,stamp,verify)
    print('verified',ds,name,len(tables),'wall',time.time()-begin,'cpu',time.process_time()-cpu,flush=True)
