"""Paired E006 analysis with family bands, exact alarm transitions and product omissions."""
import argparse
import os
import time

import numpy as np

from analysis6 import checked_csv
from common6 import ALL, DS, HERE, cohort, csv_rows, digest, hashfile, load, put, require, run_dir
import statistics6 as stat
import stats_tables6 as tables
from stats_bootstrap6 import (REPS, SEED, ProductEstimates, aggregate, intervals, product_estimates)
from cache_maps import ORDERS, open_column
from normal_support import AR
import policy
from policy_run import PROTOCOL, OUT, check, data, fixed, install, tag

METRICS=('micro_tp','fp','tp','auroc','ap','micro_at_05')
BASELINES=('AP192','ST','AN','AN16','D1_neighbors_10','V','D','AnomalyDINO672','PatchCore224')


def parallel_intervals(ds,total,arms,active,refs):
    """Joint confidence band over all tested single-path switch policies vs each named comparator."""
    for ref in refs:
        ir=arms.index(ref)
        selected=[arms.index(a) for a in active]
        for k in METRICS:
            delta=total[k][:,selected]-total[k][:,[ir]]
            point=delta[0]
            valid=np.isfinite(delta[1:]).all(axis=1)
            require(np.isfinite(point).all() and valid.any(),'undefined joint interval')
            low,high,counts=intervals(delta)
            centered=np.max(np.abs(delta[1:][valid]-point),axis=1)
            radius=float(np.quantile(centered,.95,method='linear'))
            for j,a in enumerate(active):
                yield dict(dataset=ds,arm=a,reference=ref,metric=k,delta=point[j],
                           low=low[j],high=high[j],valid=int(counts[j]),radius=radius,
                           joint_low=point[j]-radius,joint_high=point[j]+radius,
                           family=len(active),joint_valid=int(valid.sum()))


def behavior(ds,q,score,cal,arms,added):
    labels=np.array([0 if not s['gold'] else (1 if s.get('micro') else 2) for s in q])
    alarms=score>np.array([[cal.cuts[s['category']][a] for a in arms] for s in q])
    for a in added:
        flag=alarms[:,arms.index(a)]
        row=dict(dataset=ds,arm=a)
        for b in BASELINES:
            ref=alarms[:,arms.index(b)]
            for subset,included in (('micro',labels==1),('normal',labels==0),('all_tp',labels>0)):
                row[f'{b}_{subset}_plus']=int((flag & ~ref & included).sum())
                row[f'{b}_{subset}_minus']=int((ref & ~flag & included).sum())
        yield row


def comparison(rows):
    quality={r['arm']:r for r in rows}
    for arm,entry in quality.items():
        row=dict(entry)
        for ref in BASELINES:
            base=quality[ref]
            gain=entry['micro_tp']-base['micro_tp']
            cost=entry['fp']-base['fp']
            area=entry['auroc']-base['auroc']
            row[ref+'_gain']=gain
            row[ref+'_passes']=int(gain>0 and cost<=9 and area>=-.005-4*np.finfo(float).eps)
            row[ref+'_strict']=int(gain>0 and cost<=0 and area>=0)
        yield row


def estimates(ds,arms,cq,cs,tq,ts,calibration,added,active,focus):
    require(calibration==stat.calibrate(ds,cq,cs,arm_ids=arms),'changed calibration')
    cal=stat._prepare(ds,'cal',cq,cs,arms,None)
    test=stat._prepare(ds,'test',tq,ts,arms,None)
    require(not cal.ids&test.ids and not cal.groups&test.groups and
            cal.products.keys()==test.products.keys(),'cross-split leakage')
    results=tables.table_rows()
    results['thresholds'].extend(calibration.rows)
    alarms=np.zeros(test.scores.shape,dtype=bool)
    rng_c,rng_t=map(np.random.default_rng,np.random.SeedSequence(SEED).spawn(2))
    textured=np.array([r.get('texture')=='high' for r in test.samples])&(test.labels==0)
    products={}
    pairs=tuple((a,b) for a in focus for b in BASELINES)
    for cat,ti in test.products.items():
        begin=time.time()
        ci=cal.products[cat]
        cuts=np.array([calibration.cuts[cat][a] for a in arms])
        matrix=test.scores[ti]
        alarms[ti]=matrix>cuts
        obj=product_estimates(cal.scores[ci],matrix,test.labels[ti],
                              [cal.samples[i]['group_id'] for i in ci],
                              [test.samples[i]['group_id'] for i in ti],cuts,REPS,rng_c,rng_t)
        products[cat]=obj
        tables.append_quality(results,ds,cat,arms,obj.values,[obj],alarms[ti],textured[ti])
        for part,subset in ((cal,ci),(test,ti)):
            tables.append_sensitivity(results['threshold_sensitivity'],ds,cat,
                'cal' if part is cal else 'test',arms,part.scores[subset],part.labels[subset],cuts)
        results['interpolation'].extend(tables.interpolation_rows(ds,cat,arms,matrix,test.labels[ti]))
        stat._paired(results['product_paired_intervals'],ds,obj.values,arms,pairs,{},category=cat)
        print('bootstrap',ds,cat,len(ti),round(time.time()-begin,3),time.time(),flush=True)
    tables.append_sensitivity_totals(results['threshold_sensitivity'])
    tables.append_interpolation_totals(results['interpolation'])
    results['by_product'],results['quality']=results['quality'],[]
    parts=list(products.values())
    total=aggregate(parts)
    tables.append_quality(results,ds,'ALL',arms,total,parts,alarms,textured)
    results['quality']=list(comparison(results['quality']))
    old={r['arm']:r for r in csv_rows(HERE/'results/quality.csv') if r['dataset']==ds}
    for row in results['quality']:
        if row['arm'] in old:
            orig=old[row['arm']]
            for k in (*METRICS,'micro_tp_at_05','high_texture_fp'):
                require(abs(float(orig[k])-row[k])<1.e-12,'parent quality mismatch '+str((k,row['arm'])))
    results['intervals']=list(parallel_intervals(ds,total,arms,active,('AP192',)))
    results['transfers']=list(behavior(ds,tq,ts,calibration,arms,added))
    stat._paired(results['paired_intervals'],ds,total,arms,pairs,{})
    results['gaps']=[]
    for ref in BASELINES:
        i=arms.index(ref)
        for metric in METRICS:
            delta=total[metric]-total[metric][:,[i]]
            low,high,valid=intervals(delta)
            for a in added:
                j=arms.index(a)
                results['gaps'].append(dict(dataset=ds,arm=a,reference=ref,metric=metric,
                    delta=delta[0,j],low=low[j],high=high[j],valid=int(valid[j])))
    obs={c:ProductEstimates(p.counts[:1],p.totals[:1],p.auroc[:1],p.ap[:1]) for c,p in products.items()}
    if len(obs)>1:
        for item in obs:
            rest=aggregate([v for name,v in obs.items() if name!=item])
            for j,a in enumerate(arms):
                results['leave_one_product'].append(dict(dataset=ds,omitted=item,arm=a,
                               **{k:rest[k][0,j] for k in METRICS}))
    return {k:v for k,v in results.items() if v}


def retention(ds,query,choices,matrix,calibration):
    orders=open_column(ds,'test','order')
    cols=np.array([ORDERS.index(a) if a in ORDERS else -1 for a in ALL])
    require(np.min(cols[choices])>=0,'wrong selector')
    arms=tuple(policy.ROUTES)
    cuts=np.array([[calibration.cuts[s['category']][a] for a in arms] for s in query])
    flags=matrix[:,len(ALL):len(ALL)+len(arms)]>cuts
    base=np.zeros((len(arms),5))
    n=0
    for i,s in enumerate(query):
        if not s.get('micro'):
            continue
        n+=1
        ids,mass=s['target']
        fractions=np.zeros(576)
        fractions[ids]=np.array(mass)/sum(mass)
        weight=fractions[orders[i]]
        area=weight.sum(axis=1)[cols[choices[i]]]
        full=((weight>0).sum(axis=1)==len(ids))[cols[choices[i]]]
        base[:,0]+=area
        base[:,1]+=area>0
        base[:,2]+=full
        base[:,3]+=full&~flags[i]
        base[:,4]+=flags[i]
    return [dict(dataset=ds,arm=a,micro=n,mean_area=area/n,hit=int(hit),all_cells=int(full),
                 retained_but_missed=int(miss),micro_tp=int(reported))
            for a,(area,hit,full,miss,reported) in zip(arms,base,strict=True)]


def run(ds,verify):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU analysis only')
    install()
    stamp=check()
    start=time.time()
    cpu=time.process_time()
    cq,cs,_=data('cal',ds)
    tq,ts,choices=data('test',ds)
    folder=run_dir(tag('cal',ds))
    cal=stat.read_calibration(folder/'cuts.json')
    require(hashfile(folder/'cuts.json')==load(run_dir(tag('test',ds))/'accepted.json')['cuts'],
            'calibration signature')
    tables=estimates(ds,policy.ALL_IDS,cq,cs,tq,ts,cal,policy.IDS,tuple(policy.ROUTES),policy.PRIMARY)
    tables['coverage']=retention(ds,tq,choices,ts,cal)
    truth={r['arm']:r['micro_tp'] for r in tables['quality']}
    require(all(truth[r['arm']]==r['micro_tp'] for r in tables['coverage']),'selector projection')
    dest=AR/'statistics'/ds
    files={name:checked_csv(dest/(name+'.csv'),values,verify) for name,values in tables.items()}
    meta=dict(stamp=stamp,files=files,seed=SEED,repetitions=REPS,
              parents={tag(p,ds):hashfile(run_dir(tag(p,ds))/'accepted.json') for p in ('cal','test')})
    path=dest/'accepted.json'
    if not path.exists() and not verify:
        put(path,dict(**meta,start=start,end=time.time(),cpu_seconds=time.process_time()-cpu))
    require(all(load(path)[k]==v for k,v in meta.items()),'statistics drift')
    require(check()==stamp,'policy drift while analyzing')
    print('verified statistics',ds,digest(meta),time.time(),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset',choices=DS)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    run(args.dataset,args.verify)
