"""Commit both parameter gates before any new calibration or test readouts are accepted."""
import argparse
from pathlib import Path
import os
import time
import unittest

import numpy as np

from common6 import (DS, allocate, cohort, digest, hashfile, keyset, load, put, require, run_dir)
from analysis6 import checked_csv
from verification.archived import install
import axes as a
import prepare as p4
import stages
import freeze
from policy_run import SPLITS, fixed
from cache_maps import open_column, path_for
from normal_support import reference, stable_array, AR
from statistics6 import calibrate, read_calibration, write_calibration
from development import collection

LOCK=a.RUN/'protocol.json'
FILES=('axes.py','scale_run.py','assess.py','test_scales.py','PLAN.md','../draw_run.py',
       '../route_statistics.py','../paired_subset.py','../conditional/resample.py',
       '../cross_audit.py','../adaptive/cache_maps.py','../adaptive/normal_support.py',
       '../adaptive/policy_run.py','../development.py')


def tag(phase,ds):
    return 'scales-'+('dev' if phase=='dev' else phase+'-'+ds)


def descriptor(x):
    require(x.ndim==2 and x.shape[1]==576 and np.isfinite(x).all(),'merger map')
    return np.diff(np.quantile(x.astype(np.float64),(.25,.75),axis=1,method='linear'),axis=0)[0]


def choose(phase,ds,prior):
    bank,q=cohort(ds,phase)
    x=open_column(ds,phase,'input')[:,0]
    high=p4.state(phase,ds,prior)[:,0]
    observed=descriptor(x)
    threshold=np.full(len(q),np.nan)
    for cat,refs in bank.items():
        ix=np.array([i for i,s in enumerate(q) if s['category']==cat])
        require(not {s['group_id'] for s in refs}&{q[i]['group_id'] for i in ix},'image leakage')
        threshold[ix]=np.median(descriptor(reference(ds,cat)[:,0]))
    require(np.isfinite(threshold).all() and np.isin(high,[0,1]).all(),'scene condition')
    gates=np.column_stack((high,observed>threshold)).astype(np.uint8)
    return gates,np.column_stack((observed,threshold))


def spec():
    return dict(archive=load(freeze.LOCK)['stamp'],parent=freeze.check(),prior=p4.check(),
            risk=hashfile(p4.g.RUN/'risk/complete.json'),
            maps={tag(p,d):hashfile(path_for(d,p)/'receipt.json') for p,d in SPLITS},
            normal={f'{d}/{k}':hashfile(AR/'library'/f'{d}-{k}'/'accepted.json')
                    for d in DS for k in cohort(d,'cal')[0]},
            design=a.inventory(),sources={k:hashfile(a.DIR/k) for k in FILES},
            keys={tag(p,d):keyset(cohort(d,p)[1]) for p,d in SPLITS},draws=2000,seed=42)


def write_tables(verify):
    return {k:checked_csv(a.OUT/(k+'.csv'),rows,verify)
            for k,rows in (('levels',a.levels()),('rules',list(a.SWITCHES.values())))}


def seal():
    before=spec()
    suite=unittest.defaultTestLoader.loadTestsFromName('test_scales')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful() and result.testsRun>=8 and not result.skipped
            and not LOCK.exists() and before==spec(),'test or seal')
    cfg=dict(study=before,tests=result.testsRun,tables=write_tables(False))
    put(LOCK,dict(spec=cfg,stamp=digest(cfg),frozen=time.time()))
    print('sealed',check(),flush=True)


def check():
    rec=load(LOCK)
    cfg=rec['spec']
    require(digest(cfg)==rec['stamp'] and cfg['study']==spec()
            and cfg['tables']==write_tables(True),'changed study')
    return rec['stamp']


def precompute(verify):
    stamp=check()
    measures=[]
    hashes={}
    prior=p4.check()
    for phase,ds in SPLITS:
        name=tag(phase,ds)
        gates,signals=choose(phase,ds,prior)
        folder=a.RUN/'gates'/name
        sha={k:stable_array(folder/(k+'.npy'),v,verify)
             for k,v in (('states',gates),('spread',signals))}
        q=cohort(ds,phase)[1]
        record=fixed(folder/'accepted.json',dict(stamp=stamp,files=sha,order=keyset(q)),verify)
        require(record['sealed']>=load(LOCK)['frozen'],'unsealed gate')
        hashes[name]=hashfile(folder/'accepted.json')
        cats=np.array([s['category'] for s in q])
        for cat in sorted(set(cats)):
            ix=cats==cat
            measures.append(dict(dataset=ds,phase=phase,category=cat,images=int(ix.sum()),
                      risk_high=int(gates[ix,0].sum()),spread_high=int(gates[ix,1].sum()),
                      both=int(gates[ix].all(1).sum()),spread_threshold=signals[ix,1][0],
                      median_spread=np.median(signals[ix,0])))
        print('conditions',name,len(q),gates.sum(0),flush=True)
    table=checked_csv(a.OUT/'conditions.csv',measures,verify)
    require(stamp==check(),'drift')
    fixed(a.RUN/'gates'/'accepted.json',dict(stamp=stamp,parts=hashes,table=table),verify)


def state(phase,ds,stamp):
    name=tag(phase,ds)
    folder=a.RUN/'gates'/name
    parent=load(folder.parent/'accepted.json')
    rec=load(folder/'accepted.json')
    require(rec['stamp']==stamp==parent['stamp'] and rec['order']==keyset(cohort(ds,phase)[1])
            and hashfile(folder/'accepted.json')==parent['parts'][name]
            and all(hashfile(folder/(k+'.npy'))==v for k,v in rec['files'].items()),'gate binding')
    return np.load(folder/'states.npy',allow_pickle=False)


def dependencies(phase,ds):
    deps=[freeze.tag(phase,ds)]
    if phase!='dev':
        deps.append(tag('dev','KSDD2'))
    if phase=='test':
        deps.append(tag('cal',ds))
    return deps


def stage(phase,ds,verify):
    stamp=check()
    name=tag(phase,ds)
    where=a.RUN/'gates/accepted.json'
    ids=a.decisions(state(phase,ds,stamp))
    inputs=dependencies(phase,ds)
    if phase=='test':
        cut=run_dir(inputs[-1])/'cuts.json'
        require(not cut.stat().st_mode&0o222 and hashfile(cut)==load(cut.parent/'accepted.json')['cuts']
                and read_calibration(cut).arm_ids==a.ARMS,'calibration gate')
    hashes={k:hashfile(run_dir(k)/'accepted.json') for k in inputs}
    cfg=dict(experiment=stamp,scope_name=name,receipts=hashes,gates=hashfile(where))
    folder=run_dir(name) if verify else allocate(name,[run_dir(p).name for p in inputs],**cfg)
    r=load(folder/'config.json')
    require(r['scope']==cfg and r['created']>=load(where)['sealed'],'timing')
    if phase=='test':
        require(r['created']>=load(cut.parent/'accepted.json')['sealed'],'test ordering')
    q,x=stages.load_scores(phase,ds,freeze.check())
    require(keyset(q)==load(LOCK)['spec']['study']['keys'][name],'query order')
    scores=a.gather(x,ids)
    meta=dict(name=name,stamp=stamp,dataset=ds,phase=phase,rows=len(q),keys=keyset(q),
              gates=cfg['gates'],parents=hashes,logical=len(q)*len(a.PATHS),arms=list(a.ARMS),
              scores=stable_array(folder/'scores.npy',scores,verify))
    if phase=='cal':
        cal=calibrate(ds,q,scores,arm_ids=a.ARMS)
        parent=read_calibration(run_dir(inputs[0])/'cuts.json')
        require(all(cal.cuts[k][arm]==cutoff for k,v in parent.cuts.items()
                    for arm,cutoff in v.items()),'static threshold drift')
        target=folder/'cuts.json'
        if not target.exists() and not verify:
            write_calibration(target,cal)
            target.chmod(0o400)
        require(not target.stat().st_mode&0o222 and read_calibration(target)==cal,'threshold seal')
        meta.update(cuts=hashfile(target),thresholds=len(cal.rows))
    elif phase=='test':
        meta.update(cuts=hashfile(cut))
    else:
        rows=list(collection(q,scores,a.ARMS))
        meta.update(dev=checked_csv(a.OUT/'development.csv',rows,verify))
        best=max((r for r in rows if r['arm'] in a.SWITCHES),key=lambda v:v['ap'])
        print('highest dev AP',best,a.SWITCHES[best['arm']],flush=True)
    require(stamp==check(),'protocol drift')
    fixed(folder/'accepted.json',meta,verify)
    print('accepted',name,len(q),meta['logical'],folder.name,flush=True)


def data(phase,ds,stamp):
    folder=run_dir(tag(phase,ds))
    rec=load(folder/'accepted.json')
    q=cohort(ds,phase)[1]
    require(rec['stamp']==stamp and rec['keys']==keyset(q) and tuple(rec['arms'])==a.ARMS
            and hashfile(folder/'scores.npy')==rec['scores'] and
            rec['gates']==hashfile(a.RUN/'gates/accepted.json')
            and set(rec['parents'])==set(dependencies(phase,ds))
            and all(hashfile(run_dir(k)/'accepted.json')==v for k,v in rec['parents'].items()),
            'unverified scale replay')
    return q,np.load(folder/'scores.npy',mmap_mode='r',allow_pickle=False)


if __name__=='__main__':
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=('seal','gates','dev','cal','test'))
    ap.add_argument('dataset',nargs='?',choices=DS)
    ap.add_argument('--verify',action='store_true')
    opts=ap.parse_args()
    install()
    if opts.phase=='seal':
        seal()
    elif opts.phase=='gates':
        precompute(opts.verify)
    else:
        require((opts.phase,opts.dataset) in SPLITS,'dataset')
        stage(opts.phase,opts.dataset,opts.verify)
