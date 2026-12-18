"""P3 replay. Place an immutable selection record before every readout lookup."""
import argparse
import os
from pathlib import Path
import time

import numpy as np

from analysis6 import checked_csv
from common6 import (ALL, DS, allocate, cohort, digest, hashfile, keyset, load,
                     put, require, run_dir)
import risk as r
import replay_context as prior
from cache_maps import open_column
from normal_support import reference, stable_array
from response_audit import responses
from response_plan import TAG
from development import collection
from policy_run import SPLITS, fixed
from statistics6 import calibrate, read_calibration, write_calibration
from verification.archived import install

LOCK=r.RUN/'protocol.json'
FILES=('PLAN.md','risk.py','test_risk.py','experiment.py','analysis.py','../paired_subset.py',
       '../adaptive/policy_statistics.py','../context/evidence.py','../context/replay_context.py')


def tag(phase,ds):
    return 'severity-'+prior.path_for(ds,phase).name


def version():
    return {name:hashfile(r.DIR/name) for name in FILES}


def seal(tests):
    spec=dict(parent=install(),prior=prior.check(),sources=version(),inventory=r.inventory(),
              inputs={prior.tag(p,d):hashfile(run_dir(prior.tag(p,d))/'accepted.json') for p,d in SPLITS},
              keys={tag(p,d):keyset(cohort(d,p)[1]) for p,d in SPLITS},
              seed=42,draws=2000,test_log=str(tests),test_sha256=hashfile(tests),
              preview=hashfile(r.OUT/'development.csv'))
    require(not LOCK.exists() and tests.read_text().splitlines()[-1]==
            'verified '+spec['sources']['risk.py']+' '+digest(spec['inventory']),'severity tests')
    put(LOCK,dict(spec=spec,stamp=digest(spec),frozen=time.time()),pretty=True)
    print('sealed',check(),flush=True)


def check():
    rec=load(LOCK)
    s=rec['spec']
    require(digest(s)==rec['stamp'] and s['prior']==prior.check() and s['sources']==version()
            and s['inventory']==r.inventory() and all(hashfile(run_dir(k)/'accepted.json')==v
            for k,v in s['inputs'].items()) and hashfile(s['test_log'])==s['test_sha256']
            and s['preview']==hashfile(r.OUT/'development.csv'),'severity design drift')
    return rec['stamp']


def choose(phase,ds):
    refs,q=cohort(ds,phase)
    x=open_column(ds,phase,'input')
    c=np.full((len(q),len(r.PATHS)),-1,dtype=np.int16)
    d=np.full((len(q),len(r.DIRECT)),np.nan)
    z=np.full(c.shape,np.nan)
    ix=[r.policy.ARMS.index(a) for a in r.FORMULA]
    for cat in sorted(refs):
        i=[j for j,u in enumerate(q) if u['category']==cat]
        measurements=np.ascontiguousarray(responses(ds,cat)[:,ix])
        c[i],d[i],z[i]=r.route(x[i,:4],reference(ds,cat),measurements)
    require(np.isin(c,r.COLUMNS).all() and np.isfinite(d).all() and np.isfinite(z).all(),
            'incomplete severity rules')
    return q,c,d,z


def gather(phase,ds,q,c,d,z):
    tq,ts,tc,td=prior.data(phase,ds)
    require(keyset(q)==keyset(tq),'order')
    scores=r.gather(ts[:,:len(ALL)],c,d,z)
    p2=r.previous
    for k in ('align1','support6'):
        for t in r.QUANT:
            a=f'S_{k}_{t}_nearest'
            b=f'Q{t}_{k}_avg'
            require(np.array_equal(tc[:,p2.ACTIVE.index(a)],c[:,r.PATHS.index(b)])
                    and np.array_equal(td[:,p2.ACTIVE.index(a)],z[:,r.PATHS.index(b)]),'repeat decision')
            for prefix in ('','ONLY_','REM_'):
                require(np.array_equal(scores[:,r.ARM_IDS.index(prefix+b)],
                                       ts[:,p2.ARM_IDS.index(prefix+a)]),'repeat score')
    for a,b in (('align1','align1'),('support6','support6'),('mean6','post_three_6_0'),
                ('early6','post_8.16_6_0'),('8x6','raw_8_6_0'),('16x6','raw_16_6_0'),
                ('24x6','raw_24_6_0')):
        require(np.array_equal(scores[:,r.ARM_IDS.index('DET_'+b)],ts[:,p2.ARM_IDS.index('VIS_'+a)]),
                'visual score drift '+a)
    return scores


def preview():
    install()
    args=('dev','KSDD2')
    inputs=choose(*args)
    scores=gather(*args,*inputs)
    rows=list(collection(inputs[0],scores,r.ARM_IDS))
    print(checked_csv(r.OUT/'development.csv',rows))
    for item in rows:
        if item['arm'] in r.PRIMARY+r.PRIOR+r.DIAG:
            print(item['arm'],item['ap'],item['auroc'])


def stage(phase,ds,verify):
    parent=install()
    stamp=check()
    require((phase,ds) in SPLITS and parent==load(LOCK)['spec']['parent'],'split')
    deps=[TAG,prior.tag(phase,ds)]
    if phase!='dev':
        deps.append(tag('dev','KSDD2'))
    if phase=='test':
        deps.append(tag('cal',ds))
        cut=run_dir(deps[-1])/'cuts.json'
        require(not cut.stat().st_mode&0o222 and hashfile(cut)==load(cut.parent/'accepted.json')['cuts']
                and read_calibration(cut).arm_ids==r.ARM_IDS,'calibration signature')
    sources={k:hashfile(run_dir(k)/'accepted.json') for k in deps}
    key=tag(phase,ds)
    folder=run_dir(key) if verify else allocate(key,[run_dir(k).name for k in deps],
            manifest=hashfile(LOCK),experiment=stamp,dataset=ds,phase=phase,receipts=sources)
    cfg=load(folder/'config.json')
    require(cfg['scope']['experiment']==stamp and cfg['scope']['receipts']==sources
            and cfg['created']>=load(LOCK)['frozen'],'configuration')
    if phase=='test':
        require(cfg['created']>=load(cut.parent/'accepted.json')['sealed'],'test created before calibration seal')
    q,c,d,z=choose(phase,ds)
    require(load(LOCK)['spec']['keys'][key]==keyset(q),'split identity')
    hashes={k:stable_array(folder/(k+'.npy'),v,verify) for k,v in
            (('choices',c),('signals',d),('offsets',z))}
    before=fixed(folder/'routing.json',dict(run=folder.name,stamp=stamp,order=keyset(q),
                  hashes=hashes,paths=list(r.PATHS),signals=list(r.DIRECT),keys=list(ALL)),verify)
    scores=gather(phase,ds,q,c,d,z)
    info=dict(run=folder.name,stamp=stamp,parent=sources,phase=phase,dataset=ds,
              routing=hashfile(folder/'routing.json'),images=len(q),order=keyset(q),arms=list(r.ARM_IDS),
              logical=len(q)*len(r.ACTIVE),controls=len(q)*(len(r.ADDED)-len(r.ACTIVE)),
              scores_sha256=stable_array(folder/'scores.npy',scores,verify))
    if phase=='cal':
        cal=calibrate(ds,q,scores,arm_ids=r.ARM_IDS)
        original=read_calibration(run_dir('cal-'+ds)/'cuts.json')
        require(all(cal.cuts[k][a]==v for k,entries in original.cuts.items()
                    for a,v in entries.items()),'old cutoff drift')
        cfile=folder/'cuts.json'
        if not verify and not cfile.exists():
            write_calibration(cfile,cal)
            cfile.chmod(0o400)
        require(cal==read_calibration(cfile) and not cfile.stat().st_mode&0o222,'cuts')
        info.update(cuts=hashfile(cfile),calibration_sha256=cal.digest,thresholds=len(cal.rows))
    elif phase=='test':
        info.update(cuts=hashfile(cut))
    else:
        checked_csv(r.OUT/'development.csv',list(collection(q,scores,r.ARM_IDS)),True)
    require(check()==stamp,'protocol drift during replay')
    accepted=fixed(folder/'accepted.json',info,verify)
    require(accepted['sealed']>=before['sealed']>=cfg['created'],'stage timeline')
    print('verified',key,folder.name,info['images'],info['logical'],accepted['sealed'],flush=True)


def data(phase,ds):
    folder=run_dir(tag(phase,ds))
    q=cohort(ds,phase)[1]
    rec=load(folder/'accepted.json')
    route=load(folder/'routing.json')
    require(rec['stamp']==check() and rec['routing']==hashfile(folder/'routing.json') and
            rec['order']==keyset(q) and rec['arms']==list(r.ARM_IDS) and
            all(hashfile(folder/(k+'.npy'))==v for k,v in route['hashes'].items())
            and rec['scores_sha256']==hashfile(folder/'scores.npy'),'severity replay changed')
    return q,np.load(folder/'scores.npy',allow_pickle=False),np.load(folder/'choices.npy',allow_pickle=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=('preview','seal','replay','verify'))
    ap.add_argument('--tests',type=Path)
    args=ap.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    if args.mode=='preview':
        preview()
    elif args.mode=='seal':
        seal(args.tests)
    else:
        for p,d in SPLITS:
            stage(p,d,args.mode=='verify')
