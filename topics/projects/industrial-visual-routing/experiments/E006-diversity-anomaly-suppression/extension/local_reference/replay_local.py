"""Predeclare the local-reference experiment and seal one selector before reading each answer."""
import argparse
from pathlib import Path
import time
import unittest

import numpy as np

from analysis6 import checked_csv
from common6 import (ALL, DS, allocate, cohort, digest, hashfile, keyset, load,
                     put, require, run_dir)
import choice as c
from profiles import DIR, OUT, RUN, normal_response, open_column, reference, risk
import experiment as previous
from development import collection
from normal_support import stable_array
from policy_run import fixed, SPLITS
from response_plan import TAG
from statistics6 import calibrate, read_calibration, write_calibration
from verification.archived import install

LOCK=RUN/'seal.json'
FILES=('PLAN.md','profiles.py','choice.py','replay_local.py','assess_local.py',
       'test_local.py','../route_statistics.py','../paired_subset.py',
       '../conditional/resample.py','../severity/risk.py','../severity/experiment.py',
       '../adaptive/cache_maps.py','../adaptive/normal_support.py',
       '../adaptive/response_plan.py','../adaptive/response_audit.py','../arm_summary.py',
       '../../mechanism6.py')


def tag(phase,ds):
    return 'localref-'+('dev' if phase=='dev' else phase+'-'+ds)


def files():
    return {k:hashfile(DIR/k) for k in FILES}


def choose(phase,ds):
    refs,q=cohort(ds,phase)
    x=open_column(ds,phase,'input')
    n=len(q)
    selected=np.full((n,len(c.PATHS)),-1,dtype=np.int16)
    shift=np.full(selected.shape,np.nan)
    aux=np.full((n,len(c.GATES)+1),np.nan)
    near=np.full((n,len(c.DESCRIPTION),12),-1,dtype=np.int16)
    for cat in sorted(refs):
        ids=[i for i,s in enumerate(q) if s['category']==cat]
        require(not {q[i]['group_id'] for i in ids}&{s['group_id'] for s in refs[cat]},
                'query overlaps a normal group')
        selected[ids],shift[ids],aux[ids],near[ids]=c.route(
            x[ids,:4],reference(ds,cat),normal_response(ds,cat))
    require(np.isin(selected,c.HOST).all() and np.isfinite(shift).all()
            and np.isfinite(aux).all() and near.min()>=0,'unassigned controls')
    return q,dict(choices=selected,shift=shift,features=aux,neighbors=near)


def score(phase,ds,q,routed):
    tq,ts,tc=previous.data(phase,ds)
    require(keyset(tq)==keyset(q),'prior order')
    selected=routed['choices']
    result=c.gather(ts[:,:len(ALL)],selected,routed['shift'])
    for a,b in c.REPLAY.items():
        require(np.array_equal(selected[:,c.PATHS.index(a)],tc[:,risk.PATHS.index(b)]),
                'historical policy drift '+a)
        for prefix in ('','REM_','ONLY_'):
            require(np.array_equal(result[:,c.ARM_IDS.index(prefix+a)],
                            ts[:,risk.ARM_IDS.index(prefix+b)]),'historical readout drift '+a)
    return result


def preview(verify):
    install()
    ds='KSDD2'
    q,routed=choose('dev',ds)
    result=score('dev',ds,q,routed)
    table=list(collection(q,result,c.ARM_IDS))
    print('dev',checked_csv(OUT/'development.csv',table,verify),flush=True)
    for field in ('ap','auroc'):
        best=sorted(table[len(ALL):len(ALL)+len(c.PATHS)],key=lambda v:-v[field])
        print(field,[(r['arm'],round(r[field],5)) for r in best[:4]],flush=True)
    checked_csv(OUT/'inventory.csv',list(c.PROBES.values()),verify)


def additional():
    return {k:hashfile(OUT/(k+'.csv')) for k in ('prediction','development','inventory')}


def seal():
    parent=install()
    before=files()
    preview(True)
    suite=unittest.defaultTestLoader.loadTestsFromName('test_local')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    require(not LOCK.exists() and result.wasSuccessful() and not result.skipped
            and result.testsRun>=6 and before==files(),'tests or version')
    spec=dict(parent=parent,prior=previous.check(),sources=before,tests=result.testsRun,
              design=c.inventory(),dev=additional(),seed=42,draws=2000,
              normal=hashfile(run_dir(TAG)/'accepted.json'),
              receipts={previous.tag(p,d):hashfile(run_dir(previous.tag(p,d))/'accepted.json')
                        for p,d in SPLITS},keys={tag(p,d):keyset(cohort(d,p)[1]) for p,d in SPLITS})
    put(LOCK,dict(stamp=digest(spec),spec=spec,sealed=time.time()))
    print('sealed',check(),flush=True)


def check():
    record=load(LOCK)
    spec=record['spec']
    require(digest(spec)==record['stamp'] and previous.check()==spec['prior'] and files()==spec['sources']
            and spec['dev']==additional() and spec['design']==c.inventory()
            and spec['normal']==hashfile(run_dir(TAG)/'accepted.json') and
            all(hashfile(run_dir(name)/'accepted.json')==sig for name,sig in spec['receipts'].items()),
            'local reference study changed')
    return record['stamp']


def stage(phase,ds,verify):
    begin,cpu=time.time(),time.process_time()
    stamp=check()
    spec=load(LOCK)
    require((phase,ds) in SPLITS,'wrong split')
    deps=[previous.tag(phase,ds),TAG]
    if phase!='dev':
        deps.append(tag('dev','KSDD2'))
    if phase=='test':
        deps.append(tag('cal',ds))
        cal=run_dir(deps[-1])
        cut=cal/'cuts.json'
        require(hashfile(cut)==load(cal/'accepted.json')['cuts'] and not cut.stat().st_mode&0o222
                and read_calibration(cut).arm_ids==c.ARM_IDS,'calibration gate')
    parents={k:hashfile(run_dir(k)/'accepted.json') for k in deps}
    name=tag(phase,ds)
    folder=run_dir(name) if verify else allocate(name,[run_dir(k).name for k in deps],
            experiment=stamp,seal=hashfile(LOCK),phase=phase,dataset=ds,parents_sha=parents)
    cfg=load(folder/'config.json')
    require(cfg['scope']['experiment']==stamp and cfg['scope']['parents_sha']==parents and
            cfg['created']>=spec['sealed'],'parent dependency')
    if phase=='test':
        require(cfg['created']>=load(cal/'accepted.json')['sealed'],'test before thresholds')
    q,routed=choose(phase,ds)
    require(keyset(q)==spec['spec']['keys'][name],'query keys')
    arrays={k:stable_array(folder/(k+'.npy'),v,verify) for k,v in routed.items()}
    decision=fixed(folder/'routing.json',dict(stamp=stamp,order=keyset(q),run=folder.name,
                  paths=list(c.PATHS),columns=list(ALL),arrays=arrays),verify)
    result=score(phase,ds,q,routed)
    info=dict(stamp=stamp,order=keyset(q),run=folder.name,dataset=ds,phase=phase,images=len(q),
              parents=parents,routing=hashfile(folder/'routing.json'),arms=list(c.ARM_IDS),
              logical=len(q)*len(c.PATHS),diagnostics=2*len(q)*len(c.PATHS),
              scores=stable_array(folder/'scores.npy',result,verify))
    if phase=='cal':
        cuts=calibrate(ds,q,result,arm_ids=c.ARM_IDS)
        old=read_calibration(run_dir(previous.tag(phase,ds))/'cuts.json')
        lookup={a:a for a in ALL}
        for prefix in ('','ONLY_','REM_'):
            lookup.update({prefix+a:prefix+b for a,b in c.REPLAY.items()})
        require(all(cuts.cuts[k][a]==row[b] for k,row in old.cuts.items()
                    for a,b in lookup.items()),'parent cutoff mismatch')
        file=folder/'cuts.json'
        if not verify and not file.exists():
            write_calibration(file,cuts)
            file.chmod(0o400)
        require(read_calibration(file)==cuts and not file.stat().st_mode&0o222,'wrong thresholds')
        info.update(cuts=hashfile(file),cut_count=len(cuts.rows),cut_digest=cuts.digest)
    elif phase=='test':
        info.update(cuts=hashfile(cut))
    else:
        checked_csv(OUT/'development.csv',list(collection(q,result,c.ARM_IDS)),True)
    require(stamp==check(),'protocol changed')
    done=fixed(folder/'accepted.json',info,verify)
    require(done['sealed']>=decision['sealed']>=cfg['created'],'causal order')
    print('accepted',name,len(q),info['logical'],folder.name,'wall',time.time()-begin,
          'cpu',time.process_time()-cpu,flush=True)


def data(phase,ds,stamp):
    folder=run_dir(tag(phase,ds))
    rec=load(folder/'accepted.json')
    choice=load(folder/'routing.json')
    q=cohort(ds,phase)[1]
    require(rec['stamp']==stamp==choice['stamp'] and rec['order']==choice['order']==keyset(q)
            and rec['routing']==hashfile(folder/'routing.json') and tuple(rec['arms'])==c.ARM_IDS
            and tuple(choice['paths'])==c.PATHS and rec['scores']==hashfile(folder/'scores.npy')
            and all(hashfile(folder/(k+'.npy'))==h for k,h in choice['arrays'].items())
            and all(hashfile(run_dir(k)/'accepted.json')==h for k,h in rec['parents'].items()),
            'invalid local response provenance')
    def read(k):
        return np.load(folder/(k+'.npy'),allow_pickle=False,mmap_mode='r')
    return q,read('scores'),{k:read(k) for k in choice['arrays']}


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('action',choices=('preview','seal','replay'))
    arg.add_argument('--verify',action='store_true')
    opts=arg.parse_args()
    if opts.action=='preview':
        preview(opts.verify)
    elif opts.action=='seal':
        seal()
    else:
        install()
        for phase,ds in SPLITS:
            stage(phase,ds,opts.verify)
