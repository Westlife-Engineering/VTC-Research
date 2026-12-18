"""Freeze product gates for all images before querying any new score matrix."""
import argparse
import os
from pathlib import Path
import time

import numpy as np

from analysis6 import checked_csv
from common6 import (ALL, DS, allocate, cohort, digest, hashfile, keyset, load, put, require, run_dir)
import grid as g
import experiment as severity
import freeze as parent
from cache_maps import open_column
from normal_support import reference, stable_array
from response_audit import responses
from policy_run import SPLITS, fixed
from statistics6 import calibrate, read_calibration, write_calibration
from verification.archived import install
from stages import load_scores

LOCK=g.RUN/'protocol.json'
FILES=('PLAN.md','grid.py','prepare.py','resample.py','effects.py','test_conditional.py',
       '../contrasts.py','../severity/risk.py','../adaptive/normal_support.py')


def tag(phase,ds):
    return 'conditional-'+parent.original(phase,ds)


def inputs():
    return {n:hashfile(g.DIR/n) for n in FILES}


def seal(tests):
    source=inputs()
    rev=digest(dict(sources=source,grid=g.inventory()))
    require(tests.read_text().splitlines()[-1]=='verified '+rev and not LOCK.exists(),'tests or attempt')
    spec=dict(archive=install(),sources=source,inventory=g.inventory(),severity=severity.check(),
              parent=parent.check(),tests=str(tests),tests_sha256=hashfile(tests),
              previous={severity.tag(p,d):hashfile(run_dir(severity.tag(p,d))/'accepted.json')
                        for p,d in SPLITS},keys={tag(p,d):keyset(cohort(d,p)[1]) for p,d in SPLITS},
              seed=42,reps=2000)
    put(LOCK,dict(spec=spec,stamp=digest(spec),frozen=time.time()))
    print('conditional seal',check(),flush=True)


def check():
    obj=load(LOCK)
    s=obj['spec']
    require(digest(s)==obj['stamp'] and inputs()==s['sources'] and s['inventory']==g.inventory()
            and s['severity']==severity.check() and s['parent']==parent.check()
            and all(hashfile(run_dir(k)/'accepted.json')==v for k,v in s['previous'].items())
            and hashfile(s['tests'])==s['tests_sha256'],'conditional seal changed')
    return obj['stamp']


def precompute(phase,ds,verify):
    stamp=check()
    name=tag(phase,ds)
    refs,query=cohort(ds,phase)
    key=keyset(query)
    require((phase,ds) in SPLITS and key==load(LOCK)['spec']['keys'][name],'gate split')
    maps=open_column(ds,phase,'input')
    state=np.full((len(query),5),-1,dtype='<i2')
    z=np.full(len(query),np.nan)
    ix=[g.risk.policy.ARMS.index(a) for a in g.risk.FORMULA]
    for cat in sorted(refs):
        indices=[i for i,row in enumerate(query) if row['category']==cat]
        normal=np.ascontiguousarray(responses(ds,cat)[:,ix])
        state[indices],z[indices]=g.gate(maps[indices,:4],reference(ds,cat),normal)
    require(np.isfinite(z).all() and np.array_equal(state[:,0],z>=2.)
            and np.isin(state[:,1:],g.risk.COLUMNS).all(),'frozen risk')
    old=run_dir(severity.tag(phase,ds))
    prior=np.load(old/'choices.npy',allow_pickle=False)
    require(load(old/'routing.json')['hashes']['choices']==hashfile(old/'choices.npy') and
            np.array_equal(state[:,3:],prior[:,[g.risk.PATHS.index(a) for a in g.SUPPORT]]),'P3 witness')
    folder=g.RUN/'risk'/name
    folder.mkdir(exist_ok=True,parents=True)
    ids={'gate':stable_array(folder/'gate.npy',state,verify),'z':stable_array(folder/'z.npy',z,verify)}
    rec=fixed(folder/'gate.json',dict(stamp=stamp,order=key,phase=phase,dataset=ds,hashes=ids),verify)
    require(rec['sealed']>=load(LOCK)['frozen'],'before protocol')
    print('risk',ds,phase,len(query),int(state[:,0].sum()),rec['sealed'],flush=True)


def bank(verify):
    stamp=check()
    for p,d in SPLITS:
        precompute(p,d,verify)
    files={tag(p,d):hashfile(g.RUN/'risk'/tag(p,d)/'gate.json') for p,d in SPLITS}
    fixed(g.RUN/'risk/complete.json',dict(stamp=stamp,files=files),verify)


def state(phase,ds,stamp):
    name=tag(phase,ds)
    folder=g.RUN/'risk'/name
    spec=load(g.RUN/'risk/complete.json')
    record=load(folder/'gate.json')
    require(stamp==spec['stamp']==record['stamp'] and spec['files'][name]==hashfile(folder/'gate.json')
            and record['order']==keyset(cohort(ds,phase)[1]) and
            all(hashfile(folder/(k+'.npy'))==v for k,v in record['hashes'].items()),'gate changed')
    return np.load(folder/'gate.npy',allow_pickle=False)


def stage(phase,ds,verify):
    stamp=check()
    require((phase,ds) in SPLITS,'stage')
    used=state(phase,ds,stamp)
    deps=[parent.tag(phase,ds),severity.tag(phase,ds)]
    if phase!='dev':
        deps.append(tag('dev','KSDD2'))
    if phase=='test':
        deps.append(tag('cal',ds))
        c=run_dir(deps[-1])/'cuts.json'
        require(not c.stat().st_mode&0o222 and hashfile(c)==load(c.parent/'accepted.json')['cuts']
                and read_calibration(c).arm_ids==g.ARMS,'uncalibrated test')
    signatures={k:hashfile(run_dir(k)/'accepted.json') for k in deps}
    name=tag(phase,ds)
    folder=run_dir(name) if verify else allocate(name,[run_dir(k).name for k in deps],
               experiment=stamp,manifest=hashfile(LOCK),phase=phase,dataset=ds,
               decisions=hashfile(g.RUN/'risk/complete.json'),receipts=signatures)
    config=load(folder/'config.json')
    require(config['scope']['experiment']==stamp and config['scope']['receipts']==signatures
            and config['scope']['decisions']==hashfile(g.RUN/'risk/complete.json') and
            config['created']>=load(g.RUN/'risk/complete.json')['sealed'],'conditional parents')
    if phase=='test':
        require(config['created']>=load(c.parent/'accepted.json')['sealed'],'calibration timing')
    q,readouts=load_scores(phase,ds,load(LOCK)['spec']['parent'])
    scores=g.gather(readouts,used)
    prior,ps,_=severity.data(phase,ds)
    require(keyset(prior)==keyset(q) and np.array_equal(ps[:,:len(ALL)],scores[:,:len(ALL)])
           and all(np.array_equal(ps[:,g.risk.ARM_IDS.index(a)],scores[:,g.ARMS.index(a)])
                   for a in g.SUPPORT),'incompatible score parents')
    info=dict(stamp=stamp,run=folder.name,phase=phase,dataset=ds,parent=signatures,
              images=len(q),order=keyset(q),arms=list(g.ARMS),logical=len(q)*len(g.PATHS),
              scores_sha256=stable_array(folder/'scores.npy',scores,verify),decisions=config['scope']['decisions'])
    if phase=='cal':
        cal=calibrate(ds,q,scores,arm_ids=g.ARMS)
        old=read_calibration(run_dir(parent.tag(phase,ds))/'cuts.json')
        p=read_calibration(run_dir(severity.tag(phase,ds))/'cuts.json')
        require(all(cal.cuts[k][a]==v for k,row in old.cuts.items() for a,v in row.items())
                and all(cal.cuts[k][a]==row[a] for k,row in p.cuts.items() for a in g.SUPPORT),'cutoff drift')
        path=folder/'cuts.json'
        if not path.exists() and not verify:
            write_calibration(path,cal)
            path.chmod(0o400)
        require(not path.stat().st_mode&0o222 and read_calibration(path)==cal,'calibration drift')
        info.update(cuts=hashfile(path),thresholds=len(cal.rows),calibration_sha256=cal.digest)
    elif phase=='test':
        info.update(cuts=hashfile(c))
    elif phase=='dev':
        from development import collection
        report=list(collection(q,scores,g.ARMS))
        info['development']=checked_csv(g.OUT/'development.csv',report,verify)
        for label,seq in [('grid',g.CROSS),('margin',g.MARGIN)]:
            candidates=set(seq)
            best=sorted((r for r in report if r['arm'] in candidates),key=lambda row:-row['ap'])[:3]
            print('development',label,[(r['arm'],r['ap']) for r in best],flush=True)
    require(check()==stamp,'conditional implementation changed')
    rec=fixed(folder/'accepted.json',info,verify)
    print('verified',name,folder.name,len(q),rec['logical'],rec['sealed'],flush=True)


def get(phase,ds,stamp):
    folder=run_dir(tag(phase,ds))
    rec=load(folder/'accepted.json')
    q=cohort(ds,phase)[1]
    require(stamp==rec['stamp'] and rec['order']==keyset(q) and rec['arms']==list(g.ARMS) and
            rec['decisions']==hashfile(g.RUN/'risk/complete.json') and all(
            hashfile(run_dir(k)/'accepted.json')==h for k,h in rec['parent'].items())
            and hashfile(folder/'scores.npy')==rec['scores_sha256'],'conditional evidence')
    return q,np.load(folder/'scores.npy',allow_pickle=False,mmap_mode='r')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=('seal','risk','dev','cal','test'))
    ap.add_argument('dataset',nargs='?',choices=DS,default='KSDD2')
    ap.add_argument('--tests',type=Path)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    if args.phase=='seal':
        seal(args.tests)
    else:
        install()
        if args.phase=='risk':
            bank(args.verify)
        else:
            stage(args.phase,args.dataset,args.verify)
