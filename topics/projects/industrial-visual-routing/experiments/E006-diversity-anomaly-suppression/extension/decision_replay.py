"""Immutable assignment and score replay for one-answer policies with a P6 witness."""
import time
import numpy as np

from analysis6 import checked_csv
from common6 import (ALL, allocate, cohort, hashfile, keyset, load, require, run_dir)
from statistics6 import calibrate, read_calibration, write_calibration
from development import collection
from normal_support import stable_array
from policy_run import fixed, SPLITS
import replay_local as previous


def retrieve(policy,phase,ds,q,routed):
    p=policy.design
    pq,old,aux=previous.data(phase,ds,previous.check())
    require(keyset(pq)==keyset(q),'different queries')
    selected=routed['choices']
    values=p.gather(old[:,:len(ALL)],selected,routed['shift'])
    for a,b in p.REFERENCE.items():
        require(np.array_equal(selected[:,p.PATHS.index(a)],aux['choices'][:,previous.c.PATHS.index(b)]),
                'inconsistent historical choices '+a)
        for prefix in ('','REM_','ONLY_'):
            require(np.array_equal(values[:,p.ARMS.index(prefix+a)],
                                    old[:,previous.c.ARM_IDS.index(prefix+b)]),
                    'historical score drift '+a)
    return values


def preview(policy,verify):
    p=policy.design
    ds='KSDD2'
    q,routed=policy.choose('dev',ds)
    result=retrieve(policy,'dev',ds,q,routed)
    table=list(collection(q,result,p.ARMS))
    print('dev',checked_csv(policy.OUT/'development.csv',table,verify),flush=True)
    for k in ('ap','auroc'):
        best=sorted(table[len(ALL):len(ALL)+len(p.PATHS)],key=lambda row:-row[k])
        print(k,[(v['arm'],round(v[k],6)) for v in best[:5]],flush=True)
    checked_csv(policy.OUT/'inventory.csv',list(p.DESIGN.values()),verify)


def dependencies(policy,phase,ds):
    require((phase,ds) in SPLITS,'unknown split')
    deps=[previous.tag(phase,ds),*policy.INPUTS]
    if phase!='dev':
        deps.append(policy.tag('dev','KSDD2'))
    if phase=='test':
        deps.append(policy.tag('cal',ds))
    return deps


def stage(policy,phase,ds,verify):
    begin,cpu=time.time(),time.process_time()
    stamp=policy.check()
    spec=load(policy.LOCK)
    p=policy.design
    deps=dependencies(policy,phase,ds)
    if phase=='test':
        cal=run_dir(deps[-1])
        cut=cal/'cuts.json'
        require(hashfile(cut)==load(cal/'accepted.json')['cuts'] and not cut.stat().st_mode&0o222
                and read_calibration(cut).arm_ids==p.ARMS,'calibration gate')
    parents={k:hashfile(run_dir(k)/'accepted.json') for k in deps}
    name=policy.tag(phase,ds)
    folder=run_dir(name) if verify else allocate(name,[run_dir(k).name for k in deps],
            experiment=stamp,seal=hashfile(policy.LOCK),phase=phase,dataset=ds,parents_sha=parents)
    cfg=load(folder/'config.json')
    require(cfg['scope']['experiment']==stamp and cfg['scope']['parents_sha']==parents
            and cfg['scope']['seal']==hashfile(policy.LOCK)
            and cfg['created']>=spec['sealed'],'parent dependency')
    if phase=='test':
        require(cfg['created']>=load(cal/'accepted.json')['sealed'],'test before thresholds')
    q,routed=policy.choose(phase,ds)
    require(keyset(q)==spec['spec']['keys'][name],'query keys')
    arrays={k:stable_array(folder/(k+'.npy'),v,verify) for k,v in routed.items()}
    decision=fixed(folder/'routing.json',dict(stamp=stamp,order=keyset(q),run=folder.name,
                  paths=list(p.PATHS),columns=list(ALL),arrays=arrays),verify)
    result=retrieve(policy,phase,ds,q,routed)
    info=dict(stamp=stamp,order=keyset(q),run=folder.name,dataset=ds,phase=phase,images=len(q),
              parents=parents,routing=hashfile(folder/'routing.json'),arms=list(p.ARMS),
              logical=len(q)*len(p.PATHS),diagnostics=len(q)*(len(p.ARMS)-len(ALL)-len(p.PATHS)),
              scores=stable_array(folder/'scores.npy',result,verify))
    if phase=='cal':
        cuts=calibrate(ds,q,result,arm_ids=p.ARMS)
        old=read_calibration(run_dir(previous.tag(phase,ds))/'cuts.json')
        lookup={a:a for a in ALL}
        for prefix in ('','ONLY_','REM_'):
            lookup.update({prefix+a:prefix+b for a,b in p.REFERENCE.items()})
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
        checked_csv(policy.OUT/'development.csv',list(collection(q,result,p.ARMS)),True)
    require(stamp==policy.check(),'protocol changed')
    done=fixed(folder/'accepted.json',info,verify)
    require(done['sealed']>=decision['sealed']>=cfg['created'],'causal order')
    print('accepted',name,len(q),info['logical'],folder.name,'wall',time.time()-begin,
          'cpu',time.process_time()-cpu,flush=True)


def data(policy,phase,ds,stamp):
    p=policy.design
    folder=run_dir(policy.tag(phase,ds))
    rec=load(folder/'accepted.json')
    choice=load(folder/'routing.json')
    q=cohort(ds,phase)[1]
    require(rec['stamp']==stamp==choice['stamp'] and rec['order']==choice['order']==keyset(q)
            and rec['routing']==hashfile(folder/'routing.json') and tuple(rec['arms'])==p.ARMS
            and tuple(choice['paths'])==p.PATHS and rec['scores']==hashfile(folder/'scores.npy')
            and all(hashfile(folder/(k+'.npy'))==h for k,h in choice['arrays'].items())
            and set(rec['parents'])==set(dependencies(policy,phase,ds))
            and all(hashfile(run_dir(k)/'accepted.json')==h for k,h in rec['parents'].items()),
            'invalid study provenance')
    def read(k):
        return np.load(folder/(k+'.npy'),allow_pickle=False,mmap_mode='r')
    return q,read('scores'),{k:read(k) for k in choice['arrays']}
