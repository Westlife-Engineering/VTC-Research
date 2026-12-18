"""Seal the routing functions and choices before gathering scores from the E006 archive."""
import argparse
import os
from pathlib import Path
import time

import numpy as np

from analysis6 import checked_csv
from cache_maps import open_column, path_for
from common6 import (ALL, DS, HERE, R, allocate, cohort, digest, hashfile, keyset, load, put, require,
                     run_dir)
from normal_support import AR, HERE_A, reference, stable_array
import policy
from response_audit import OUT, responses
from response_plan import TAG
from stage6 import load_scores
from statistics6 import calibrate, read_calibration, write_calibration
from verification.archived import install

PROTOCOL=AR/'policy-seal.json'
FILES=('POLICY.md','cache_maps.py','normal_support.py','policy.py','policy_run.py','test_policy.py',
       'response_plan.py','response_audit.py','policy_statistics.py')
SPLITS=(('dev','KSDD2'),*((phase,ds) for phase in ('cal','test') for ds in DS))


def version():
    return {f:hashfile(HERE_A/f) for f in FILES}


def tag(phase,ds):
    return 'adaptive-'+('dev' if phase=='dev' else phase+'-'+ds)


def seal(tests):
    spec=dict(parent=install(),sources=version(),grid=policy.inventory(),anchors=list(ALL),
              normal=hashfile(run_dir(TAG)/'accepted.json'),extension=hashfile(R/'extension/manifest.json'),
              test_log=str(tests),test_sha256=hashfile(tests),
              queries={tag(p,d):keyset(cohort(d,p)[1]) for p,d in SPLITS},
              parent_inputs={path_for(d,p).name:hashfile(run_dir(path_for(d,p).name)/'accepted.json')
                             for p,d in SPLITS},
              statistics={x:hashfile(HERE/x) for x in ('statistics6.py','stats_tables6.py',
                                                       'stats_bootstrap6.py')},
              seed=42,draws=2000,threshold='per product ceil(.95 n), strictly greater')
    require(tests.read_text().splitlines()[-1]==
            'verified '+spec['sources']['policy.py']+' '+digest(spec['grid']),'unit test not current')
    require(not PROTOCOL.exists(),'policy already sealed')
    put(PROTOCOL,dict(spec=spec,stamp=digest(spec),frozen=time.time()),pretty=True)
    print('policy seal',check(),flush=True)


def check():
    seal=load(PROTOCOL)
    obj=seal['spec']
    require(digest(obj)==seal['stamp'] and obj['sources']==version()
            and obj['normal']==hashfile(run_dir(TAG)/'accepted.json') and obj['grid']==policy.inventory()
            and all(hashfile(run_dir(k)/'accepted.json')==h for k,h in obj['parent_inputs'].items())
            and obj['test_sha256']==hashfile(obj['test_log'])
            and all(hashfile(HERE/x)==h for x,h in obj['statistics'].items()),'policy drift')
    return seal['stamp']


def sources(phase,ds):
    deps=[TAG,path_for(ds,phase).name]
    if phase!='dev':
        deps.append(tag('dev','KSDD2'))
    if phase=='test':
        deps.append(tag('cal',ds))
    files={k:hashfile(run_dir(k)/'accepted.json') for k in deps}
    if phase=='test':
        path=run_dir(tag('cal',ds))
        c=path/'cuts.json'
        require(hashfile(c)==load(path/'accepted.json')['cuts'] and not c.stat().st_mode & 0o222
                and read_calibration(c).arm_ids==policy.ALL_IDS,'must seal all cuts first')
    return deps,files


def fixed(path,data,verify):
    if not path.exists() and not verify:
        put(path,dict(**data,sealed=time.time()))
    rec=load(path)
    require({k:v for k,v in rec.items() if k!='sealed'}==data,'changed receipt '+str(path))
    return rec


def phase_run(phase,ds,verify=False):
    parent=install()
    stamp=check()
    require(parent==load(PROTOCOL)['spec']['parent'] and (phase,ds) in SPLITS,'wrong archive')
    deps,files=sources(phase,ds)
    rid=tag(phase,ds)
    if verify:
        folder=run_dir(rid)
    else:
        folder=allocate(rid,[run_dir(k).name for k in deps],dataset=ds,phase=phase,
                        manifest=hashfile(PROTOCOL),experiment=stamp,receipts=files)
    meta=load(folder/'config.json')
    require(meta['scope']['experiment']==stamp and meta['scope']['receipts']==files,'stage mismatch')
    if phase=='test':
        require(load(run_dir(tag('cal',ds))/'accepted.json')['sealed']<=meta['created'],'timing')
    refs,query=cohort(ds,phase)
    maps=open_column(ds,phase,'input')
    require(keyset(query)==load(PROTOCOL)['spec']['queries'][rid],'sample key drift')
    groups={}
    selections=np.full((len(query),len(policy.ROUTES)),-1,dtype=np.int16)
    counts=[]
    names=[]
    for cat in sorted(refs):
        use=[i for i,s in enumerate(query) if s['category']==cat]
        bank=reference(ds,cat)
        means=responses(ds,cat).mean(axis=0)
        local=policy.dispatch(maps[use,:4],bank,means,[query[i]['sha256'] for i in use])
        chosen,risk,flags,selection=local
        selections[use]=chosen
        groups[cat]=(use,means,local)
        names.append(dict(dataset=ds,phase=phase,category=cat,n=len(use),
                          low=ALL[selection[policy.LO]],high=ALL[selection[policy.HI]]))
        for (sig,q),mask in flags.items():
            counts.append(dict(dataset=ds,phase=phase,category=cat,signal=sig,q_milli=q,
                               n=len(use),higher_branch=int(mask.sum())))
    require((selections>=0).all() and np.isin(selections,[ALL.index(a) for a in policy.FORMULA]).all(),
            'missing non-formula or invalid arm')
    sid=stable_array(folder/'choices.npy',selections,verify)
    choice=dict(stamp=stamp,run=folder.name,order=keyset(query),names=names,gates=counts,
                arm_order=list(policy.ROUTES),indices=list(ALL),choice_sha256=sid,
                cache=hashfile(path_for(ds,phase)/'receipt.json'))
    locked=fixed(folder/'routing.json',choice,verify)
    # No test or calibration LM score is exposed to the dispatch function.
    query_old,old=load_scores(path_for(ds,phase).name,parent)
    require(keyset(query_old)==keyset(query),'order drift')
    scores=np.full((len(query),len(policy.ALL_IDS)),np.nan,dtype=np.float64)
    for use,means,(chosen,risk,flags,selection) in groups.values():
        scores[use]=policy.materialize(old[use],chosen,means,risk,flags,selection)
    require(np.array_equal(scores[:,:len(ALL)],old) and np.isfinite(scores).all() and
            np.array_equal(scores[:,len(ALL):len(ALL)+len(policy.ROUTES)],
                           np.take_along_axis(old,selections,axis=1)),'gather mismatch')
    info=dict(stamp=stamp,run=folder.name,dataset=ds,phase=phase,parent=files,
              routing=hashfile(folder/'routing.json'),images=len(query),order=keyset(query),
              logical=len(query)*len(policy.ROUTES),controls=len(query)*len(policy.DIAGNOSTICS),
              scores_sha256=stable_array(folder/'scores.npy',scores,verify),arms=list(policy.ALL_IDS))
    if phase=='cal':
        cal=calibrate(ds,query,scores,arm_ids=policy.ALL_IDS)
        original=read_calibration(run_dir('cal-'+ds)/'cuts.json')
        require(all(cal.cuts[c][a]==v for c,entries in original.cuts.items()
                    for a,v in entries.items()),'historical cutoff drift')
        path=folder/'cuts.json'
        if not path.exists() and not verify:
            write_calibration(path,cal)
            path.chmod(0o400)
        require(cal==read_calibration(path) and not path.stat().st_mode & 0o222,'calibration mismatch')
        info.update(cuts=hashfile(path),calibration_sha256=cal.digest,thresholds=len(cal.rows))
    elif phase=='test':
        info.update(cuts=hashfile(run_dir(tag('cal',ds))/'cuts.json'))
    require(check()==stamp,'sources changed')
    receipt=fixed(folder/'accepted.json',info,verify)
    require(receipt['sealed']>=locked['sealed']>=meta['created'],'receipt times')
    print('verified',rid,folder.name,info['images'],info['logical'],receipt['sealed'],flush=True)


def data(phase,ds):
    folder=run_dir(tag(phase,ds))
    items=cohort(ds,phase)[1]
    rec=load(folder/'accepted.json')
    route=load(folder/'routing.json')
    require(rec['stamp']==check() and rec['routing']==hashfile(folder/'routing.json')
            and route['choice_sha256']==hashfile(folder/'choices.npy') and
            rec['scores_sha256']==hashfile(folder/'scores.npy') and
            rec['order']==keyset(items) and rec['arms']==list(policy.ALL_IDS),'unsealed adaptive data')
    return items,np.load(folder/'scores.npy',allow_pickle=False),np.load(folder/'choices.npy',allow_pickle=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('seal','dev','cal','test','verify'))
    parser.add_argument('--tests',type=Path)
    args=parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    if args.action=='seal':
        seal(args.tests)
    else:
        for p,d in SPLITS:
            if args.action in ('verify',p):
                phase_run(p,d,args.action=='verify')
