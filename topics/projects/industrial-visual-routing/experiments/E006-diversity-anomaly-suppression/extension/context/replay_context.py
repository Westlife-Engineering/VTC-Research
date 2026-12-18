"""Lock formula choices and their diagnostics before any query scores are gathered."""
import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np

from analysis6 import checked_csv
from common6 import (ALL, DS, HERE, allocate, cohort, digest, hashfile, keyset,
                     load, put, require, run_dir)
import routing as r
from cache_maps import open_column, path_for
from normal_support import reference, stable_array
import policy
from policy_run import SPLITS, fixed
import policy_run as first
from response_audit import responses
from response_plan import TAG
from stage6 import load_scores
from statistics6 import calibrate, read_calibration, write_calibration
from verification.archived import install

sys.path.insert(1,str(r.DIR.parent))
from development import collection

SEAL=r.RUN/'protocol.json'
FILES=('PLAN.md','evidence.py','routing.py','replay_context.py','test_routing.py','context_stats.py',
       '../adaptive/policy_statistics.py','../development.py','../paired_subset.py')


def tag(phase,ds):
    return 'context-'+path_for(ds,phase).name


def sources():
    return {a:hashfile(r.DIR/a) for a in FILES}


def seal(tests):
    spec=dict(parent=install(),previous=first.check(),sources=sources(),design=r.inventory(),
              tests=str(tests),test_sha256=hashfile(tests),preview=hashfile(r.OUT/'development.csv'),
              inputs={first.tag(p,d):hashfile(run_dir(first.tag(p,d))/'accepted.json') for p,d in SPLITS},
              keys={tag(p,d):keyset(cohort(d,p)[1]) for p,d in SPLITS},
              seed=42,draws=2000,threshold='product order statistic ceil(.95*n), score > cut')
    expect=' '.join(['verified',spec['sources']['evidence.py'],spec['sources']['routing.py'],
                    digest(spec['design'])])
    require(tests.read_text().splitlines()[-1]==expect and not SEAL.exists(),'test seal')
    put(SEAL,dict(spec=spec,stamp=digest(spec),frozen=time.time()),pretty=True)
    print('policy seal',check(),flush=True)


def check():
    sealed=load(SEAL)
    s=sealed['spec']
    require(digest(s)==sealed['stamp'] and first.check()==s['previous'] and s['sources']==sources()
            and s['design']==r.inventory() and hashfile(s['tests'])==s['test_sha256']
            and all(hashfile(run_dir(k)/'accepted.json')==v for k,v in s['inputs'].items())
            and s['preview']==hashfile(r.OUT/'development.csv'),'context design drift')
    return sealed['stamp']


def precompute(ds,phase):
    refs,query=cohort(ds,phase)
    scores=open_column(ds,phase,'input')
    grids=open_column(ds,phase,'order')
    selections=np.full((len(query),len(r.ACTIVE)),-1,dtype=np.int16)
    offset=np.full(selections.shape,np.nan)
    direct=np.full((len(query),len(r.SIGNALS)),np.nan)
    ix=[policy.ARMS.index(s) for s in r.FORMULA]
    priority=[]
    for cat in sorted(refs):
        use=[i for i,s in enumerate(query) if s['category']==cat]
        matrices=scores[use,:4]
        orders=grids[use][:,r.ORDER_COLUMNS]
        normal=np.ascontiguousarray(responses(ds,cat)[:,ix])
        selections[use],direct[use]=r.route(matrices,reference(ds,cat),orders,normal)
        offset[use]=r.control_scores(selections[use],normal)
        means,w1=r.normal_properties(normal,r.ANCHOR)
        priority.append(dict(product=cat,n=len(use),means=means.tolist(),w1=w1.tolist(),
                             candidates=list(r.FORMULA)))
    require(np.isin(selections,r.COLS).all() and np.isfinite(offset).all()
            and np.isfinite(direct).all(),'incomplete decision rules')
    return query,selections,direct,offset,priority


def gather(phase,ds,parent,query,selections,direct,offset):
    q,old=load_scores(path_for(ds,phase).name,parent)
    require(keyset(q)==keyset(query),'parent ordering')
    result=r.materialize(old,selections,direct,offset)
    original,prior,choice=first.data(phase,ds)
    require(keyset(original)==keyset(q),'prior ordering')
    # Twelve duplicate switch rules and four feature signals are deliberate witnesses.
    for t in (24,28,32):
        for k,lo,hi in (('extremes','ref_low','ref_high'),('AP_D1','AP192','D1_neighbors_10'),
                        ('SETS_D1','SETS_VLM','D1_neighbors_10'),('AP_high','AP192','ref_high')):
            a=f'H_16x6_{t}_{k}'
            prev=f'SW_{lo}_to_{hi}__16x6_q{1000*t//32}'
            require(np.array_equal(selections[:,r.ACTIVE.index(a)],choice[:,tuple(policy.ROUTES).index(prev)])
                    and np.array_equal(result[:,r.ARM_IDS.index(a)],prior[:,policy.ALL_IDS.index(prev)]),
                    'P1 repeat changed')
    for a in ('8x6','16x6','24x6','joint6'):
        require(np.array_equal(result[:,r.ARM_IDS.index('VIS_'+a)],prior[:,policy.ALL_IDS.index('DIRECT_'+a)]),
                'repeated visual feature drift')
    return result


def preview(verify=False):
    parent=install()
    q,s,d,o,metadata=precompute('KSDD2','dev')
    matrix=gather('dev','KSDD2',parent,q,s,d,o)
    rows=list(collection(q,matrix,r.ARM_IDS))
    print('development',checked_csv(r.OUT/'development.csv',rows,verify))
    for row in rows:
        a=row['arm']
        if a in ('AP192',*r.PRIMARY,*(v for p in r.NEGATIVES for v in p),'VIS_support6','VIS_align6',
                 'VIS_position6','VIS_joint6','H_support6_32_extremes','VIS_16x6'):
            print(a,*(round(row[k],5) for k in ('auroc','ap')),flush=True)


def phase_run(phase,ds,verify=False):
    parent=install()
    stamp=check()
    require(parent==load(SEAL)['spec']['parent'] and (phase,ds) in SPLITS,'wrong split')
    deps=[TAG,first.tag(phase,ds),path_for(ds,phase).name]
    if phase!='dev':
        deps.append(tag('dev','KSDD2'))
    if phase=='test':
        deps.append(tag('cal',ds))
        c=run_dir(deps[-1])/'cuts.json'
        require(hashfile(c)==load(c.parent/'accepted.json')['cuts'] and not c.stat().st_mode&0o222
                and read_calibration(c).arm_ids==r.ARM_IDS,'thresholds not locked')
    files={k:hashfile(run_dir(k)/'accepted.json') for k in deps}
    rid=tag(phase,ds)
    folder=run_dir(rid) if verify else allocate(rid,[run_dir(k).name for k in deps],
          manifest=hashfile(SEAL),experiment=stamp,dataset=ds,phase=phase,receipts=files)
    config=load(folder/'config.json')
    require(config['scope']['experiment']==stamp and config['scope']['receipts']==files
            and config['created']>=load(SEAL)['frozen'],'parent drift')
    if phase=='test':
        require(load(c.parent/'accepted.json')['sealed']<=config['created'],'calibration timing')
    q,s,d,o,priority=precompute(ds,phase)
    require(keyset(q)==load(SEAL)['spec']['keys'][rid],'key drift')
    routes=dict(stamp=stamp,run=folder.name,order=keyset(q),choices=stable_array(folder/'choices.npy',s,verify),
                offsets=stable_array(folder/'offset.npy',o,verify),signals=stable_array(folder/'signal.npy',d,verify),
                keys=list(ALL),paths=list(r.ACTIVE),detectors=list(r.SIGNALS),normal=priority,
                cache=hashfile(path_for(ds,phase)/'receipt.json'))
    before=fixed(folder/'routing.json',routes,verify)
    scores=gather(phase,ds,parent,q,s,d,o)
    entry=dict(stamp=stamp,run=folder.name,dataset=ds,phase=phase,parent=files,
               routing=hashfile(folder/'routing.json'),images=len(q),order=keyset(q),
               logical=len(q)*len(r.ACTIVE),controls=len(q)*(len(r.ADDED)-len(r.ACTIVE)),
               scores_sha256=stable_array(folder/'scores.npy',scores,verify),arms=list(r.ARM_IDS))
    if phase=='cal':
        cal=calibrate(ds,q,scores,arm_ids=r.ARM_IDS)
        original=read_calibration(run_dir('cal-'+ds)/'cuts.json')
        require(all(cal.cuts[c][a]==v for c,entries in original.cuts.items()
                    for a,v in entries.items()),'historical cutoff drift')
        where=folder/'cuts.json'
        if not where.exists() and not verify:
            write_calibration(where,cal)
            where.chmod(0o400)
        require(cal==read_calibration(where) and not where.stat().st_mode&0o222,'calibration mismatch')
        entry.update(cuts=hashfile(where),calibration_sha256=cal.digest,thresholds=len(cal.rows))
    elif phase=='test':
        entry.update(cuts=hashfile(c))
    else:
        checked_csv(r.OUT/'development.csv',list(collection(q,scores,r.ARM_IDS)),True)
    require(check()==stamp,'sources changed')
    rec=fixed(folder/'accepted.json',entry,verify)
    require(rec['sealed']>=before['sealed']>=config['created'],'receipt times')
    print('verified',rid,folder.name,entry['images'],entry['logical'],rec['sealed'],flush=True)


def data(phase,ds):
    folder=run_dir(tag(phase,ds))
    rec=load(folder/'accepted.json')
    route=load(folder/'routing.json')
    q=cohort(ds,phase)[1]
    require(rec['stamp']==check() and rec['routing']==hashfile(folder/'routing.json')
            and route['choices']==hashfile(folder/'choices.npy') and route['offsets']==hashfile(folder/'offset.npy')
            and route['signals']==hashfile(folder/'signal.npy') and rec['scores_sha256']==hashfile(folder/'scores.npy')
            and rec['order']==keyset(q) and rec['arms']==list(r.ARM_IDS),'context identity')
    return (q,*(np.load(folder/(k+'.npy'),allow_pickle=False) for k in ('scores','choices','offset')))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('preview','seal','dev','cal','test','verify'))
    ap.add_argument('--tests',type=Path)
    args=ap.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    if args.action=='preview':
        preview()
    elif args.action=='seal':
        seal(args.tests)
    else:
        for p,d in SPLITS:
            if args.action in ('verify',p):
                phase_run(p,d,args.action=='verify')
