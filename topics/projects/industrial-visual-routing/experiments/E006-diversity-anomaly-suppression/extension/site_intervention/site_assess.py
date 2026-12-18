"""Signed 120-column assessment of the AP192 interventions."""
import argparse
from itertools import product
import os
import time
import unittest

import numpy as np

import site_plan as plan
from site_routes import ARMS as NEW, K, REMOVALS, ADDITIONS
from site_accept import load_scores
from common6 import ALL, DS, R, digest, hashfile, load, put, require, run_dir
from statistics6 import calibrate, read_calibration
from draw_run import registered
import route_statistics as rs

ARMS=plan.SCORED
NAME='site-assessment-'
LOCK=plan.ROOT/'assessment.json'
SOURCES=('site_assess.py','test_site_assess.py','site_mechanism.py','test_site_mechanism.py',
         'PLAN.md','MEASURES.md','../route_statistics.py','../draw_run.py','../paired_subset.py',
         '../cross_audit.py','../conditional/resample.py','../conditional/prepare.py',
         '../../mechanism6.py','../adaptive/cache_maps.py','../adaptive/response_audit.py',
         '../../statistics6.py','../../stats_bootstrap6.py','../authority.py')
TARGETS=REMOVALS[1:]


def label(k,r,a):
    return f'SITE_{k}_{r}_{a}'


def comparisons():
    entries={'AP192':[(arm,'AP192') for arm in NEW]}
    for other in TARGETS:
        entries[other]=[(label(k,'critical',a),label(k,other,a)) for k,a in product(K,ADDITIONS)]
    entries['insert']=[(label(k,r,'signal'),label(k,r,'ap')) for k,r in product(K,REMOVALS)]
    return entries


def contrasts():
    return [(f'critical-{other}_signal-ap_{k}',
             [(label(k,'critical','signal'),1.),(label(k,other,'signal'),-1.),
              (label(k,'critical','ap'),-1.),(label(k,other,'ap'),1.)])
            for k,other in product(K,TARGETS)]


def parents(ds):
    return (plan.tag('normal','all'),plan.tag('cal',ds),plan.tag('test',ds),
            plan.NORMAL,'test-'+ds,'cal-'+ds)


def definition():
    return dict(protocol=plan.check(),files={f:hashfile(plan.DIR/f) for f in SOURCES},
                arms=list(ARMS),seed=42,draws=2000,
                pairs={f:[list(u) for u in p] for f,p in comparisons().items()},
                contrasts=[[k,[list(u) for u in w]] for k,w in contrasts()])


def check():
    r=load(LOCK)
    require(r['definition']==definition() and digest(r['definition'])==r['stamp'],
            'P17 assessment changed')
    return r['stamp']


def switch_counts(ds,q,scores,cuts):
    alarms=rs.alarms(q,scores,ARMS,cuts)
    masks={'micro_tp':np.array([bool(s.get('micro')) for s in q]),
           'tp':np.array([bool(s['gold']) for s in q])}
    masks['fp']=~masks['tp']
    masks['high_texture_fp']=masks['fp']&np.array([s.get('texture')=='high' for s in q])
    for group,pairs in comparisons().items():
        for a,b in pairs:
            record=dict(dataset=ds,group=group,arm=a,reference=b)
            for key,keep in masks.items():
                left=alarms[keep,ARMS.index(a)]
                right=alarms[keep,ARMS.index(b)]
                parts={'plus':left&~right,'minus':~left&right,'both':left&right,'neither':~left&~right}
                require(sum(int(v.sum()) for v in parts.values())==int(keep.sum()),'missing responses')
                record.update({f'{key}_{k}':int(v.sum()) for k,v in parts.items()})
            yield record


def check_tables(data):
    rows={t['arm']:t for t in data['quality']}
    pairs={(t['arm'],t['reference']):t for t in data['switches']}
    require(tuple(rows)==ARMS and len(pairs)==126 and
            len(data['paired'])==126*len(rs.METRICS) and
            len(data['interactions'])==21*len(rs.METRICS),'assessment shape')
    for row in data['paired']:
        a,b,k=row['arm'],row['reference'],row['metric']
        require(abs(rows[a][k]-rows[b][k]-row['delta'])<1.e-12,'point response difference')
        if k in ('micro_tp','tp','fp'):
            d=pairs[a,b]
            require(d[k+'_plus']-d[k+'_minus']==row['delta'],'responses vs difference')
    order=dict(contrasts())
    for row in data['interactions']:
        v=sum(w*rows[a][row['metric']] for a,w in order[row['contrast']])
        require(abs(row['delta']-v)<1.e-12,'interaction response difference')


def seal():
    before=definition()
    require(not LOCK.exists() and all(not (R/'control'/(plan.tag(phase,ds)+'-id')).exists()
            for phase,ds in plan.PHASES),'late SITE assessment')
    suite=unittest.defaultTestLoader.loadTestsFromNames(['test_site_assess','test_site_mechanism'])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful() and not result.skipped and result.testsRun>=6,'P17 assessment tests')
    require(before==definition(),'P17 assessment source drift')
    put(LOCK,dict(definition=before,stamp=digest(before),tests=result.testsRun,sealed=time.time()),pretty=True)
    print('SITE assessment sealed',check(),flush=True)


def run(ds,verify,workers,audit):
    from site_mechanism import tables as mechanism
    start=time.time()
    stamp=check()
    info=load(LOCK)
    protocol=info['definition']['protocol']
    name=NAME+ds
    parent=parents(ds)
    cal=load_scores('cal',ds,protocol)
    folder=run_dir(plan.tag('cal',ds))
    require(info['sealed']<load(folder/'config.json')['created'],'calibration already started')
    cuts=read_calibration(folder/'cuts.json')
    require(calibrate(ds,*cal,arm_ids=ARMS)==cuts,'P17 cutoffs')
    q,scores=load_scores('test',ds,protocol)
    if audit:
        from cross_audit import audit as independent
        independent(ds,ARMS,*cal,q,scores,lambda k:rs.read(name,k,stamp))
        return
    registered(name,ds,ARMS,cal,(q,scores),cuts,stamp,parent,workers,verify)
    est,raw,products=rs.read_draws(name,ds,ARMS,stamp,parent)
    data=rs.tables(ds,ARMS,q,scores,cuts,est,raw,products)
    rs.parent_check(ds,data['quality'])
    data.update(paired=list(rs.comparisons(ds,ARMS,est,comparisons())),
                interactions=list(rs.higher_order(ds,ARMS,est,contrasts(),'remove_by_insert')),
                switches=list(switch_counts(ds,q,scores,cuts.cuts)))
    check_tables(data)
    more=mechanism(ds,protocol)
    require(more and all(k.startswith('site_') and v and all(t['dataset']==ds for t in v)
                         for k,v in more.items()),'no SITE mechanism')
    data.update(more)
    require(check()==stamp,'changed SITE run')
    rs.save(name,data,stamp,verify)
    print('SITE assessment',ds,len(data),'tables',sum(len(v) for v in data.values()),'rows',
          'seconds',time.time()-start,flush=True)


if __name__=='__main__':
    from verification.archived import install
    install()
    p=argparse.ArgumentParser()
    p.add_argument('target',choices=('seal','check',*DS))
    p.add_argument('--mode',choices=('run','audit'),default='run')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--workers',type=int,default=1)
    args=p.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU assessment')
    if args.target=='seal':
        seal()
    elif args.target=='check':
        print(check())
    else:
        run(args.target,args.verify,args.workers,args.mode=='audit')

