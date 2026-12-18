"""P19 assessment with paired calibration draws across all 347 static columns."""
import argparse
import os
import time
import unittest

import numpy as np

from extension.spatial_coverage import wc_plan as plan
from extension.spatial_coverage.wc_accept import load_scores
from extension.spatial_coverage.wc_effects import comparisons, contrasts, REFERENCES
from extension.spatial_coverage.wc_routes import ARMS as NEW
from common6 import ALL, DS, R, digest, hashfile, load, put, require, run_dir
from statistics6 import calibrate, read_calibration
import site_plan
import site_accept
import assess_static as static
import route_statistics as rs
from draw_run import registered

LOCK=plan.ROOT/'assessment.json'
ARMS=static.ARMS+site_plan.ARMS+NEW
NAME='coverage-assessment-'
SOURCES=('wc_assess.py','wc_effects.py','test_wc_assess.py','wc_mechanism.py',
         'test_wc_mechanism.py','MEASURES.md','GEOMETRY.md','geometry_scan.py','results/geometry.csv',
         '../route_statistics.py','../draw_run.py','../cross_audit.py','../paired_subset.py',
         '../challengers/assess_static.py','../conditional/resample.py','../authority.py',
         '../site_intervention/site_mechanism.py','../adaptive/response_audit.py',
         '../../statistics6.py','../../stats_bootstrap6.py')
require(len(ARMS)==len(set(ARMS))==347 and ARMS[:len(ALL)]==ALL,'static inventory')


def parents(ds):
    return (*static.parents(ds), *(tag(p,ds) for tag in (site_plan.tag,plan.tag) for p in ('cal','test')),
            plan.tag('normal','all'),site_plan.tag('normal','all'),site_plan.P5,site_plan.NORMAL)


def definition():
    return dict(protocol=plan.check(),static=static.check(),site=site_plan.check(),
                files={k:hashfile(plan.DIR/k) for k in SOURCES},arms=list(ARMS),seed=42,draws=2000,
                references=list(REFERENCES),
                comparisons={k:[list(e) for e in v] for k,v in comparisons().items()},
                contrasts=[[k,[list(u) for u in term]] for k,term in contrasts()])


def seal():
    require(not LOCK.exists() and all(not (R/'control'/(plan.tag(p,d)+'-id')).exists()
            for p,d in plan.PHASES),'P19 assessment must precede readouts')
    before=definition()
    suite=unittest.defaultTestLoader.loadTestsFromNames(['test_wc_assess','test_wc_mechanism'])
    out=unittest.TextTestRunner(verbosity=2).run(suite)
    require(out.wasSuccessful() and not out.skipped and out.testsRun>=8 and before==definition(),
            'P19 evaluation tests or definitions changed')
    put(LOCK,dict(definition=before,stamp=digest(before),tests=out.testsRun,sealed=time.time()),pretty=True)
    print('P19 assessment sealed',check(),flush=True)


def check():
    record=load(LOCK)
    require(record['definition']==definition() and record['stamp']==digest(record['definition']),
            'P19 frozen assessment changed')
    return record['stamp']


def join(base,site,coverage):
    q,x=base
    pieces=[x]
    require(x.shape==(len(q),len(static.ARMS)),'static data shape')
    for (rows,values),names in ((site,site_plan.SCORED),(coverage,plan.columns('cal'))):
        require(rows==q and values.shape==(len(q),len(names))
                and np.array_equal(values[:,:len(ALL)],x[:,:len(ALL)]),'P19 alignment or response mismatch')
        pieces.append(values[:,len(ALL):])
    scores=np.column_stack(pieces)
    require(scores.shape==(len(q),len(ARMS)) and np.isfinite(scores).all(),'invalid P19 score')
    return q,scores


def matrices(phase,ds,protocol):
    return join(static.matrices(phase,ds),site_accept.load_scores(phase,ds,site_plan.check()),
                load_scores(phase,ds,protocol))


def thresholds(ds,cal):
    q,x=cal
    prior=static.combine(ds,(q,x[:,:len(static.ARMS)]))
    result=calibrate(ds,*cal,arm_ids=ARMS)
    for original,names in ((prior,static.ARMS),
                           (read_calibration(run_dir(site_plan.tag('cal',ds))/'cuts.json'),site_plan.SCORED),
                           (read_calibration(run_dir(plan.tag('cal',ds))/'cuts.json'),plan.columns('cal'))):
        require(original.arm_ids==names and set(result.cuts)==set(original.cuts)
                and all(result.cuts[c][a]==original.cuts[c][a] for c in result.cuts for a in names),
                'P19 original threshold drift')
    return result


def transfers(ds,q,scores,cuts):
    flags=rs.alarms(q,scores,ARMS,cuts)
    pos=np.array([bool(s['gold']) for s in q])
    masks=dict(micro_tp=np.array([bool(s.get('micro')) for s in q]),tp=pos,fp=~pos,
               high_texture_fp=~pos&np.array([s.get('texture')=='high' for s in q]))
    for family,edges in comparisons().items():
        for a,b in edges:
            r=dict(dataset=ds,group=family,arm=a,reference=b)
            u,v=flags[:,ARMS.index(a)],flags[:,ARMS.index(b)]
            for k,ix in masks.items():
                for name,part in (('plus',u&~v),('minus',~u&v),('both',u&v),('neither',~u&~v)):
                    r[k+'_'+name]=int(np.count_nonzero(part&ix))
                require(sum(r[k+'_'+t] for t in ('plus','minus','both','neither'))==ix.sum(),
                        'incomplete P19 transfer accounting')
            yield r


def inspect(data):
    q={r['arm']:r for r in data['quality']}
    pair={(r['group'],r['arm'],r['reference']):r for r in data['transfers']}
    require(tuple(q)==ARMS and len(pair)==len(data['transfers'])==869
            and len(data['paired'])==869*len(rs.METRICS)
            and len(data['interactions'])==39*len(rs.METRICS),'P19 report shape')
    for t in data['paired']:
        a,b,k=t['arm'],t['reference'],t['metric']
        r=pair[t['group'],a,b]
        require(abs(q[a][k]-q[b][k]-t['delta'])<1.e-11,'P19 point difference')
        if k in ('tp','micro_tp','fp'):
            require(r[k+'_plus']-r[k+'_minus']==t['delta'],'P19 transfer totals')
    terms=dict(contrasts())
    for t in data['interactions']:
        value=sum(w*q[a][t['metric']] for a,w in terms[t['contrast']])
        require(abs(value-t['delta'])<1.e-11 and np.isfinite(t['radius']),'P19 interaction mismatch')


def run(ds,verify,workers,audit):
    start=time.time()
    stamp=check()
    record=load(LOCK)
    protocol=record['definition']['protocol']
    require(record['sealed']<load(run_dir(plan.tag('smoke','KSDD2'))/'config.json')['created'],
            'P19 assessment after readouts')
    name=NAME+ds
    ps=parents(ds)
    cal=matrices('cal',ds,protocol)
    cuts=thresholds(ds,cal)
    q,x=matrices('test',ds,protocol)
    if audit:
        from cross_audit import audit as independent
        independent(ds,ARMS,*cal,q,x,lambda k:rs.read(name,k,stamp))
        return
    registered(name,ds,ARMS,cal,(q,x),cuts,stamp,ps,workers,verify)
    est,by_product,categories=rs.read_draws(name,ds,ARMS,stamp,ps)
    data=rs.tables(ds,ARMS,q,x,cuts,est,by_product,categories,REFERENCES)
    rs.parent_check(ds,data['quality'])
    data.update(paired=list(rs.comparisons(ds,ARMS,est,comparisons())),
                interactions=list(rs.higher_order(ds,ARMS,est,contrasts(),'coverage_grid')),
                transfers=list(transfers(ds,q,x,cuts.cuts)))
    inspect(data)
    from extension.spatial_coverage.wc_mechanism import tables
    extra=tables(ds,protocol)
    require(extra and all(k.startswith('wc_') and rows and all(a['dataset']==ds for a in rows)
                          for k,rows in extra.items()),'incomplete P19 mechanism rows')
    data.update(extra)
    require(stamp==check(),'P19 sources changed')
    rs.save(name,data,stamp,verify)
    print('P19',ds,len(data),'tables',sum(map(len,data.values())),'rows',
          time.time()-start,'seconds',flush=True)


if __name__=='__main__':
    from verification.archived import install
    install()
    p=argparse.ArgumentParser()
    p.add_argument('target',choices=('seal','check',*DS))
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--mode',choices=('run','audit'),default='run')
    args=p.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU assessment')
    if args.target=='seal':
        seal()
    elif args.target=='check':
        print(check())
    else:
        run(args.target,args.verify,args.workers,args.mode=='audit')
