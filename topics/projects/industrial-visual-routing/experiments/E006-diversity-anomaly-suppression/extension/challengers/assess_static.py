"""P5 plus all prior static endpoints. Fixed comparisons and independent gate checks."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import time

import numpy as np

from common6 import ALL, DS, R, digest, hashfile, keyset, load, put, require, run_dir
from statistics6 import calibrate, read_calibration
import challenger_plan as cp
import confirm as cf
from novel_routes import ARMS as NEW, CA, DP, PATCH
from design import COMBINED as PRIMARY
from draw_run import registered
import route_statistics as rs
import stages

ARMS=PRIMARY+NEW
NAME='static-assess-'
LOCK=cp.ROOT/'statistics.json'
SOURCES=('assess_static.py','test_static.py','static_mechanism.py','ASSESSMENT.md',
         '../route_statistics.py','../draw_run.py','../paired_subset.py','../cross_audit.py',
         '../conditional/resample.py','../../mechanism6.py','../adaptive/cache_maps.py')
BASE='X_RP_2_ZO'
ON='X_RP_2_FR'
require(len(set(ARMS))==len(ARMS)==231 and BASE in ARMS and ON in ARMS,'wrong static inventory')


def families():
    pairs={a:list(product(NEW,[a])) for a in rs.STANDARD}
    pairs['structure']=[
        ('PA_soft5','PA_mean5'),('PA_local','PA_image'),('PA_local','PA_patch'),
        ('FL_plain','DP_plain'),('DP_ap','DP_plain'),('DP_question','DP_plain'),
        ('DP_question','DP_ap'),('CA_res',BASE),('CA_rank',ON),('CA_res','CA_only'),
        ('CA_rank','CA_res'),(ON,BASE)]
    pairs['relative']=[(a,b) for a,b in product(NEW,('DINO192','PC_MAP_1','PC_MAP_5'))]
    return pairs


def terms():
    def diff(a,b,c,d):
        return [(a,1.),(b,-1.),(c,-1.),(d,1.)]
    return [('nearest_by_pool',diff('PA_local','PA_patch','PA_image','AP192')),
            ('cell_by_activation',diff('CA_rank','CA_res',ON,BASE))]


def identity():
    return dict(challenge=cp.check(),factor=cp.factor_stamp(),arms=list(ARMS),
                files={a:hashfile(cp.DIR/a) for a in SOURCES},seed=42,draws=2000,
                pairs={k:[list(t) for t in v] for k,v in families().items()},
                interactions=[[k,[list(t) for t in v]] for k,v in terms()])


def check():
    rec=load(LOCK)
    require(rec['spec']==identity() and rec['stamp']==digest(rec['spec']),'analysis changed')
    return rec['stamp']


def matrices(phase,ds):
    aq,ax=cf.scores(phase,ds,cp.check())
    q,x=stages.load_scores(phase,ds,cp.factor_stamp())
    require(q==aq and np.array_equal(ax[:,:len(ALL)],x[:,:len(ALL)]),'different shared queries or responses')
    scores=np.column_stack((x,ax[:,len(ALL):]))
    require(scores.shape==(len(q),len(ARMS)) and np.isfinite(scores).all(),'all static calls')
    return q,scores


def combine(ds,cal):
    result=calibrate(ds,*cal,arm_ids=ARMS)
    for name,arms,key in ((cp.tag('cal',ds),cp.SCORED,'cuts_sha256'),
                          (stages.tag('cal',ds),PRIMARY,'cuts_sha256')):
        folder=run_dir(name)
        receipt=load(folder/'accepted.json')
        path=folder/'cuts.json'
        require(not path.stat().st_mode&0o222 and receipt[key]==hashfile(path),'wrong sealed calibration')
        original=read_calibration(path)
        require(original.arm_ids==arms and set(result.cuts)==set(original.cuts) and
                all(result.cuts[k][a]==original.cuts[k][a] for k in result.cuts for a in arms),
                'incompatible cutoffs')
    return result


def parents(ds):
    return tuple(t(p,ds) for t,p in product((stages.tag,cp.tag),('cal','test')))


def transitions(ds,q,scores,cuts,pairs):
    flags=rs.alarms(q,scores,ARMS,cuts)
    micro=np.array([bool(s.get('micro')) for s in q])
    pos=np.array([bool(s['gold']) for s in q])
    texture=np.array([s.get('texture')=='high' for s in q])
    for group,arms in pairs.items():
        for a,b in arms:
            j,k=ARMS.index(a),ARMS.index(b)
            info=dict(dataset=ds,group=group,arm=a,reference=b)
            for field,mask in (('micro_tp',micro),('tp',pos),('fp',~pos),('high_texture_fp',texture&~pos)):
                u=flags[mask,j]
                v=flags[mask,k]
                info[field+'_plus']=int((u&~v).sum())
                info[field+'_minus']=int((v&~u).sum())
                info[field+'_shared']=int((u&v).sum())
                info[field+'_neither']=int((~u&~v).sum())
                require(sum(info[field+'_'+n] for n in ('plus','minus','shared','neither'))==mask.sum(),
                        'incomplete transfers')
            yield info


def run(ds,verify,workers,audit):
    import static_mechanism as sm
    start,cpu=time.time(),time.process_time()
    cp.install()
    name=NAME+ds
    stamp=check()
    cal=matrices('cal',ds)
    cuts=combine(ds,cal)
    q,scores=matrices('test',ds)
    ps=parents(ds)
    if audit:
        from cross_audit import audit as independent
        independent(ds,ARMS,*cal,q,scores,lambda k:rs.read(name,k,stamp))
        return
    registered(name,ds,ARMS,cal,(q,scores),cuts,stamp,ps,workers,verify)
    draws,raw,products=rs.read_draws(name,ds,ARMS,stamp,ps)
    tables=rs.tables(ds,ARMS,q,scores,cuts,draws,raw,products,(*rs.STANDARD,BASE,ON))
    rs.parent_check(ds,tables['quality'])
    pairs=families()
    tables['intervals']=list(rs.comparisons(ds,ARMS,draws,pairs))
    tables['interactions']=list(rs.higher_order(ds,ARMS,draws,terms(),'interaction'))
    tables['transfers']=list(transitions(ds,q,scores,cuts.cuts,pairs))
    by_arm={v['arm']:v for v in tables['quality']}
    transfer={(r['arm'],r['reference']):r for r in tables['transfers']}
    for r in tables['intervals']:
        a,b,k=r['arm'],r['reference'],r['metric']
        require(abs(r['delta']-(by_arm[a][k]-by_arm[b][k]))<1.e-12,'paired point')
        if k in ('micro_tp','tp','fp'):
            v=transfer[a,b]
            require(v[k+'_plus']-v[k+'_minus']==r['delta'],'transfer reconciliation')
    tables.update(sm.report('test',ds,q,scores,cuts.cuts,by_arm))
    require(stamp==check(),'receipt drift')
    rs.save(name,tables,stamp,verify)
    print('static analysis',ds,'worker batches',len(rs.pieces(len(ARMS))),
          'tables',len(tables),'wall',time.time()-start,'cpu',time.process_time()-cpu,flush=True)


def seal():
    import unittest
    from development import collection
    import static_mechanism as sm
    cp.install()
    before=identity()
    suite=unittest.defaultTestLoader.loadTestsFromName('test_static')
    ok=unittest.TextTestRunner(verbosity=2).run(suite)
    require(ok.wasSuccessful() and not ok.skipped and ok.testsRun>=5,'analysis tests')
    require(not LOCK.exists() and not any(stages.ready(cp.tag('cal',ds)) for ds in DS),'late seal')
    q,s=matrices('dev','KSDD2')
    trial=list(collection(q,s,ARMS))
    sm.trial(q,s)
    require(before==identity(),'changed scripts')
    put(LOCK,dict(stamp=digest(before),spec=before,trial=digest(trial),sealed=time.time(),tests=ok.testsRun))
    print('sealed analysis',check(),flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('target',choices=(*DS,'seal'))
    arg.add_argument('--verify',action='store_true')
    arg.add_argument('--workers',type=int,default=2)
    arg.add_argument('--mode',choices=('run','audit'),default='run')
    args=arg.parse_args()
    if args.target=='seal':
        seal()
    else:
        run(args.target,args.verify,args.workers,args.mode=='audit')
