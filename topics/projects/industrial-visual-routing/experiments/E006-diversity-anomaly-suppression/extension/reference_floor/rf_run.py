"""P27b. Replay each of P27's 57 columns under four paired sampling schemes."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/d)for d in ('risk_panorama','calibration_split')]
import rp_results as rr
import cs_resample as cr
from rp_sample import (DS,V,M,K,REF,p,s,install,allocate,R,checked_csv,require,load,digest,hashfile,
                       run_dir,TOL,AUTH,source,run_name,keyset)
from common6 import cohort
from statistics6 import calibrate,_prepare
from stats_bootstrap6 import groups_for,row_weights,calibrated_values,BATCH,REPS,SEED
from route_statistics import METRICS

ROOT=R/'extension/reference_floor'
OUT=HERE/'results'
LOCK=ROOT/'protocol.json'
COMPLETE='complete'
FILES=('rf_run.py','PLAN.md','../risk_panorama/rp_results.py','../risk_panorama/rp_sample.py',
       '../calibration_split/cs_resample.py','../../stats_bootstrap6.py','../../statistics6.py',
       '../operations/control.py','../authority.py')
MODES=cr.MODES


def tag(d):
    return 'floor-'+d


def parents(d):
    return [source(COMPLETE,d),run_name(COMPLETE,d)]


def specification():
    stamp,rows,_=rr.replay.register(COMPLETE,'check')
    names=rr.columns(rows)[1]
    require(METRICS==cr.METRICS and len(names)==57 and tuple(names[:24])==tuple(REF) and
            len(rows)==12 and all(r['full']for r in rows),'population')
    return dict(parent=stamp,authorization=AUTH,columns=list(names),cases=rows,metrics=list(METRICS),
          modes=list(MODES),reps=REPS,seed=SEED,files={k:hashfile(HERE/k) for k in FILES},
          inputs={k:hashfile(run_dir(k)/'accepted.json')for d in DS for k in parents(d)})


def check():
    info=load(LOCK)
    require(digest(info['design'])==info['stamp']==digest(specification()),'P27b seal')
    return info['stamp'],info['design']


def material(d,spec):
    rows=spec['cases']
    names,cats,v,data,alarm,product=rr.receive(COMPLETE,d,spec['parent'],rows)
    require(list(names)==spec['columns'],'answers')
    c,t=[cohort(d,ph)[1]for ph in ('cal','test')]
    meta=load(run_dir(parents(d)[0])/'accepted.json')
    require(meta['cal']==keyset(c)and meta['test']==keyset(t),'order')
    cuts=calibrate(d,c,data['cal'],arm_ids=names)
    cal=_prepare(d,'cal',c,data['cal'],names,None)
    test=_prepare(d,'test',t,data['test'],names,None)
    lookup={sample['id']:i for i,sample in enumerate(t)}
    gate=data['test_gate'][:,[lookup[x['id']]for x in test.samples]].T
    require(cuts.digest==meta['cuts'] and cats==list(cuts.cuts)==list(test.products)==list(cal.products)
            and np.array_equal(data['cuts'],[[cuts.cuts[k][arm]for arm in names]for k in cats]),'cutoffs')
    return cal,test,cuts,gate,v,cats


def thresholds(cal,test,gate,ix,products,reps=REPS):
    """Recompute the full empirical CDF of normal cuts, then recount strict alarms."""
    rng=np.random.default_rng(np.random.SeedSequence(SEED).spawn(2)[0])
    thresholds=np.empty((len(test.products),reps+1,len(cal.arm_ids)))
    # Low/high action, separately for micro and false alarms with the test held fixed.
    split=np.empty((len(test.products),2,2,reps+1,len(ix)),np.int32)
    for m,cat in enumerate(test.products):
        ci,ti=cal.products[cat],test.products[cat]
        layout=groups_for([cal.samples[j]['group_id']for j in ci],np.zeros(len(ci),np.int8))
        cols=cal.scores[ci].T
        order=np.argsort(cols,axis=1,kind='stable')
        ordered=np.take_along_axis(cols,order,axis=1)
        for a in range(0,reps+1,BATCH):
            b=min(a+BATCH,reps+1)
            w=row_weights(layout,rng,a,b)
            for j,(scores,idx)in enumerate(zip(ordered,order,strict=True)):
                thresholds[m,a:b,j]=calibrated_values(scores,idx,w)
        for k,z in enumerate((1,0,2)):
            mask=(test.labels[ti]==z)if z!=2 else (test.labels[ti]>0)
            for j,scores in enumerate(test.scores[ti][mask].T):
                count=np.searchsorted(np.sort(-scores),-thresholds[m,:,j],side='left')
                require(np.array_equal(count,products[m,cr.CALIBRATION_ONLY,k,:,j]),'recovered alarms')
            if k==2:
                continue
            for u,j in enumerate(ix):
                high=gate[ti,u]
                for q in range(2):
                    scores=test.scores[ti,j][mask&(high==q)]
                    split[m,k,q,:,u]=np.searchsorted(np.sort(-scores),-thresholds[m,:,j],side='left')
    require(np.array_equal(split.sum(2),products[:,cr.CALIBRATION_ONLY,:2][:,:,:,ix]),'gate counts')
    return thresholds,split


def process(d,verify):
    start=time.monotonic()
    stamp,spec=check()
    cal,test,cuts,gate,v,cats=material(d,spec)
    arr,prod=cr.evaluate(cal,test,cuts.cuts,0,len(cal.arm_ids))
    require(all(np.array_equal(arr[cr.BOTH,i],v[k])for i,k in enumerate(METRICS))
         and np.all(arr[0]==arr[0,:,:1])and np.all(arr[:,:,0]==arr[0,:,0])
         and np.all(arr[1,3:]==arr[0,3:])and np.all(arr[2,3:]==arr[3,3:])
         and np.array_equal(prod.sum(0),arr[:,:3]),'paired P27 draws')
    ix=[cal.arm_ids.index(r['case'])for r in spec['cases']]
    t,h=thresholds(cal,test,gate,ix,prod)
    require(np.array_equal(t[:,0],[[cuts.cuts[k][name]for name in cal.arm_ids]for k in cats]),'row zero')
    root=run_dir(tag(d))if verify else allocate(tag(d),[run_dir(k).name for k in parents(d)],stamp=stamp,dataset=d)
    archive=p.compress(root/'panel.npz',dict(estimates=arr,products=prod,cuts=t,gate=h),verify)
    receipt=dict(stamp=stamp,run=root.name,archive=archive,products=cats,columns=spec['columns'],
            cases=[r['case']for r in spec['cases']],config=hashfile(root/'config.json'),dataset=d)
    s.rs.fixed(root/'accepted.json',receipt,verify)
    print(d,arr.shape,prod.shape,archive,round(time.monotonic()-start,3),flush=True)


def read(d,stamp):
    root=run_dir(tag(d))
    rec=load(root/'accepted.json')
    require(rec['stamp']==stamp and rec['dataset']==d and rec['config']==hashfile(root/'config.json')
          and rec['run']==root.name and rec['archive']==hashfile(root/'panel.npz'),'P27b readback')
    with np.load(root/'panel.npz',allow_pickle=False) as f:
        return rec,{k:f[k]for k in f.files}


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('mode',choices=('seal','check',*DS))
    a.add_argument('--verify',action='store_true')
    args=a.parse_args()
    install()
    if args.mode=='seal':
        spec=specification()
        for d in DS:
            material(d,spec)
        require(not LOCK.exists()and not any((R/'control'/(tag(d)+'-id')).exists()for d in DS),'new study')
        s.rs.fixed(LOCK,dict(stamp=digest(spec),design=spec),False)
    if args.mode in DS:
        process(args.mode,args.verify)
    else:
        print(check()[0],flush=True)
