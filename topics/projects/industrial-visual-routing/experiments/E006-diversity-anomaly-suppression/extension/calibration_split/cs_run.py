"""P26d. Match each resampling unit to P26c and replay all 16 score origins."""
from argparse import ArgumentParser
from pathlib import Path
import multiprocessing as mp
import sys
import time
import unittest
import numpy as np
import cs_factor as cf
import cs_resample as cr

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'paired_replay'))
import pr_stats as prior
import pr_run as pr
from pr_run import (DS,s,hd,digest,load,hashfile,require,run_dir,checked_csv,p,pi,REF,
                    METRICS,RAW,REPS,SEED,AUTH,allocate,R)
from statistics6 import calibrate,_prepare
from common6 import keyset
from thresholds import metrics

ROOT=R/'extension/calibration_split'
OUT=HERE/'results'
LOCK=ROOT/'protocol.json'
SOURCES=('PLAN.md','cs_factor.py','cs_resample.py','test_cs_resample.py','test_cs_factor.py','cs_run.py',
         '../paired_replay/pr_stats.py','../paired_replay/pr_run.py','../transmission/thresholds.py',
         '../conditional/resample.py','../../stats_bootstrap6.py','../../statistics6.py',
         '../operations/control.py','../authority.py')
WIDTH=48
MODES=cr.MODES
CACHE=None


def tag(d):
    return 'calibration-split-'+d


def parents(d):
    return (pr.source(d),pr.tag(d),hd.TAG)


def spec():
    stamp=pr.check()
    return dict(parent=stamp,authorization=AUTH,source={k:hashfile(HERE/k)for k in SOURCES},
        prior={d:hashfile(prior.PANEL/(d+'.json'))for d in DS},
        receipts={k:hashfile(run_dir(k)/'accepted.json')for d in DS for k in parents(d)},
        metrics=list(METRICS),modes=list(MODES),effects=list(cf.BLOCKS),block=WIDTH,reps=REPS,seed=SEED)


def check():
    info=load(LOCK)
    require(digest(info['design'])==info['stamp']==digest(spec()),'P26d signature')
    return info['stamp']


def data(d,stamp):
    base=run_dir(pr.source(d))
    meta=load(base/'accepted.json')
    name=tuple(meta['columns'])
    require(meta['stamp']==stamp and meta['run']==base.name and meta['config']==hashfile(base/'config.json')
       and meta['scores']==hashfile(base/'answers.npz') and name==pi._columns(pi.rows())[1],'P26c answers')
    with np.load(base/'answers.npz',allow_pickle=False)as f:
        a,x,vals=f['cal'],f['test'],f['cuts']
    c,q=[prior.cohort(d,phase)[1]for phase in ('cal','test')]
    require(keyset(c)==meta['cal'] and keyset(q)==meta['test'],'image order')
    cuts=calibrate(d,c,a,arm_ids=name)
    require(cuts.digest==meta['calibration'],'calibration')
    cprepared=_prepare(d,'cal',c,a,name,None)
    tprepared=_prepare(d,'test',q,x,name,None)
    require(not (cprepared.ids&tprepared.ids or cprepared.groups&tprepared.groups),'sample partition')
    estimates,products,cats=s.rs.read_draws(pr.tag(d),d,name,stamp,[pr.source(d)])
    panel=prior.panel(d,stamp)
    require(cats==list(cuts.cuts)==list(tprepared.products)==meta['categories'] and
            np.array_equal(vals,[[cuts.cuts[k][n]for n in name]for k in cats]),'categories')
    return cprepared,tprepared,cuts,vals,estimates,products,cats,panel


def tests():
    require(METRICS==cr.METRICS and cr.SEED==SEED and cr.REPS==REPS,'method agreement')
    suite=unittest.defaultTestLoader.loadTestsFromNames(['test_cs_factor','test_cs_resample'])
    info=unittest.TextTestRunner(verbosity=1).run(suite)
    require(info.testsRun>=5 and info.wasSuccessful()and not info.skipped,'P26d synthetic')


def boot(inputs,a,b):
    cal,test,cuts,_,v,prod,cats,_=inputs
    z,t=cr.evaluate(cal,test,cuts.cuts,a,b)
    require(z.shape==(4,6,REPS+1,b-a)and t.shape==(len(cats),4,3,REPS+1,b-a),'resample count')
    require(all(np.array_equal(z[3,i],v[k][:,a:b])for i,k in enumerate(METRICS)),'P26c joint draws')
    require(np.all(z[0]==z[0,:,:1]) and np.all(z[:,:,0]==z[0,:,0])and
            np.array_equal(t.sum(0),z[:,:3]),'cross mode totals')
    require(all(np.array_equal(t[:,0,j,0],prod[k][:,a:b])for j,k in enumerate(METRICS[:3])),
            'P26c products')
    require(0<=t.min()<=t.max()<65536 and np.all(z[[0,1],3:]==z[0,3:]),'count capacity and fixed ranks')
    return dict(aggregate=z,per_product=t.astype(np.uint16))


def hybrid(inputs,d,i):
    c,t,cuts,vals,_,_,cats,panel=inputs
    eligible=panel['eligible']
    w=panel['positions'][eligible]
    bm=panel['opponents'][eligible,-1]
    cat=cats[i]
    ix=t.products[cat]
    y=t.labels[ix]
    score=t.scores[ix]
    low,high=score[:,bm].T,score[:,w].T
    cuts=np.stack([vals[i,bm],vals[i,w]],1)
    v,z,e=cf.hybrids(low,high,cuts[:,0],cuts[:,1],y,metrics)
    reference=panel['products'][i]
    for end,col in ((0,bm),(-1,w)):
        expected=reference[col][:,[0,1,2,5,6,3]]
        require(np.allclose(v[:,end],expected,atol=1.e-12,rtol=0),'P26c raw output')
    cal=c.scores[c.products[cat]]
    size=len(cal)
    left=np.stack([(cal[:,q]<vals[i,q]).sum(0)for q in (bm,w)],1)
    equal=np.stack([(cal[:,q]==vals[i,q]).sum(0)for q in (bm,w)],1)
    ar=(95*size+99)//100
    require(np.all((left<ar)&(ar<=left+equal)),'calibration tie block')
    return dict(scenarios=v,ties=z,shapley=e,thresholds=cuts,reference=np.stack((left,equal),2),
          counts=np.array([size,*np.bincount(y,minlength=3)]),eligible=eligible)


def span(n):
    return tuple((a,min(a+WIDTH,n)) for a in range(0,n,WIDTH))


def measure(task):
    d,stamp,inputs,folder,verify=CACHE
    kind,a,b=task
    path=folder/kind/f'{a:04d}.npz'
    info=path.with_suffix('.json')
    prefix=dict(first=a,stop=b,stamp=stamp,kind=kind,dataset=d)
    if not verify and info.exists():
        rec=load(info)
        require(all(rec[k]==x for k,x in prefix.items())and
                hashfile(path)==rec['archive']and path.stat().st_size==rec['bytes'],'resume')
    else:
        start=time.time()
        cpu=time.process_time()
        out=boot(inputs,a,b)if kind=='bootstrap'else hybrid(inputs,d,a)
        h=p.compress(path,out,verify)
        clock=load(info)['timing'] if info.exists()else dict(start=start,stop=time.time(),cpu=time.process_time()-cpu)
        s.rs.fixed(info,dict(**prefix,timing=clock,bytes=path.stat().st_size,archive=h),verify)
    return str(info.relative_to(folder)),hashfile(info)


def run(d,workers,verify):
    global CACHE
    stamp=check()
    inputs=data(d,load(LOCK)['design']['parent'])
    count=len(inputs[0].arm_ids)
    cats=inputs[6]
    folder=run_dir(tag(d))if verify else allocate(tag(d),[run_dir(k).name for k in parents(d)],
              stamp=stamp,dataset=d,columns=count,width=WIDTH)
    CACHE=d,stamp,inputs,folder,verify
    tasks=[('hybrid',i,i+1)for i in range(len(cats))]+[('bootstrap',a,b)for a,b in span(count)]
    marks={}
    start=time.time()
    with mp.get_context('fork').Pool(workers)as pool:
        for n,(key,value) in enumerate(pool.imap_unordered(measure,tasks,chunksize=1),1):
            marks[key]=value
            if n==1 or n%5==0 or n==len(tasks):
                print(d,key,n,len(tasks),round(time.time()-start,2),flush=True)
    require(len(marks)==len(tasks) and check()==stamp,'missing results')
    receipt=dict(stamp=stamp,dataset=d,run=folder.name,config=hashfile(folder/'config.json'),
              pieces=marks,columns=list(inputs[0].arm_ids),products=cats)
    s.rs.fixed(folder/'accepted.json',receipt,verify)
    print('accepted',d,len(tasks),verify,time.time()-start,flush=True)


def main(action,workers,verify):
    tests()
    if action in ('smoke','seal'):
        design=spec()
        for d in DS:
            x=data(d,design['parent'])
            require(len(x[0].arm_ids)==3116,'assessments')
            for a in (0,120,1628):
                boot(x,a,a+4)
            hybrid(x,d,0)
            print('checked',d,flush=True)
        if action=='seal':
            require(not LOCK.exists() and all(not (R/'control'/(tag(d)+'-id')).exists()for d in DS)
                    and design==spec(),'already measured')
            s.rs.fixed(LOCK,dict(stamp=digest(design),design=design),False)
            print(check(),flush=True)
    elif action=='check':
        print(check(),flush=True)
    else:
        run(action,workers,verify)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('action',choices=('smoke','seal','check',*DS))
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--verify',action='store_true')
    a=ap.parse_args()
    main(a.action,a.workers,a.verify)
