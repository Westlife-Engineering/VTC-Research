"""P24. Frozen product-level response readout and matched permutation controls."""
from argparse import ArgumentParser
import multiprocessing as mp
import time
import unittest
import numpy as np

import se_cases as se
from se_cases import (p,pr,s,w,g,DS,SIGNALS,REF,install,hashfile,load,digest,run_dir,
           require,AUTH,allocate,csv_rows,checked_csv,V,M,K,HERE,OUT,ROOT,LOCK,R)
from common6 import keyset
import se_metrics as sm
import se_permutation as pm
from thresholds import metrics,NAMES

SOURCES=('PLAN.md','ADDENDUM.md','se_metrics.py','se_permutation.py','se_cases.py','se_compute.py',
         'test_se_permutation.py','test_se_metrics.py','../transmission/thresholds.py',
         '../gate_precision/precision_report.py','../centering/center.py','../authority.py',
         '../operations/control.py')
DIRECTIONS=('forward','reverse')
TAG='switch-effects'
REPS=255
SEED=42
CACHE=None
ROLES=('source','split','id','category','group_id','sha256','pixel_sha','revision')


def parents():
    return tuple(sorted({s.NORMAL,*pr.pr.parents(),*(pr.pr.name(sig)for sig in SIGNALS)}))


def design(rows,links):
    return dict(authority=AUTH,precision=pr.pr.check(),resilience=hashfile(pr.rs.WHERE/'accepted.json'),
        normal=s.b.check(),parents={k:hashfile(run_dir(k)/'accepted.json')for k in parents()},
        sources={k:hashfile(HERE/k)for k in SOURCES},controls=list(REF),signals=list(SIGNALS),
        published={k:hashfile(p.OUT/(k+'.csv'))for k in ('controls','points','robust','retention')},
        cases=digest(rows),origins=digest(links),n=len(rows),reps=REPS,seed=SEED,
        axes={k:list(getattr(sm,k))for k in
            ('METHODS','SHIFT','PRECISION','SWAPS','TYPES','METRICS','REFERENCE','ALERT','RANK')})


def check(rows,links):
    r=load(LOCK)
    require(digest(design(rows,links))==r['stamp']==digest(r['design']),'changed P24 design')
    return r['stamp']


def batches(rows):
    bank=s.library()
    endpoints=tuple(dict.fromkeys((*REF,*(r[k]for r in rows for k in ('low','high')))))
    idx=[s.STATIC.index(k)for k in endpoints]
    names=[]
    for d in DS:
        c,h,a=w.read(d,'cal')
        q,z,x=w.read(d,'test')
        require(not any(u['gold']for u in c) and
                not {u['group_id']for u in c}&{u['group_id']for u in q},'calibration overlap')
        for k in sorted({r['category']for r in c}):
            n,alias=bank[d,k]
            used=np.array([r in {t[h]for t in rows for h in ('low','high')} for r in endpoints])
            require(np.isfinite(n[:,np.array(idx)[used]]).all(),'missing normal')
            mu=n.mean(0)[idx]
            quantile=np.quantile(n[:,idx],.95,axis=0)
            fields={}
            memo={}
            for phase,rr,risk,data in (('cal',c,h,a),('test',q,z,x)):
                j=np.flatnonzero([u['category']==k for u in rr])
                sample=[rr[i]for i in j]
                for m,key in enumerate(s.ALIAS):
                    require(np.array_equal(data[key][j],data[s.STATIC[alias[m]]][j]),'alias')
                fields[phase+'_scores']=np.stack([data[key][j]for key in endpoints])
                fields[phase+'_risk']=np.stack([risk[key][j]for key in SIGNALS])
                fields[phase+'_perm']=pm.permutations(sample,d,phase,k,REPS,SEED).astype(np.int32)
                fields[phase+'_index']=j
                if phase=='test':
                    fields['labels']=np.array([0 if not r['gold'] else 1 if r.get('micro',False)
                                         else 2 for r in sample],np.int32)
                memo[phase]=dict(order=keyset(sample),rows=[{key:u[key]for key in ROLES}for u in sample])
            fields.update(normal=n[:,idx],center=np.stack((mu,quantile)))
            meta=dict(dataset=d,product=k,columns=list(endpoints),aliases={k:s.STATIC[v] for
                  k,v in zip(s.ALIAS,alias,strict=True)},**memo)
            names.append((meta,fields))
    require(len(names)==28,'incomplete product set')
    return names


def originals(fields,active):
    y=fields['labels']
    c=fields['cal_scores'][:len(REF)]
    t=fields['test_scores'][:len(REF)]
    require(tuple(active[:len(REF)])==REF,'control order')
    all_cuts=sm.cut(c)
    return dict(controls=np.stack([metrics(t,all_cuts,y),metrics(sm.merge(t),sm.merge(all_cuts),y)]),
                control_cuts=all_cuts)


def compute(meta,fields,rows):
    keys=meta['columns']
    ap=keys.index('AP192')
    cal_score=fields['cal_scores']
    test_score=fields['test_scores']
    y=fields['labels']
    perm=(fields['cal_perm'],fields['test_perm'])
    artifacts=originals(fields,keys)
    collected={}
    for i,r in enumerate(rows):
        h=SIGNALS.index(r['signal'])
        ca=fields['cal_risk'][h]>=r['t']
        ta=fields['test_risk'][h]>=r['t']
        j=keys.index(r['low'])
        l=keys.index(r['high'])
        for a,(low,high) in enumerate([(j,l),(l,j)]):
            shift=fields['center'][:,high]-fields['center'][:,low]
            idx=[low,high,ap]
            c=cal_score[idx]
            x=test_score[idx]
            result=sm.detail(c,x,y,ca,ta,shift,metrics)
            result['shuffled']=sm.shuffled(c,x,y,ca,ta,perm)
            for k,u in result.items():
                if k not in collected:
                    collected[k]=np.empty((len(rows),2,*u.shape),u.dtype)
                collected[k][i,a]=u
    ob=collected['observed']
    require(np.array_equal(ob[:,0,:,[0,1,3]],ob[:,1,:,[1,0,3]]) and
        np.array_equal(collected['shift'][:,0],-collected['shift'][:,1]),'fixed endpoint symmetry')
    require(np.array_equal(collected['counts'][:,0],collected['counts'][:,1]),'changed assignments')
    sh=collected['shuffled']
    require(np.allclose(sh[:,:,:,1,:,3:],ob[:,:,:,2,None,3:],atol=1.e-14,rtol=0) and
        np.array_equal(sh[:,:,:,0,:,3:],sh[:,:,:,2,:,3:]),'permutation rank symmetry')
    a=collected['alarms']
    require(np.array_equal((a[...,1]+a[...,3]).sum(-2)[...,1],
             np.repeat(ob[...,0,None],2,axis=-1)),'rescue totals')
    sm.calibration_effect(ob)
    for i in (4,7):
        sm.factorial(ob[...,0,:],ob[...,i,:],ob[...,i+1,:],ob[...,2,:])
    return dict(**artifacts,**collected)


def piece(i):
    rows,names,root,stamp,verify=CACHE
    meta,fields=names[i]
    path=root/'products'/f'{i:02d}'
    ack=path/'accepted.json'
    data=path/'effects.npz'
    inp=path/'input.npz'
    info=path/'order.json'
    fixed=dict(dataset=meta['dataset'],product=meta['product'],index=i,stamp=stamp,n=len(rows))
    if ack.exists() and not verify:
        v=load(ack)
        require(all(v[k]==q for k,q in fixed.items()) and all(v[k]==hashfile(q) for k,q in
                   [('order',info),('inputs',inp),('output',data)]),'incomplete prior evidence')
    else:
        start=time.time()
        cpu=time.process_time()
        s.rs.fixed(info,meta,verify)
        first=p.compress(inp,fields,verify)
        arrays=compute(meta,fields,rows)
        second=p.compress(data,arrays,verify)
        clock=load(ack)['clock'] if ack.exists()else dict(start=start,stop=time.time(),cpu=time.process_time()-cpu)
        v=s.rs.fixed(ack,dict(**fixed,clock=clock,inputs=first,output=second,order=hashfile(info)),verify)
    print(i,meta['dataset'],meta['product'],len(rows),round(v['clock']['cpu'],3),flush=True)
    return hashfile(ack)


def tests():
    r=unittest.TextTestRunner(verbosity=1).run(
           unittest.defaultTestLoader.loadTestsFromNames(['test_se_permutation','test_se_metrics']))
    require(r.wasSuccessful() and r.testsRun>=10 and not r.skipped and sm.METRICS==NAMES,'P24 tests')


def main(action,workers,verify):
    global CACHE
    install()
    tests()
    if action=='test':
        return
    rows,links,counts,totals=se.signed_cases()
    print(counts,totals,len(rows),flush=True)
    if action=='check':
        print(check(rows,links))
        return
    dev=design(rows,links)
    data=batches(rows)
    if action in ('smoke','seal'):
        for i in [0,11,12,26,27]:
            meta,fields=data[i]
            trial=compute(meta,fields,rows[:2]+rows[-1:])
            print(meta['product'],trial['observed'].shape,trial['shuffled'].shape,flush=True)
        if action=='seal':
            require(not LOCK.exists() and not (R/'control'/(TAG+'-id')).exists(),'already sealed')
            s.rs.fixed(LOCK,dict(design=dev,stamp=digest(dev)),False)
            print('sealed',check(rows,links))
        return
    stamp=check(rows,links)
    tables={k:checked_csv(OUT/(k+'.csv'),v,verify)for k,v in
      [('cases',rows),('origins',links),('counts',[dict(**counts,**{'states_'+x:y for x,y in totals.items()})])]}
    payload=dict(stamp=stamp,cases=len(rows),products=len(data),reps=REPS)
    root=run_dir(TAG)if verify else allocate(TAG,[run_dir(k).name for k in parents()],**payload)
    require(load(root/'config.json')['scope']==payload,'unsigned run')
    CACHE=rows,data,root,stamp,verify
    with mp.get_context('fork').Pool(workers)as pool:
        hashes=list(pool.imap(piece,[27,*range(27)],chunksize=1))
    require(stamp==check(rows,links) and len(hashes)==28,'source drift')
    s.rs.fixed(root/'accepted.json',dict(**payload,config=hashfile(root/'config.json'),run=root.name,
         tables=tables,pieces=hashes[1:]+hashes[:1]),verify)
    print('accepted',root.name,verify,flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('action',choices=('test','smoke','seal','check','run'))
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    main(args.action,args.workers,args.verify)
