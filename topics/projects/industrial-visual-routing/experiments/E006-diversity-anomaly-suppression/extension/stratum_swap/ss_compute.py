"""P21e. Paired controls where only one class receives the shuffled high-side mask."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import multiprocessing as mp
import sys
import time
import unittest
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'two_sides'))
import ts_compute as ts
from ts_compute import (s,F,I,R,AUTH,END,allocate,run_dir,digest,hashfile,load,put,
                         require,SIDES,MODES,METRICS,REGIONS,TOL)
import ss_rank as kernel
LOCK=R/'extension/stratum_swap/protocol.json'
OUT=HERE/'results'
TAG='stratum-swap-KSDD2'
LEVELS=(0,3)
MOVES=('normal','positive','both')
FOCUS='CT4411'
ARMS=tuple(k for k in F if s.POLICY[k]['gate']=='risk'and s.POLICY[k]['axis']=='lambda'
                                and int(s.POLICY[k]['changes'])==1)+(FOCUS,)
INDEX=np.array([I[k]for k in ARMS])
GROUPS=('grid','scale','all','CT4411')
RISK=ts.GATES.index('risk')
SOURCE=('PLAN.md','ss_compute.py','ss_rank.py','test_ss_rank.py','../two_sides/ts_compute.py',
                 '../two_sides/ts_metrics.py','../high_side/high_metrics.py','../authority.py',
                 '../operations/control.py')
CURRENT=None


def groups():
    return {'grid':np.flatnonzero([s.POLICY[k]['family']=='grid' and k!=FOCUS for k in ARMS]),
            'scale':np.flatnonzero([s.POLICY[k]['family']=='scale'for k in ARMS]),
            'all':np.arange(330),FOCUS:np.array([330])}


def confirm():
    g=groups()
    require(tuple(map(len,g.values()))==(180,150,330,1) and len(ARMS)==len(set(ARMS))==331,
            'stratification')
    require(tuple(str(ts.LEVELS[i])for i in LEVELS)==('1','8')and s.POLICY[FOCUS]['gate']=='risk'
       and ts.ASSIGNMENTS==4096,'reference scope')
    suite=unittest.defaultTestLoader.loadTestsFromName('test_ss_rank')
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    require(result.wasSuccessful()and result.testsRun>=3 and not result.skipped,'rank tests')


def design():
    return dict(parent=ts.check()['stamp'],receipt=hashfile(run_dir(ts.NAME)/'accepted.json'),
      controls=AUTH,files={k:hashfile(HERE/k)for k in SOURCE},arms=list(ARMS),levels=list(LEVELS),
      variations=list(MOVES),modes=list(MODES),metrics=list(METRICS),pieces=len(ARMS),draws=4096)


def check():
    v=load(LOCK)
    require(digest(v['spec'])==digest(design())==v['stamp'],'P21e registration drift')
    return v['stamp']


def assignments(e):
    zero=e.gate[RISK]
    y=e.truth
    reference=e.masks[RISK,list(LEVELS)]
    result=np.stack([np.where(v,reference,zero)for v in (y==0,y!=0,y>=0)],axis=1)
    require(result.shape==(2,3,4096,len(y)) and result.dtype==bool and np.all(result[:,:,0]==zero)
      and np.array_equal(result[:,2],reference) and np.all(result[:,:,:,~e.singleton]==zero[~e.singleton]),
      'paired masks')
    for l,j in enumerate(LEVELS):
        for truth in range(3):
            for band in np.unique(e.bands[j,y==truth]):
                take=(y==truth)&(e.bands[j]==band)
                require(np.all(result[l][:,:,take].sum(2)==zero[take].sum()),'group leakage')
    require(np.all(result[:,0,:][:,:,y!=0]==zero[y!=0])and
            np.all(result[:,1,:][:,:,y==0]==zero[y==0]),'locked side')
    observed=np.all(e.preference[INDEX]>TOL,axis=(1,2,3))
    require([int(observed[groups()[k]].sum())for k in ('grid','scale')]==[17,22],'P21d counts')
    return result


def arrays(e,masks,i):
    arm=ARMS[i]
    parent=I[arm]
    values=np.empty((2,3,4096,2,3,3,2))
    pairs=np.empty((2,3,4096,2,3,4))
    for h,mode in enumerate(MODES):
        scores=e.raw_scores(arm,mode)
        for lv in range(2):
            for j in range(3):
                v,q=kernel.evaluate(e.y,scores[:,0],scores[:,1],masks[lv,j])
                require(np.allclose(q.sum(-1),v[:,:,2,1],atol=TOL,rtol=0),'region sum')
                values[lv,j,:,h]=v
                pairs[lv,j,:,h]=q
    require(np.isfinite(values).all() and np.isfinite(pairs).all(),'measurement')
    require(np.allclose(values[:,:,0,:,:,2],e.full[parent,:,:3],atol=TOL,rtol=0),'whole endpoints')
    a=values[:,:,:,:,1,:2]-values[:,:,:,:,0,:2]
    a[...,1,:]*=-1
    diff=a.swapaxes(3,4)
    anchor=e.shuffled(arm)[list(LEVELS)]
    require(np.allclose(diff[:,2],anchor,atol=TOL,rtol=0)and
            np.allclose(diff[:,:,0],e.preference[parent],atol=TOL,rtol=0),'P21d preference')
    counts=e.pair_transitions[parent]
    change=np.subtract.outer(np.arange(3),np.arange(3)).T
    contribution=(counts*change).sum((-2,-1))/(2*int(e.y.sum())*int((e.y==0).sum()))
    q=pairs[:,:,0]
    actual=q[..., [1,2,2],:]-q[..., [0,0,1],:]
    require(np.allclose(contribution,actual,atol=TOL,rtol=0),'P21d pair transitions')
    require(np.allclose(values[...,2,0,:],values[...,1,0,:],atol=TOL,rtol=0)and
            np.allclose(values[...,2,1,:],values[...,0,1,:],atol=TOL,rtol=0),'W within band')
    return dict(metrics=values,pairs=pairs)


def piece(i):
    e,masks,folder,mark,verify=CURRENT
    here=folder/'pieces'/f'{i:03d}'
    start=time.process_time()
    arr=arrays(e,masks,i)
    ts.save_part(here,dict(index=i,stamp=mark,arm=ARMS[i]),arr,verify,start)
    return hashfile(here/'accepted.json')


def producer(action,workers,verify):
    global CURRENT
    confirm()
    if action=='test':
        return
    s.install()
    if action=='check':
        print(check())
        return
    e=ts.open_results()
    masks=assignments(e)
    if action in ('smoke','seal'):
        for i in (0,180,330):
            arrays(e,masks,i)
        if action=='seal':
            require(not LOCK.exists() and not (R/'control'/(TAG+'-id')).exists(),'already registered')
            spec=design()
            s.rs.fixed(LOCK,dict(spec=spec,stamp=digest(spec)),False)
            print(check())
        print('validated masks and three directions')
        return
    stamp=check()
    dst=run_dir(TAG) if verify else allocate(TAG,[e.folder.name],stamp=stamp,draws=4096,directions=len(ARMS))
    columns={k:getattr(e,k)for k in ('truth','y','singleton','bands','ranks')}
    columns.update(masks=masks,prior=e.stage[INDEX],control=e.p22_joint[INDEX],index=INDEX)
    hashes={k:s.rs.stable_array(dst/(k+'.npy'),a,verify)for k,a in columns.items()}
    info=[dict(index=j,**s.POLICY[k])for j,k in enumerate(ARMS)]
    table=s.checked_csv(OUT/'directions.csv',info,verify)
    CURRENT=e,masks,dst,stamp,verify
    started=time.time()
    pieces=[]
    with mp.get_context('fork').Pool(workers) as pool:
        for j,v in enumerate(pool.imap(piece,range(len(ARMS)),chunksize=1),1):
            pieces.append(v)
            if j%20==0 or j==len(ARMS):
                print(j,len(ARMS),round(time.time()-started,2),verify,flush=True)
    require(check()==stamp and len(pieces)==331 and time.time()<END,'end audit')
    s.rs.fixed(dst/'accepted.json',dict(stamp=stamp,run=dst.name,config=hashfile(dst/'config.json'),
       parent=e.receipt['population'],table=table,arrays=hashes,pieces=pieces),verify)
    print('accepted',dst,verify)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('action',choices=('test','smoke','seal','check','run'))
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--workers',type=int,default=8)
    args=cli.parse_args()
    producer(args.action,args.workers,args.verify)
