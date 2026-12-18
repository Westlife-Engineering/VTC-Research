"""Signed P21b readout. The stored P21 estimates are re-created before any interpretation."""
from pathlib import Path
from argparse import ArgumentParser
import multiprocessing as mp
import time
import sys
import unittest
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'centering'))
import overview as ov
from overview import s,cr,I,P,F,st
from common6 import R,load,hashfile,put,run_dir,digest,require,keyset
from authority import allocate,AUTH
import tie_effects as e

DS='KSDD2'
ROOT=R/'extension/tie_resolution'
LOCK=ROOT/'plan.json'
NAME='resolution-test-'+DS
PARENT=(cr.draw(DS),cr.raw(DS))
SHIFT=('L_to_B','W_to_R','AP192_to_A')
SIZE=128
PIECES=tuple((i,min(len(F),i+SIZE))for i in range(0,len(F),SIZE))
FILES=('PLAN.md','tie_effects.py','tie_run.py','test_effects.py','../authority.py','../centering/overview.py',
       '../centering/center_stats.py','../centering/center_run.py','../centering/center.py')
CURRENT=None


def spec():
    return dict(source={k:hashfile(HERE/k) for k in FILES},subjects=digest(list(F)),
              stats=hashfile(st.OUT/DS/'accepted.json'),version=cr.check(),authority=AUTH,
              inputs={k:hashfile(run_dir(k)/'accepted.json')for k in PARENT},batch=SIZE,
              values=list(e.HEAD),blocks=list(e.PACK),moves=list(e.MOVES),parts=list(e.PARTS),
              positive=list(e.POS),spans=list(SHIFT))


def check():
    doc=load(LOCK)
    require(digest(spec())==doc['stamp']==digest(doc['spec']),'P21b seal mismatch')
    return doc['stamp']


def inputs():
    b=ov.checked(DS,cr.check())
    p=load(s.LOCK)['design']['prior']
    q,score,w,gate,_=s.hosts('test',DS,p)
    y=np.array([r['gold']for r in q],dtype=np.int64)
    t=gate[:,s.GATE].astype(np.int64)
    shift=np.array(b['normal_points'][0])
    require(score.shape==(1004,233) and y.sum()==110 and np.isin(t,[0,1]).all(),'population')
    x=score[:,s.NAMES['low']]
    a=score[:,s.STATIC.index('AP192')]
    require(np.array_equal(w,np.where(t,score[:,s.NAMES['high']],x)),'branch identity')
    base=b['points'][st.METRICS.index('ap')][b['switch_columns']]
    # KINDS is L W B R A AP192.  Match the three stored raw and shifted pairs.
    expected=base[:,[[0,2],[1,3],[5,4]]]
    ref=s.library()[DS,'surface'][0].mean(0)
    require(np.array_equal(shift,
        ref[s.NAMES['high']]-
        ref[s.NAMES['low']]),'normal shift')
    return q,dict(y=y,t=np.ascontiguousarray(t.T),delta=shift,x=np.ascontiguousarray(x.T),
                  w=np.ascontiguousarray(w.T),a=a.copy(),expected=expected)


def one(i,z):
    shifts=z['delta'][i]
    return [e.evaluate(z['y'],z['t'][i],a,j) for a,j in
          ((z['x'][i],shifts),(z['w'][i],-shifts),(z['a'],shifts))]


def block(span):
    folder,z,stamp,verify=CURRENT
    lo,hi=span
    dst=folder/'batches'/f'{lo:05d}'
    fields={'start':lo,'stop':hi,'stamp':stamp,'arms':list(F[lo:hi])}
    if not verify and (dst/'accepted.json').exists():
        rec=load(dst/'accepted.json')
        require(all(rec[k]==v for k,v in fields.items()) and all(
              hashfile(dst/k)==v for k,v in rec['files'].items()),'bad saved chunk')
        return rec['error']
    start=time.process_time()
    g=[part for i in range(lo,hi) for part in one(i,z)]
    header,events,moves,pvec=zip(*g,strict=True)
    stored=np.stack(header).reshape(-1,3,len(e.HEAD))
    err=np.abs(stored[:,:,[0,3]]-z['expected'][lo:hi]).max()
    require(err<1.e-14,'P21 estimate')
    data={'head':stored,'tie_key':np.r_[0,np.cumsum([len(v)for v in events])],
       'groups':np.concatenate(events),'moves':np.stack(moves).astype(np.int16).reshape(-1,3,110,3,4),
       'positive':np.stack(pvec).reshape(-1,3,110,len(e.POS))}
    files={n+'.npy':s.rs.stable_array(dst/(n+'.npy'),v,verify)for n,v in data.items()}
    core={**fields,'files':files,'error':float(err)}
    path=dst/'accepted.json'
    if not path.exists() and not verify:
        put(path,dict(**core,cpu=time.process_time()-start,sealed=time.time()))
    a=load(path)
    require(all(a[k]==v for k,v in core.items()),'receipt changed')
    return err


def tests():
    suite=unittest.defaultTestLoader.loadTestsFromName('test_effects')
    r=unittest.TextTestRunner(verbosity=1).run(suite)
    require(r.testsRun==6 and r.wasSuccessful(),'P21b unit checks')


def run(mode,workers,verify):
    global CURRENT
    s.install()
    tests()
    if mode=='seal':
        require(not LOCK.exists() and not (R/'control'/(NAME+'-id')).exists(),'already signed')
        before=spec()
        q,z=inputs()
        for i in [0,1,88,99,I['CT4153'],I['SC1821'],len(F)-1]:
            m=np.array([v[0] for v in one(i,z)])[:,[0,3]]
            require(m.shape==(3,2) and np.max(np.abs(m-z['expected'][i]))<1.e-14,'smoke')
        require(spec()==before,'input change')
        put(LOCK,dict(spec=before,stamp=digest(before),sealed=time.time()),pretty=True)
        print('locked',check(),flush=True)
        return
    stamp=check()
    if mode=='check':
        print('checked',stamp,flush=True)
        return
    q,z=inputs()
    payload=dict(stamp=stamp,population=keyset(q),policies=len(F),pieces=len(PIECES))
    folder=run_dir(NAME) if verify else allocate(NAME,[run_dir(k).name for k in PARENT],**payload)
    require(load(folder/'config.json')['scope']==payload,'source binding')
    for k in ('y','delta','t'):
        s.rs.stable_array(folder/(k+'.npy'),z[k],verify)
    CURRENT=(folder,z,stamp,verify)
    with mp.get_context('fork').Pool(workers) as pool:
        err=[]
        for i,v in enumerate(pool.imap(block,PIECES,chunksize=1)):
            err.append(float(v))
            if i%10==0:
                print('checked',i,len(err),max(err),flush=True)
    hashes={f'batches/{i:05d}/accepted.json':hashfile(folder/f'batches/{i:05d}/accepted.json')for i,_ in PIECES}
    hashes.update({n+'.npy':hashfile(folder/(n+'.npy'))for n in ('y','delta','t')})
    require(check()==stamp,'seal drift')
    rec=dict(**payload,files=hashes,error=max(err),run=folder.name,config=hashfile(folder/'config.json'))
    s.rs.fixed(folder/'accepted.json',rec,verify)
    print('finished',folder,verify,max(err))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=('seal','check','run'))
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    run(args.mode,args.workers,args.verify)
