"""P26b. Reconstruct closed-interval micro-recall curves from signed P26 answers."""
from argparse import ArgumentParser
from pathlib import Path
import multiprocessing as mp
import sys
import time
import unittest
import numpy as np
import oc_metrics as om
import oc_rank as rank

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'host_frontier'))
import hf_decompose as hd
from hf_decompose import (s,p,require,install,digest,load,hashfile,run_dir,AUTH,allocate,
                          checked_csv,sm,DEN,REF,R,V,M,SIGNALS)
from hf_inputs import csv_rows
ROOT=R/'extension/operating_curve'
OUT=HERE/'results'
LOCK=ROOT/'protocol-v2.json'
TAG='operating-curve'
FILES=('PLAN.md','oc_compute.py','oc_metrics.py','oc_rank.py','test_oc_metrics.py','test_oc_rank.py')
DATASETS=(V,M)
CACHE=None


def spec():
    d=run_dir(hd.TAG)
    rec=load(d/'accepted.json')
    stamp=hd.check()
    require(stamp==rec['stamp']and rec['run']==d.name and rec['config']==hashfile(d/'config.json')
      and rec['totals']==hashfile(d/'totals.npz')and len(rec['pieces'])==28,'P26 receipt')
    return dict(authorization=AUTH,parent=stamp,receipt=hashfile(d/'accepted.json'),
        sources={k:hashfile(HERE/k)for k in FILES},points=list(map(list,om.POINTS)),
        windows=list(map(list,om.WINDOWS)),names=list(om.NAMES),score='micro recall',
        eps=om.EPS,controls=list(REF))


def check():
    v=load(LOCK)
    require(digest(v['design'])==v['stamp']==digest(spec()),'P26b signature')
    return v['stamp']


def tests():
    suite=unittest.defaultTestLoader.loadTestsFromNames(['test_oc_metrics','test_oc_rank'])
    r=unittest.TextTestRunner(verbosity=1).run(suite)
    require(r.testsRun>=12 and r.wasSuccessful() and not r.skipped,'synthetic checks')


def prepare():
    d=run_dir(hd.TAG)
    rec=load(d/'accepted.json')
    cases=csv_rows(hd.OUT/'cases.csv')
    with np.load(d/'totals.npz',allow_pickle=False)as f:
        idx=f['eligible']
        anchor={k:f[k]for k in ('direct','direct_rules','pooled_observed','pooled_controls','ks_stage')}
    require(len(idx)==1488 and len(cases)==1506 and
            np.array_equal(idx,[i for i,r in enumerate(cases) if 'I_12'not in (r['low'],r['high'])]),
            'support coverage')
    items=[]
    for i,h in enumerate(rec['pieces']):
        a=hd.checked(d,i,h)
        meta=load(a/'order.json')
        if i==27:
            require(meta['dataset']==hd.K,'KSDD2 order')
            continue
        with np.load(a/'inputs.npz',allow_pickle=False)as f:
            y=f['labels']
        ds=meta['dataset']
        require(ds==(V if i<12 else M) and len(y)==len(meta['test']['rows']),'product order')
        items.append(dict(index=i,dataset=ds,product=meta['product'],normal=int((y==0).sum()),
                          micro=int((y==1).sum()),other=int((y==2).sum())))
    axes={ds:rank.axis([v['normal']for v in items if v['dataset']==ds],om.POINTS)for ds in DATASETS}
    return cases,idx,items,axes,anchor


def paired(score,y,n,d):
    curves=rank.evaluate(score,y,n,d)
    require(np.all(np.diff(curves.reshape(len(score),-1),axis=1)>=-1.e-12),'non-monotone polygon')
    obs=om.readout(n/d,curves)
    q=om.micro_pairs(score,y)
    require(np.allclose(obs[:,-1],q,rtol=0,atol=3e-12),'micro-pair area')
    return curves


def replay(path,cases,idx,n,d):
    names=load(path/'order.json')['columns']
    require(tuple(names[:len(REF)])==REF,'control alignment')
    with np.load(path/'inputs.npz',allow_pickle=False)as f:
        x=f['test_scores']
        risk=f['test_risk']
        center=f['center'][0]
        y=f['labels']
    with np.load(path/'effects.npz',allow_pickle=False)as f:
        prior=dict(w=f['direct'][...,5],bm=f['observed'][:,:,:,4,5],ref=f['controls'][...,5])
    a,b=[np.asarray([names.index(r[k])for r in cases])for k in ('low','high')]
    gate=risk[[SIGNALS.index(r['signal'])for r in cases]]>=np.array([float(r['t'])for r in cases])[:,None]
    w=[]
    bm=[]
    for l,h in ((a,b),(b,a)):
        w.append(np.where(gate,x[h],x[l]))
        same=center[h[idx]]-center[l[idx]]
        bm.append(x[l[idx]]+np.where(gate[idx],same[:,None],0.))
    out={}
    for k,mat in (('w',np.stack(w,1)),('bm',np.stack(bm,1)),('ref',x[:len(REF)])):
        order=0 if k=='ref'else 2
        m=np.stack([mat,sm.merge(mat)],axis=order)
        c=paired(m.reshape(-1,len(y)),y,n,d).reshape(*m.shape[:-1],len(n),2)
        require(np.allclose(c[...,om.locate(n/d,.05),1],prior[k],atol=3.e-12,rtol=0),
                '5% right reading '+k+' '+path.name)
        out[k]=c
    return out


def product(i):
    cases,idx,items,axes,folder,verify=CACHE
    path=run_dir(hd.TAG)/'products'/f'{i:02d}'
    n,d=axes[items[i]['dataset']]
    curves=replay(path,cases,idx,n,d)
    h=p.compress(folder/'products'/f'{i:02d}.npz',curves,verify)
    return h


def pool(ds,folder,items,n,d,idx,anchor,hashes):
    take=[r for r in items if r['dataset']==ds]
    denom=np.asarray([r['micro']for r in take])
    require(denom.sum()==DEN[ds],'micro denominator')
    x=n/d
    parts=[]
    sums={}
    for r in take:
        i=r['index']
        path=folder/'products'/f'{i:02d}.npz'
        require(hashfile(path)==hashes[i],'piece receipt')
        with np.load(path,allow_pickle=False)as f:
            curves={k:f[k]for k in ('w','bm','ref')}
        parts.append(om.readout(x,curves['w'][idx]-curves['bm']))
        for k,t in curves.items():
            if k not in sums:
                sums[k]=np.zeros_like(t)
            sums[k]+=t
    result=dict(num=n,den=d,eligible=idx,micro=denom,products=np.array([r['index']for r in take]))
    for k,t in sums.items():
        t/=DEN[ds]
        result[k]=t
        result[k+'_read']=om.readout(x,t)
    j=DATASETS.index(ds)
    for k,val in [('w',anchor['direct'][j,...,5]),('ref',anchor['pooled_controls'][j,...,5]),
                  ('bm',anchor['pooled_observed'][j,:,:,:,4,5])]:
        require(np.allclose(result[k+'_read'][...,2],val,atol=1e-12,rtol=0),'aggregate 5% '+k)
    result['product_gap']=np.stack(parts)
    gap=result['w_read'][idx]-result['bm_read']
    require(np.allclose(result['product_gap'].sum(0)/DEN[ds],gap,atol=1.e-12,rtol=0),
             'product contributions')
    for count in (1,2):
        v,at=om.deletion(result['product_gap'],denom,count)
        result['drop'+str(count)]=v
        result['arg'+str(count)]=at
    w=result['w']
    ref=result['ref']
    ap=ref[:,REF.index('AP192')]
    # Pointwise envelope is sufficient for the minimum but not for width or average.
    for tag,mat in (('bm',w[idx]-result['bm']),('ap',w-ap)):
        result[tag+'_min'],result[tag+'_width']=om.measure(x,mat)
    result['ref_min']=om.measure(x,w-ref.max(1))[0]
    result['ref_index']=result['ref_read'].argmax(1)
    result['ref_win']=np.sum(result['w_read'][...,None,:]>
                                 result['ref_read']+om.EPS,axis=-2,dtype=np.int16)
    result['ks_stage']=anchor['ks_stage'][idx]
    result['qualify']=anchor['direct_rules'].all(-1)
    require(int(result['qualify'][idx,0].all(-1).sum())==453,'selection')
    return result


def main(action,workers,verify):
    global CACHE
    install()
    if action=='check':
        print(check())
        return
    tests()
    start=time.time()
    a=spec()
    cases,idx,items,axes,anchor=prepare()
    print('nodes',{d:len(v[0])for d,v in axes.items()},flush=True)
    if action in ('smoke','seal'):
        for i in (0,9,12,13,21,26):
            path=run_dir(hd.TAG)/'products'/f'{i:02d}'
            replay(path,cases,idx,*axes[items[i]['dataset']])
        if action=='seal':
            require(not LOCK.exists() and not (R/'control'/(TAG+'-id')).exists(),'old seal')
            s.rs.fixed(LOCK,dict(design=a,stamp=digest(a)),False)
            print(check(),flush=True)
        return
    mark=check()
    folder=run_dir(TAG)if verify else allocate(TAG,[run_dir(hd.TAG).name],stamp=mark,
                                        positions=len(cases),paired=len(idx))
    CACHE=cases,idx,items,axes,folder,verify
    with mp.get_context('fork').Pool(workers)as procs:
        hashes=[]
        for i,h in enumerate(procs.imap(product,range(len(items)),chunksize=1)):
            hashes.append(h)
            print('product',i,items[i]['product'],flush=True)
    outputs={}
    for ds in DATASETS:
        result=pool(ds,folder,items,*axes[ds],idx,anchor,hashes)
        outputs[ds]=p.compress(folder/(ds+'.npz'),result,verify)
        print(ds,len(result['num']),time.time()-start,flush=True)
    require(mark==check(),'signature drift')
    rec=folder/'accepted.json'
    times=load(rec)['time']if rec.exists()else dict(start=start,stop=time.time())
    s.rs.fixed(rec,dict(run=folder.name,stamp=mark,config=hashfile(folder/'config.json'),
      inputs=items,pieces=hashes,outputs=outputs,controls=list(REF),time=times),verify)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('action',choices=('check','smoke','seal','run'))
    ap.add_argument('--workers',default=6,type=int)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    main(args.action,args.workers,args.verify)
