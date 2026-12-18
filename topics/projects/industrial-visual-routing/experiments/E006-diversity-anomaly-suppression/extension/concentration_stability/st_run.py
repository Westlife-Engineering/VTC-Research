"""P28b. Match all selected P28 routes, original gates, shifts and controls across four draws."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import multiprocessing as mp
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/k)for k in ('concentration','reference_floor')]
import cp_replay as cp
import cp_stats as summary
import rf_run as rf
import rf_attribution as ra
from rf_run import (DS,V,M,K,R,REF,checked_csv,install,require,load,digest,hashfile,keyset,run_dir,
    s,p,cr,AUTH,allocate,REPS,SEED,MODES,METRICS,cohort,calibrate,_prepare)

ROOT=R/'extension/concentration_stability'
OUT=HERE/'results'
LOCK=ROOT/'protocol.json'
ROLES=('W','G','Bm','L','U')
FILES=('PLAN.md','st_run.py','../reference_floor/rf_run.py','../reference_floor/rf_attribution.py',
       '../calibration_split/cs_resample.py','../concentration/cp_stats.py','../concentration/cp_replay.py',
       '../operations/control.py','../authority.py','../../statistics6.py','../../stats_bootstrap6.py')
WIDTH=64
CTX=None


def tag(d):
    return 'concentration-stability-'+d


def parents(d):
    return [cp.source(d),cp.tag(d),rf.tag(d)]


def design():
    stamp=cp.check()
    floor=load(rf.LOCK)
    require(floor['stamp']==digest(floor['design'])and all(
       hashfile(rf.HERE/f)==v for f,v in floor['design']['files'].items()),'P27b methodology')
    cases,columns,names,ix=cp.data()
    overview=cp.csv_rows(cp.LOC/'overview.csv')
    src=load(summary.RW/'accepted.json')
    require(hashfile(cp.LOC/'overview.csv')==src['overview']['sha256'] and src['source']==hashfile(summary.__file__)
         and src['stamp']==stamp and [r['case']for r in overview]==[r['case']for r in cases],'P28 results')
    seq=list(dict.fromkeys([*range(24),*(int(j)for k in ROLES for j in ix[k])]))
    ids=[names[j]for j in seq]
    require(len(seq)==3836 and len(ids)==len(set(ids)) and len(cases)==1889 and ids[:24]==list(REF),'matrix')
    return dict(stamp=stamp,prior=floor['stamp'],authorization=AUTH,columns=ids,subset=seq,
          inputs={k:hashfile(run_dir(k)/'accepted.json') for d in DS for k in parents(d)},
          assembly=hashfile(summary.RW/'accepted.json'),files={f:hashfile(HERE/f)for f in FILES},
          roles=list(ROLES),reps=REPS,seed=SEED,metrics=list(METRICS),modes=list(MODES),width=WIDTH)


def check():
    h=load(LOCK)
    require(h['stamp']==digest(h['design'])==digest(design()),'P28b seal')
    return h['stamp'],h['design']


def columns(spec):
    cases,allcols,names,ix=cp.data()
    lookup={k:j for j,k in enumerate(spec['columns'])}
    return cases,{k:np.array([lookup[names[j]]for j in ix[k]])for k in ROLES}


def data(d,spec,draws):
    root=run_dir(cp.source(d))
    meta=load(root/'accepted.json')
    idx=spec['subset']
    names=tuple(spec['columns'])
    require(meta['stamp']==spec['stamp']and meta['run']==root.name and hashfile(root/'config.json')==meta['config']
            and meta['archive']==hashfile(root/'readout.npz')and
            names==tuple(meta['columns'][j]for j in idx),'response')
    c,q=[cohort(d,ph)[1]for ph in ('cal','test')]
    require(keyset(c)==meta['cal']and keyset(q)==meta['test'],'identity')
    with np.load(root/'readout.npz',allow_pickle=False)as f:
        a,x,t=f['cal'][:,idx],f['test'][:,idx],f['cuts'][:,idx]
    cuts=calibrate(d,c,a,arm_ids=names)
    cal=_prepare(d,'cal',c,a,names,None)
    test=_prepare(d,'test',q,x,names,None)
    require(list(cuts.cuts)==meta['products']==list(cal.products)==list(test.products) and
          np.array_equal(t,[[cuts.cuts[k][j]for j in names] for k in cuts.cuts]),'calibration')
    prior=None
    if draws:
        v,u,labels=s.rs.read_draws(cp.tag(d),d,tuple(meta['columns']),meta['stamp'],[cp.source(d)])
        require(labels==meta['products'],'P28 product order')
        prior={k:z[:,idx]for k,z in v.items()}
    return cal,test,cuts,t,prior


def sliced(inp,ab):
    return replace(inp,scores=inp.scores[:,ab],arm_ids=inp.arm_ids[ab])


def compute(inputs,start,stop):
    c,q,cuts,t,prior=inputs
    part=slice(start,stop)
    cal,test=sliced(c,part),sliced(q,part)
    arr,prod=cr.evaluate(cal,test,cuts.cuts,0,stop-start)
    require(all(np.array_equal(arr[cr.BOTH,i],prior[k][:,part]) for i,k in enumerate(METRICS))
        and (arr[0]==arr[0,:,:1]).all()and (arr[:,:,0]==arr[0,:,0]).all()
        and (arr[:,:3]==prod.sum(0)).all(),'draw identity')
    # The full set of thresholds is used later for both directions of the transfer.
    cut,_=rf.thresholds(cal,test,None,[],prod)
    require(np.array_equal(cut[:,0],t[:,part]),'nominal threshold')
    return dict(values=arr,counts=prod,cuts=cut)


def process(bounds):
    inputs,root,stamp,verify=CTX
    a,b=bounds
    start=time.monotonic()
    arrays=compute(inputs,a,b)
    archive=p.compress(root/'panels'/f'{a:04}.npz',arrays,verify)
    rec=dict(stamp=stamp,first=a,stop=b,archive=archive)
    s.rs.fixed(root/'panels'/f'{a:04}.json',rec,verify)
    print('matched',root.name,a,b,round(time.monotonic()-start,3),flush=True)
    return str(a),hashfile(root/'panels'/f'{a:04}.json')


def blocks(spec):
    return list(s.rs.pieces(len(spec['columns']),WIDTH))


def run(d,workers,verify):
    global CTX
    stamp,spec=check()
    inputs=data(d,spec,True)
    root=run_dir(tag(d))if verify else allocate(tag(d),[run_dir(k).name for k in parents(d)],stamp=stamp,dataset=d)
    CTX=inputs,root,stamp,verify
    with mp.get_context('fork').Pool(workers)as pool:
        table=dict(pool.imap_unordered(process,blocks(spec)))
    require(len(table)==len(blocks(spec)) and stamp==check()[0],'coverage')
    s.rs.fixed(root/'accepted.json',dict(stamp=stamp,run=root.name,dataset=d,
               products=list(inputs[1].products),config=hashfile(root/'config.json'),
               blocks=table,columns=spec['columns']),verify)
    print('signed',d,stamp,verify,flush=True)


def header(d,stamp,spec):
    root=run_dir(tag(d))
    meta=load(root/'accepted.json')
    require(meta['stamp']==stamp and meta['run']==root.name and meta['dataset']==d
       and meta['columns']==spec['columns']and meta['config']==hashfile(root/'config.json')
       and set(meta['blocks'])=={str(a)for a,_ in blocks(spec)},'panel root')
    return root,meta


def read(root,meta,a,b):
    file=root/'panels'/f'{a:04}.json'
    receipt=load(file)
    require(hashfile(file)==meta['blocks'][str(a)]and receipt['stamp']==meta['stamp']and
            receipt['first']==a and receipt['stop']==b and
            hashfile(file.with_suffix('.npz'))==receipt['archive'],'receipt')
    return np.load(file.with_suffix('.npz'),allow_pickle=False)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('mode',choices=('seal','check','smoke',*DS))
    cli.add_argument('--workers',type=int,default=8)
    cli.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    install()
    if args.mode in ('smoke','seal'):
        spec=design()
        for d in (K,M,V):
            inputs=data(d,spec,True)
            res=compute(inputs,0,3)
            print('smoke',d,res['values'].shape,res['counts'].shape,flush=True)
            del inputs
        if args.mode=='seal':
            require(design()==spec and not LOCK.exists()and not any((R/'control'/(tag(d)+'-id')).exists()
                    for d in DS),'new sealed batch')
            s.rs.fixed(LOCK,dict(design=spec,stamp=digest(spec)),False)
            print(check()[0],flush=True)
    elif args.mode=='check':
        print(check()[0])
    else:
        run(args.mode,args.workers,args.verify)
