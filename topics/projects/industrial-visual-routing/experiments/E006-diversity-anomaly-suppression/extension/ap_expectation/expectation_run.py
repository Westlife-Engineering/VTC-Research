"""P15d. Integrate AP before comparing actual and label-count-matched risk assignments."""
import argparse
from collections import defaultdict
from itertools import product
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import unittest

import numpy as np
from sklearn.metrics import average_precision_score
from expected_ap import ExpectedAP
from common6 import R,PLAN,csv_rows,hashfile,digest,load,put,keyset,require,run_dir
from analysis6 import checked_csv
from verification.archived import install

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'fixed_composition'))
import composition as last
from authority import AUTH, GUARD, END, allocate
from sampled_ap import ROUTES
prior,p=last.prior,last.p
DS=last.DS
BASE=R/'extension/ap_expectation'
LOCK=BASE/'protocol.json'
OUT=HERE/'results'
LIB=BASE/'expected_ap.so'
NAME='ap-integration-'
PATHS=tuple(ROUTES)
VARY=PATHS[3:]
KINDS=tuple(prior.PRE)
LEVELS=last.LEVELS
LIMIT=prior.REP+1
FOCUS={('KSDD2','surface'),('VisA','fryum')}
REPS=(512,LIMIT)
FILES=('PLAN.md','MATH.md','expected_ap.cpp','expected_ap.py','test_expected_ap.py','expectation_run.py')
PAYLOAD={}


def parents(ds):
    return last.NAME+ds,*last.parents(ds)


def inputs(ds):
    return {a:hashfile(run_dir(a)/('report/accepted.json' if a.startswith('equal-assess-') else 'accepted.json'))
            for a in parents(ds)}


def form():
    return dict(source={f:hashfile(HERE/f) for f in FILES},authorization=AUTH,prior=last.check()['stamp'],
                parents={ds:inputs(ds) for ds in DS},library=hashfile(LIB),kinds=list(KINDS),
                paths=list(PATHS),levels=list(LEVELS),seeds=list(p.SEEDS),rep=list(REPS),
                terms=['high','low','difference','forward_reverse','nonadditive'],python=sys.version,numpy=np.__version__)


def check():
    v=load(LOCK)
    require(v['spec']==form() and digest(v['spec'])==v['stamp'],'AP dependency drift')
    return v


def seal():
    require(not LOCK.exists() and time.time()<END and len(VARY)==6 and LIMIT==4096,'sealing scope')
    body=form()
    suite=unittest.defaultTestLoader.loadTestsFromName('test_expected_ap')
    tst=unittest.TextTestRunner(verbosity=2).run(suite)
    require(tst.wasSuccessful() and not tst.skipped and tst.testsRun>=7 and body==form(),'preflight')
    put(LOCK,dict(spec=body,stamp=digest(body),sealed=time.time(),tests=tst.testsRun),pretty=True)
    print('sealed',check()['stamp'])


def combinations(x):
    """Last axis of x is the nine-path AP. Preserve the interaction remainder."""
    high=x[...,PATHS.index('high_plus')]-x[...,PATHS.index('high_minus')]
    low=x[...,PATHS.index('low_plus')]-x[...,PATHS.index('low_minus')]
    direction=x[...,PATHS.index('forward')]-x[...,PATHS.index('reverse')]
    return np.stack((high,low,high-low,direction,direction-(high-low)),axis=-1)


def probabilities(mask,bank,key):
    h,l=ROUTES[key]
    if h==l:
        return bank[h]
    return np.where(mask[:,None],bank[h],bank[l])


def run_chunk(task):
    name,cat,k,level,lo,hi=task
    y,xx,bank,masks=PAYLOAD[cat]
    plan=xx[k]
    start=time.process_time()
    if name=='delete':
        out=[]
        for pos in range(lo,hi):
            keep=np.arange(len(y))!=pos
            omit=ExpectedAP(plan[0][keep],y[keep])
            out.append([omit.evaluate(probabilities(masks[0][0],bank,a)[keep])[0] for a in PATHS])
        result=np.array(out)
    else:
        result=np.empty((hi-lo,len(VARY)))
        for i,mask in enumerate(masks[level][lo:hi]):
            for j,a in enumerate(VARY):
                result[i,j]=plan[1].evaluate(probabilities(mask,bank,a))[0]
    return task,result,time.process_time()-start


def known(plan,score,y,bank,risk,coins):
    """Integrate degenerate laws of each original fixed seed independently."""
    cdf=np.stack(bank,axis=1).cumsum(-1)
    cdf/=cdf[:,:,-1,None]
    raw=[]
    for coin in coins.T:
        pick=(cdf<=coin[:,None,None]).sum(-1)
        values=[]
        for key,(h,l) in ROUTES.items():
            chosen=np.where(risk,pick[:,h],pick[:,l])
            ranks=score[np.arange(len(y)),chosen]
            exact=plan.evaluate(np.eye(19)[chosen])[0]
            require(abs(average_precision_score(y,ranks)-exact)<1.e-12,'point integration')
            values.append(exact)
        raw.append(values)
    return np.array(raw)


def prepare(ds,cat,q,x,meta,table,source,oldseeds):
    idx=np.flatnonzero([s['category']==cat for s in q])
    items=[q[i] for i in idx]
    y=prior.labels(items)>0
    risk=meta['risk'][idx]>=2.
    coins=meta['coin'][idx]
    prob=meta['probability'][idx,-1,-1]
    require(prob.shape==(len(idx),2,19) and p.GROUP[-1]=='cdf' and p.DOSES[-1]==1. and
            np.max(abs(prob.mean(1)-1./19))<1.e-13,'law orientation')
    bank=(np.full_like(prob[:,0],1./19),prob[:,0],prob[:,1])
    masks=[]
    seeds=[]
    for level in LEVELS:
        draw=source(f'masks-{level}-{cat}.npy')
        raw=source(f'ap-{level}-{cat}.npy')
        require(draw.shape==(LIMIT,len(y)) and np.array_equal(draw[0],risk)
                and raw.shape==(3,5,512,5),'prior permutations')
        masks.append(draw)
        seeds.append(raw)
    mu=p.normal_response(ds,cat).mean(0)
    computed=[]
    point=[]
    deleted=[]
    plans=[]
    positive=[]
    col=prior.variants(x,idx,mu)
    for i,k in enumerate(KINDS):
        score=col[k]
        plan=ExpectedAP(score,y)
        plans.append((score,plan))
        fixed=known(plan,score,y,bank,risk,coins)
        for j,seed in enumerate(p.SEEDS):
            want=oldseeds[cat,k,seed]
            np.testing.assert_allclose(fixed[j],[float(want[a]) for a in PATHS],atol=1.e-12,rtol=0.)
        for raw in seeds:
            np.testing.assert_allclose(combinations(fixed),raw[i,:,0],atol=2.e-12,rtol=0.)
        state=[plan.evaluate(probabilities(risk,bank,a)) for a in PATHS]
        ap=np.array([a[0] for a in state])
        pp=np.stack([a[1] for a in state],axis=-1)
        require(np.max(abs(pp.mean(0)-ap))<1.e-12,'mean precision')
        positive.append(pp)
        header=dict(dataset=ds,category=cat,kind=k,images=len(y),positive=int(y.sum()))
        for j,key in enumerate(PATHS):
            table['routes'].append(dict(**header,route=key,expected=ap[j],sampled=fixed[:,j].mean(),
                    sd=fixed[:,j].std(),low=fixed[:,j].min(),high=fixed[:,j].max()))
        for n,ix in enumerate(plan.positive_indices):
            table['positive'].append(dict(**header,row=int(ix),high=int(risk[ix]),micro=int(bool(items[ix].get('micro'))),
                     **dict(zip(PATHS,pp[n],strict=True)),direction=pp[n,3]-pp[n,4]))
        point.append(ap)
        computed.append(fixed)
    PAYLOAD[cat]=y,plans,bank,masks
    return dict(rows=items,actual=np.stack(point),precision=np.stack(positive),sampled=np.stack(computed),
             raw=np.stack(seeds),draws=np.full((2,3,LIMIT,9),np.nan),
             delete=np.full((3,len(idx),9),np.nan) if (ds,cat) in FOCUS else None)

def report(ds,cat,draws,raw,tables):
    for j,level in enumerate(LEVELS):
        for total in REPS:
            values=combinations(draws[j,:,:total]).transpose(1,0,2)
            tables['exact'].extend(last.describe(ds,cat,level,'ap',values))
        for i in (-1,*range(5)):
            sample=raw[j] if i<0 else np.delete(raw[j],i,axis=1)
            values=sample.mean(axis=1).transpose(1,0,2)
            tables['seeds'].extend(dict(omit='none' if i<0 else p.SEEDS[i],**r)
                      for r in last.describe(ds,cat,level,'ap',values))


def collect(ds,folder,verify,workers):
    PAYLOAD.clear()
    rawroot=run_dir(last.NAME+ds)
    mark=load(rawroot/'accepted.json')
    def source(name):
        path=rawroot/name
        require(hashfile(path)==mark['files'][name]['sha256'],'P15c changed '+name)
        if name.endswith('.npy'):
            return np.load(path,mmap_mode='r',allow_pickle=False)
        return csv_rows(path)
    old=run_dir(prior.NAME+ds)
    rec=load(old/'accepted.json')
    def base(name):
        require(hashfile(old/name)==rec['files'][name]['sha256'],'P15b changed')
        return csv_rows(old/name)
    require(mark['scope']['stamp']==last.check()['stamp'] and
            rec['scope']['stamp']==prior.check()['stamp'],'wrong ancestors')
    oldseeds={(v['category'],v['kind'],int(v['seed'])):v for v in base('ap.csv')}
    keys={v['category']:v['keyset'] for v in base('products.csv')}
    q,x,meta=p.data('test',ds,p.check())
    cats=sorted({t['category'] for t in q})
    require(cats==sorted(keys),'wrong categories')
    tables=defaultdict(list)
    files={}
    obs={}
    tasks=[]
    for cat in cats:
        item=prepare(ds,cat,q,x,meta,tables,source,oldseeds)
        require(keyset(item['rows'])==keys[cat],'wrong row order')
        item['draws'][:,:,:,:3]=item['actual'][None,:,None,:3]
        obs[cat]=item
        n=len(item['rows'])
        step=128 if n>600 else (512 if n>124 else 2048)
        for j,i in product(range(2),range(3)):
            tasks.extend(('main',cat,i,j,b,min(b+step,LIMIT)) for b in range(0,LIMIT,step))
        if item['delete'] is not None:
            tasks.extend(('delete',cat,k,0,b,min(b+32,n)) for k in range(3) for b in range(0,n,32))
    tasks.sort(key=lambda t:-len(obs[t[1]]['rows']))
    require(len(tasks)==len(set(tasks)),'duplicate task')
    print('checked reference laws',ds,len(cats),len(tasks),'chunks',flush=True)
    secs=0.
    before=time.time()
    with mp.get_context('fork').Pool(workers) as pool:
        for j,(task,value,cpu) in enumerate(pool.imap_unordered(run_chunk,tasks,chunksize=1),1):
            name,cat,k,level,a,b=task
            target=obs[cat]['delete'][k,a:b] if name=='delete' else obs[cat]['draws'][level,k,a:b,3:]
            require(np.isnan(target).all() and np.isfinite(value).all() and
                    np.min(value)>0. and np.max(value)<=1.+1.e-12,'integral output')
            target[:]=value
            secs+=cpu
            if j%16==0 or j==len(tasks):
                print(ds,j,len(tasks),'elapsed %.2f CPU %.2f'%(time.time()-before,secs),flush=True)
    for cat,o in obs.items():
        require(np.isfinite(o['draws']).all(),'missing draws')
        for v in o['draws']:
            np.testing.assert_array_equal(v[:,0],o['actual'])
        report(ds,cat,o['draws'],o['raw'],tables)
        if o['delete'] is not None:
            require(np.isfinite(o['delete']).all(),'incomplete deletion')
            for j,k in enumerate(KINDS):
                prior_delta=combinations(o['actual'][j])[3]
                for ix,vals in enumerate(o['delete'][j]):
                    r=o['rows'][ix]
                    delta=combinations(vals)[3]
                    tables['influence'].append(dict(dataset=ds,category=cat,kind=k,row=ix,
                          positive=int(r['gold']),micro=int(bool(r.get('micro'))),
                          **dict(zip(PATHS,vals,strict=True)),delta=delta,change=delta-prior_delta))
        for stem in ('actual','sampled','precision','draws','delete'):
            if o[stem] is not None:
                name=stem+'-'+cat+'.npy'
                files[name]=prior.save(folder/name,o[stem],verify)
    report(ds,'ALL',np.mean([obs[k]['draws'] for k in cats],0),np.mean([obs[k]['raw'] for k in cats],0),tables)
    oldref={(v['category'],v['strata'],v['kind'],v['side']):v for v in source('reference.csv') if v['metric']=='ap'}
    for v in tables['seeds']:
        if v['omit']=='none':
            before=oldref[v['category'],str(v['strata']),v['kind'],v['side']]
            require(all(abs(v[k]-float(before[k]))<1.e-12 for k in ('actual','random_mean','joint_tail')),
                    'P15c aggregation')
    require(len(tables['exact'])==60*(len(cats)+1) and len(tables['seeds'])==180*(len(cats)+1)
            and len(tables['routes'])==27*len(cats),'wrong inventory')
    PAYLOAD.clear()
    return tables,files,secs


def run(verify,workers):
    ctrl=check()
    all_rows=defaultdict(list)
    for ds in ('KSDD2','VisA','MVTec'):
        src=[run_dir(n).name for n in parents(ds)]
        tag=NAME+ds
        spec=dict(stamp=ctrl['stamp'],dataset=ds,receipts=inputs(ds))
        start,cpu=time.time(),time.process_time()
        if not verify:
            require(start<END,'execution target elapsed')
        folder=run_dir(tag) if verify else allocate(tag,src,**spec)
        cfg=load(folder/'config.json')
        require(cfg['scope']==spec and cfg['run']==folder.name and cfg['parents']==src and
                cfg['plan']==PLAN and cfg['authorization']==AUTH and cfg['budgets']==GUARD and
                ctrl['sealed']<=cfg['created']<END,'registration')
        tables,files,secs=collect(ds,folder,verify,workers)
        for name,data in tables.items():
            files[name+'.csv']=checked_csv(folder/(name+'.csv'),data,verify)
            all_rows[name].extend(data)
        meta=dict(files=files,scope=spec,configuration=hashfile(folder/'config.json'),run=folder.name)
        require(inputs(ds)==spec['receipts'],'changed input')
        dest=folder/'accepted.json'
        if not dest.exists() and not verify:
            put(dest,dict(**meta,start=start,sealed=time.time(),cpu_seconds=time.process_time()-cpu,worker_cpu=secs,workers=workers),pretty=True)
        require(all(load(dest)[k]==v for k,v in meta.items()),'accepted drift')
        all_rows['receipts'].append(dict(dataset=ds,run=folder.name,stamp=ctrl['stamp'],
                                         evidence=hashfile(dest),files=len(files)))
        print('verified',ds,folder.name,len(files),round(time.time()-start,2),flush=True)
    require(check()==ctrl,'drift')
    for name,data in all_rows.items():
        print(name,checked_csv(OUT/(name+'.csv'),data,verify))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['seal','run'])
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--workers',type=int,default=8)
    args=ap.parse_args()
    require(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
    install()
    if args.mode=='seal':
        seal()
    else:
        run(args.verify,args.workers)
