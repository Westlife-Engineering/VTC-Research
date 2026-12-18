"""P18b. Fix the low-response endpoint, compare all twenty choices for the high group."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import argparse
import io
import multiprocessing as mp
import os
import sys
import time
import unittest

import numpy as np
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score

from common6 import ALL, PLAN, R, digest, hashfile, keyset, load, put, require, run_dir, sha
from verification.archived import install
from analysis6 import checked_csv
from fast_pairs import prepare, evaluate

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent/'risk_proxy')]
from authority import allocate, AUTH, END, GUARD
import proxy_replay as prior
from proxy_assess import decompose

p=prior.design
MAP=prior.prior.prior.maps
NAMES=tuple(p.FORMULA)
SIGNAL=p.SIGNALS
LOW=NAMES.index('SETS_VLM')
HIGH=NAMES.index('ADORE_SINGLE')
FOCUS=('B1','ADORE_SINGLE','ST')
USE=[NAMES.index(a) for a in FOCUS]
REFS=FOCUS[1:]
SPLITS=(('dev','KSDD2'),('test','KSDD2'),('test','VisA'),('test','MVTec'))
DRAW=('count','labels')
KINDS=('actual','aligned','removed','only')
METRICS=('ap','auroc')
B=4096
T=2.
LABEL='high-endpoint-'
ROOT=R/'extension/high_endpoint'
LOCK=ROOT/'protocol.json'
OUT=HERE/'results'
FILES=('PLAN.md','endpoint.py','test_endpoint.py','fast_pairs.cpp','fast_pairs.py','test_fast_pairs.py',
       'KERNEL.md','../authority.py','../risk_proxy/proxy_replay.py','../risk_proxy/proxy_assess.py',
       '../risk_proxy/tail_proxy.py','../local_reference/profiles.py','../map_shape/measure.py')
CACHE={}
require(len(SIGNAL)==4 and len(NAMES)==20 and tuple(ALL[i] for i in p.HOST)==NAMES,'formula inventory')


def suffix(phase,ds):
    return phase+'-'+ds


def parents(phase,ds):
    return (prior.tag(phase,ds), MAP.tag(phase,ds), prior.TAG)


def source():
    return dict(sources={k:hashfile(HERE/k) for k in FILES}, authorization=AUTH,
        library=hashfile(prepare()),python=sys.version,numpy=np.__version__,sklearn=sklearn.__version__,
        prior=prior.check(),map_stamp=MAP.check(),paths=list(NAMES),signal=list(SIGNAL),
        splits=[list(v) for v in SPLITS],low=NAMES[LOW],high=NAMES[HIGH],focus=list(FOCUS),
        metrics=list(METRICS),kinds=list(KINDS),masks=list(DRAW),m=B,t=T,seed=[42,18,2],
        inputs={k:hashfile(run_dir(k)/'accepted.json') for u in SPLITS for k in parents(*u)})


def check():
    mark=load(LOCK)
    require(mark['spec']==source() and digest(mark['spec'])==mark['stamp'],'endpoint drift')
    return mark


def specs(y,allowed,high,seed):
    """The same permuted assignment is used for every response, metric and comparison."""
    result=np.broadcast_to(high,(len(DRAW),B,len(high))).copy()
    for j,groups in enumerate((np.zeros_like(y),y)):
        rng=np.random.default_rng([42,18,2,*seed,j])
        for value in np.unique(groups):
            ix=np.flatnonzero(allowed & (groups==value))
            loc=result[j,1:,:][:,ix]
            if loc.size and 0<high[ix].sum()<len(ix):
                result[j,1:,:][:,ix]=rng.permuted(loc,axis=1)
            require((result[j][:,ix].sum(1)==high[ix].sum()).all(),'permutation count drift')
    require((result[:,0]==high).all() and (result[:,:,~allowed]==high[~allowed]).all(),
            'replicate zero or duplicate drift')
    return result


def outcomes(scores,mu):
    require(scores.ndim==2 and scores.shape[1]==len(mu)==20 and
            np.isfinite(scores).all() and np.isfinite(mu).all(),'endpoint input')
    drift=mu-mu[p.ANCHOR]
    low=scores[:,LOW]
    residual=scores-drift
    location=scores[:,[p.ANCHOR]]+drift
    return ((low,scores),(low,scores-(mu-mu[HIGH])),
            (residual[:,LOW],residual),(location[:,LOW],location))


def delete_one(y,values):
    """All deletions from one actual assignment. Each row removes precisely one observation."""
    require(y.sum()>1 and (~y).sum()>1,'leave-one input')
    n=len(y)
    out=np.empty((n,len(USE),2))
    for j,a in enumerate(USE):
        v=values[:,a]
        # Aggregate by exactly tied, descending score. The contribution of a deleted
        # row can be recomputed from bin counts without sorting every subsequence.
        _,ix=np.unique(-v,return_inverse=True)
        pos=np.bincount(ix[y],minlength=ix.max()+1)
        neg=np.bincount(ix[~y],minlength=len(pos))
        for cls in (0,1):
            at=np.flatnonzero(y==cls)
            blocks,inv=np.unique(ix[at],return_inverse=True)
            keep=np.arange(len(pos))[None,:]==blocks[:,None]
            pz=pos[None,:]-cls*keep
            nz=neg[None,:]-(1-cls)*keep
            tp,fp=np.cumsum(pz,axis=1),np.cumsum(nz,axis=1)
            ap=np.sum(pz*tp/np.maximum(tp+fp,1),axis=1)/tp[:,-1]
            auc=np.sum(nz*(tp-.5*pz),axis=1)/(tp[:,-1]*fp[:,-1])
            out[at,j,0],out[at,j,1]=ap[inv],auc[inv]
    require(np.isfinite(out).all(),'nonfinite deletion')
    return out


def audit(y,values,est,choose):
    for j in choose:
        expected=(average_precision_score(y,values[:,j]),roc_auc_score(y,values[:,j]))
        np.testing.assert_allclose(est[j],expected,atol=1.e-12,rtol=0.)


def read(phase,ds,stamp,verify_witness=True):
    features=MAP.fields(phase,ds,MAP.check())[:,prior.INDEX]
    flags=features>=T
    q,values,meta=prior.data(phase,ds,stamp)
    groups=Counter(s['group_id'] for s in q)
    for m,cat in enumerate(sorted({s['category'] for s in q})):
        ix=np.flatnonzero([v['category']==cat for v in q])
        rows=[q[k] for k in ix]
        valid=np.array([groups[v['group_id']]==1 for v in rows])
        label=np.array([0 if not s['gold'] else 1 if s.get('micro') else 2 for s in rows])
        y=label>0
        require((~y).sum()>1 and y.sum()>1 and np.isfinite(features[ix]).all(),'product support')
        responses=prior.normal_response(ds,cat)
        mu=responses.mean(0)
        raw=np.array(values[np.ix_(ix,p.HOST)])
        arms=outcomes(raw,mu)
        masks=np.stack([specs(label,valid,flags[ix,j],(SPLITS.index((phase,ds)),m,j))
                        for j in range(len(SIGNAL))])
        require(raw.dtype==np.float64 and np.array_equal(masks[:,0,0].T,flags[ix]),'score identity')
        witnesses=0
        if verify_witness:
            pairs=p.fit(responses,prior.normal_features(ds,cat))[0]
            for (s,k,x),(l,h) in zip(p.GROUPS,pairs,strict=True):
                if l!=LOW:
                    continue
                a=p.SEEN[s,k,x,T]
                high=flags[ix,SIGNAL.index(s)]
                require(np.array_equal(meta['choices'][ix,p.PATHS.index(a)],p.HOST[np.where(high,h,l)]),
                        'P18 decisions')
                for j,tag in ((0,''),(2,'REM_'),(3,'ONLY_')):
                    lo,hi=arms[j]
                    require(np.array_equal(np.where(high,hi[:,h],lo),values[ix,p.ARMS.index(tag+a)]),
                            'P18 response '+a)
                witnesses+=1
            if ds=='KSDD2':
                for s in ('MS0924','MS1266'):
                    for k,x,a in [('G',0.,HIGH),('cross',.125,USE[0])]:
                        require(tuple(pairs[p.GROUPS.index((s,k,x))])==(LOW,a),'KSDD2 pair')
        yield cat,dict(y=y,labels=label,allow=valid,mu=mu,arms=arms,raw=raw,masks=masks,
            order=keyset(rows),witnesses=witnesses)


def worker(task):
    cat,s,g,k=task
    item=CACHE[cat]
    lo,hi=item['arms'][k]
    y=item['y']
    masks=item['masks'][s,g]
    cpu=time.process_time()
    a=evaluate(y,lo,hi,masks)
    require(a.shape==(B,len(NAMES),2) and np.isfinite(a).all(),'rank result')
    for i in ((0, B//2, B-1) if g==0 else (B//2,B-1)):
        audit(y,np.where(masks[i,:,None],hi,lo[:,None]),a[i],range(20) if i==0 else USE)
    return task,a,time.process_time()-cpu


def compare(header,arr,tables):
    """Keep product and macro families separate. Last axes of arr are draw, arm and metric."""
    require(arr.shape==(4,2,4,B,20,2) and np.isfinite(arr).all(),'table layout')
    np.testing.assert_array_equal(arr[:,0,:,0],arr[:,1,:,0])
    for i,s in enumerate(SIGNAL):
        for k,kind in enumerate(KINDS):
            for j,a in enumerate(NAMES):
                ap,auc=arr[i,0,k,0,j]
                tables['quality'].append(dict(**header,signal=s,kind=kind,high=a,ap=ap,auroc=auc))
    for ir,ref in enumerate(REFS):
        index=NAMES.index(ref)
        keep=[a for a in range(len(NAMES)) if a!=index]
        for g,rule in enumerate(DRAW):
            for h,metric in enumerate(METRICS):
                block=arr[:,g,:,:,:,h]
                delta=block[:,:,:,keep]-block[:,:,:,index,None]
                require(delta.shape==(4,4,B,19),'comparison shape')
                dev=np.abs(delta-delta.mean(2,keepdims=True))
                envelope=dev.max((0,1,3))
                radius=np.quantile(envelope,.95,method='higher')
                for i,k,j in product(range(4),range(4),range(19)):
                    values=delta[i,k,:,j]
                    actual=values[0]
                    null=values[1:]
                    threshold=dev[i,k,0,j]-1.e-12
                    tables['contrasts'].append(dict(**header,signal=SIGNAL[i],kind=KINDS[k],high=NAMES[keep[j]],
                         reference=ref,rule=rule,metric=metric,actual=actual,random_mean=null.mean(),
                         gap=actual-null.mean(),sd=null.std(),tail=np.sum(dev[i,k,:,j]>=threshold),
                         joint=np.sum(envelope>=threshold),draws=B,family=304,radius=radius))

def array_save(folder,files,name,value,verify):
    target=folder/(name+'.npy')
    buf=io.BytesIO()
    np.save(buf,value,allow_pickle=False)
    raw=buf.getvalue()
    if not verify and not target.exists():
        with target.open('xb') as f:
            f.write(raw)
        target.chmod(0o400)
    require(hashfile(target)==sha(raw),'array drift '+name)
    files[target.name]=dict(shape=list(value.shape),dtype=str(value.dtype),sha256=sha(raw))


def diagnostics(header,tables,arr,item):
    y=item['y']
    raw=item['raw']
    n=len(y)
    fixed=evaluate(y,raw[:,LOW],raw,np.ones((1,n),bool))[0]
    audit(y,raw,fixed,range(20))
    for j,name in enumerate(NAMES):
        tables['static'].append(dict(**header,arm=name,ap=fixed[j,0],auroc=fixed[j,1],
            mean_normal=item['mu'][j]))
    omitted=np.empty((4,4,n,3,2))
    for i,s in enumerate(SIGNAL):
        mask=item['masks'][i,0,0]
        for g,rule in enumerate(DRAW):
            draws=item['masks'][i,g]
            moved=(draws[1:]!=mask)
            tables['support'].append(dict(**header,signal=s,rule=rule,n=n,positive=int(y.sum()),
                high=int(mask.sum()),positive_high=int(sum(y&mask)),micro_high=int(sum((item['labels']==1)&mask)),
                moved=moved.sum(1).mean(),exchangeable=int(moved.any(0).sum()),
                locked=int(sum(~item['allow'])),witnesses=item['witnesses'],order=item['order']))
        for k,kind in enumerate(KINDS):
            low,high=item['arms'][k]
            values=np.where(mask[:,None],high,low[:,None])
            for j,name in enumerate(NAMES):
                cell=decompose(y,mask,values[:,j])
                require(abs(cell['auc']-arr[i,0,k,0,j,1])<1.e-12,'pair decomposition')
                tables['cells'].append(dict(**header,signal=s,kind=kind,high=name,**cell))
            leave=delete_one(y,values)
            omitted[i,k]=leave
            for row in (0,n//2,n-1):
                take=np.arange(n)!=row
                audit(y[take],values[np.ix_(take,USE)],leave[row],range(3))
            for j,ref in enumerate(REFS):
                for m,metric in enumerate(METRICS):
                    vals=leave[:,0,m]-leave[:,j+1,m]
                    observed=arr[i,0,k,0,USE[0],m]-arr[i,0,k,0,USE[j+1],m]
                    ix=int(np.argmax(np.abs(vals-observed)))
                    tables['influence'].append(dict(**header,signal=s,kind=kind,high='B1',reference=ref,
                       metric=metric,diff=observed,minimum=vals.min(),maximum=vals.max(),row=ix,
                       positive=int(y[ix]),in_high=int(mask[ix]),after_omit=vals[ix],n=n,
                       positive_delta=int(sum(vals>1.e-12)),negative_delta=int(sum(vals< -1.e-12))))
    return omitted


def collect(phase,ds,stamp,folder,workers,verify):
    tables=defaultdict(list)
    files={}
    jobs=[]
    results={}
    CACHE.clear()
    before=time.time()
    cpu=0.
    for cat,item in read(phase,ds,stamp):
        CACHE[cat]=item
        results[cat]=np.full((4,2,4,B,20,2),np.nan)
        for s,g,k in product(range(4),range(2),range(4)):
            jobs.append((cat,s,g,k))
    jobs.sort(key=lambda t:-len(CACHE[t[0]]['y']))
    require(len(CACHE)==dict(KSDD2=1,VisA=12,MVTec=15)[ds],'category mismatch')
    with mp.get_context('fork').Pool(workers) as pool:
        for i,(task,a,t) in enumerate(pool.imap_unordered(worker,jobs,chunksize=1),1):
            cat,s,g,k=task
            require(np.isnan(results[cat][s,g,k]).all(),'task repeated')
            results[cat][s,g,k]=a
            cpu+=t
            if i%32==0:
                print(phase,ds,i,len(jobs),round(time.time()-before,2),round(cpu,2),flush=True)
            require(verify or time.time()<END,'time')
    aggregate=np.zeros((4,2,4,B,20,2))
    for cat,item in CACHE.items():
        header=dict(phase=phase,dataset=ds,category=cat)
        a=results.pop(cat)
        aggregate+=a
        compare(header,a,tables)
        omit=diagnostics(header,tables,a,item)
        for k,value in (('masks',item['masks']),('measures',a),('delete',omit)):
            array_save(folder,files,k+'-'+cat,value,verify)
        print(phase,ds,cat,'checked',item['witnesses'],'routes',len(item['y']),'images',flush=True)
    aggregate/=len(CACHE)
    compare(dict(phase=phase,dataset=ds,category='ALL'),aggregate,tables)
    require(len(tables['contrasts'])==304*8*(len(CACHE)+1) and
            len(tables['quality'])==320*(len(CACHE)+1),'comparison completeness')
    CACHE.clear()
    array_save(folder,files,'measures-ALL',aggregate,verify)
    return tables,files,cpu


def run(workers,verify):
    ctrl=check()
    public=defaultdict(list)
    for phase,ds in SPLITS:
        key=LABEL+suffix(phase,ds)
        tags=parents(phase,ds)
        parents_id=[run_dir(k).name for k in tags]
        scope=dict(stamp=ctrl['stamp'],phase=phase,dataset=ds,
                   inputs={k:ctrl['spec']['inputs'][k] for k in tags})
        start,cpu=time.time(),time.process_time()
        require(verify or start<END,'time')
        folder=run_dir(key) if verify else allocate(key,parents_id,**scope)
        cfg=load(folder/'config.json')
        require(cfg['run']==folder.name and cfg['parents']==parents_id and cfg['scope']==scope
                and cfg['plan']==PLAN and cfg['authorization']==AUTH and cfg['budgets']==GUARD
                and ctrl['sealed']<=cfg['created']<END,'run registration')
        tables,files,child=collect(phase,ds,ctrl['spec']['prior'],folder,workers,verify)
        for k,v in tables.items():
            files[k+'.csv']=checked_csv(folder/(k+'.csv'),v,verify)
            public[k].extend(r for r in v if k!='contrasts' or r['category']=='ALL' or r['high']=='B1')
        config=hashfile(folder/'config.json')
        record=dict(run=folder.name,configuration=config,files=files,scope=scope)
        name=folder/'accepted.json'
        require(all(hashfile(run_dir(k)/'accepted.json')==h for k,h in scope['inputs'].items()),'input drift')
        if not name.exists() and not verify:
            put(name,dict(**record,workers=workers,worker_cpu=child,cpu=time.process_time()-cpu,
                           start=start,sealed=time.time()),pretty=True)
        require(all(load(name)[k]==v for k,v in record.items()),'receipt mismatch')
        public['receipts'].append(dict(phase=phase,dataset=ds,run=folder.name,accepted=hashfile(name),
                                  files=len(files),stamp=ctrl['stamp']))
        print('verified',key,round(time.time()-start,3),flush=True)
    require(ctrl==check(),'source drift')
    for k,rows in public.items():
        print(k,checked_csv(OUT/(k+'.csv'),rows,verify),flush=True)


def preflight():
    tests=unittest.defaultTestLoader.loadTestsFromNames(['test_endpoint','test_fast_pairs'])
    status=unittest.TextTestRunner(verbosity=2).run(tests)
    require(status.wasSuccessful() and not status.skipped and status.testsRun>=5,'failed endpoint tests')
    info=source()
    for phase,ds in SPLITS:
        count=witness=0
        for cat,item in read(phase,ds,info['prior']):
            count+=len(item['y'])
            witness+=item['witnesses']
        print('checked',phase,ds,count,'images',witness,'witnesses')
    require(info==source(),'preflight drift')
    return info,status.testsRun


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=('static','seal','run'))
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--workers',type=int,default=8)
    args=cli.parse_args()
    require(not os.environ.get('CUDA_VISIBLE_DEVICES') and args.workers>0,'CPU only')
    install()
    if args.mode=='run':
        run(args.workers,args.verify)
    else:
        require(not args.verify,'--verify needs run')
        info,n=preflight()
        if args.mode=='seal':
            require(not LOCK.exists() and time.time()<END,'sealed or expired')
            put(LOCK,dict(spec=info,stamp=digest(info),sealed=time.time(),tests=n),pretty=True)
            print('sealed',check()['stamp'],flush=True)
        else:
            print('static',digest(info),flush=True)
