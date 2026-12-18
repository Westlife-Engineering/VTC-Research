"""P15c. Conditional assignment given label counts. No router reads these labels."""
import argparse
from collections import Counter,defaultdict
import itertools
import os
from pathlib import Path
import sys
import time
import numpy as np
from sklearn.metrics import average_precision_score
from common6 import R, PLAN, csv_rows, hashfile, digest, load, put, keyset, require, run_dir
from analysis6 import checked_csv
from verification.archived import install

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'risk_pairs'))
import split_diagnostic as prior
from decomposition import risk_contributions
from sampled_ap import curves
from authority import AUTH, GUARD, END, allocate
p=prior.p
BASE=R/'extension/fixed_composition'
LOCK=BASE/'protocol.json'
OUT=HERE/'results'
NAME='composition-'
DS=prior.DS
AXES=[(k,g) for k in prior.PRE for g in p.GROUP]
LEVELS=(2,3)


def parents(ds):
    return (prior.NAME+ds,*prior.parents(ds))


def form():
    return dict(files={f:hashfile(HERE/f) for f in ['PLAN.md','composition.py']},authorization=AUTH,
                parent=prior.check()['stamp'],inputs={ds:hashfile(run_dir(prior.NAME+ds)/'accepted.json') for ds in DS},
                levels=list(LEVELS),axes=[list(v) for v in AXES],rep=prior.REP,ap_rep=prior.AP_REP,
                ap_terms=['high','low','difference','forward_reverse','nonadditive'])


def moment(mask,classes,x):
    """Return mean and variance of the signed assignment sum."""
    a=np.zeros(x.shape[1])
    var=np.zeros_like(a)
    for k in np.unique(classes):
        i=classes==k
        n=i.sum()
        b=mask[i].sum()
        obs=x[i]
        if k==-1:
            a+=(2.*mask[i]-1.)@obs
        else:
            a+=(2.*b-n)*obs.mean(0)
            if 0<b<n:
                var+=4*b*(1.-b/n)*obs.var(0,ddof=1)
    return a,var


def shuffle(high,group,seed):
    rng=np.random.default_rng(seed)
    masks=np.broadcast_to(high,(prior.REP+1,len(high))).copy()
    for z in sorted(set(group)-{-1}):
        ix=np.flatnonzero(group==z)
        marks=high[ix]
        if marks.all() or not marks.any():
            continue
        masks[1:,ix]=rng.permuted(masks[1:,ix],axis=1)
        require((masks[:,ix].sum(1)==marks.sum()).all(),'changed cell counts')
    require(np.array_equal(masks[0],high) and (masks[:,group==-1]==high[group==-1]).all(),'fixed groups')
    return masks


def test():
    high=np.array([1,1,0,0,1,0,1,1,0,1],bool)
    group=np.array([0,0,0,0,1,1,1,2,-1,-1])
    x=np.random.default_rng(7).normal(size=(10,4))
    perms=[np.array(v) for v in itertools.product([False,True],repeat=10)
           if all(sum(np.array(v)[group==j])==sum(high[group==j]) for j in (0,1,2)) and list(v[-2:])==list(high[-2:])]
    values=(2.*np.stack(perms)-1.)@x
    a,var=moment(high,group,x)
    np.testing.assert_allclose(a,values.mean(0),rtol=0,atol=1.e-13)
    np.testing.assert_allclose(var,values.var(0),rtol=0,atol=1.e-13)
    out=shuffle(high,group,42)
    require(set(map(tuple,out))==set(map(tuple,perms)),'exact support')
    np.testing.assert_allclose(np.diff(risk_contributions(out,x),axis=-1)[...,0],(1.-2.*out)@x,
                               rtol=0,atol=1.e-13)
    print('complete small assignments checked',len(perms))


def check():
    mark=load(LOCK)
    require(mark['spec']==form() and digest(mark['spec'])==mark['stamp'],'composition drift')
    return mark


def compute_ap(y,x,kind,masks,old):
    complete=[]
    for i,seed in enumerate(p.SEEDS):
        def col(name):
            dose,d=prior.OLD[name]
            return x[:,p.ARMS.index(prior.PRE[kind]+p.POS['cdf',dose,d,seed])]
        matrix=np.column_stack([col(n) for n in ('center','static_plus','static_minus')])
        z=curves(y,matrix,masks[:prior.AP_REP+1],average_precision_score)
        h=z['high_plus']-z['high_minus']
        l=z['low_plus']-z['low_minus']
        f=z['forward']-z['reverse']
        require(np.allclose([h[0],l[0]],old[i,0],atol=1.e-12,rtol=0),'P15b sample mismatch')
        complete.append(np.stack([h,l,h-l,f,f-(h-l)],axis=-1))
    return np.stack(complete)


def describe(ds,cat,level,metric,a):
    keys=AXES if metric=='auroc' else [(k,'cdf') for k in prior.PRE]
    if metric=='auroc':
        v=np.concatenate([a,(a[...,0]-a[...,1])[...,None]],axis=-1)
        sides=('high','low','difference')
    else:
        v=a
        sides=('high','low','difference','forward_reverse','nonadditive')
    require(v.shape[1:]==(len(keys),len(sides)),'metric shape')
    center=v.mean(0)
    dev=np.abs(v-center)
    mx=dev.max(axis=(1,2))
    for j,(kind,g) in enumerate(keys):
        for k,side in enumerate(sides):
            col=v[:,j,k]
            actual=col[0]
            draws=col[1:]
            delta=dev[0,j,k]
            yield dict(dataset=ds,category=cat,strata=level,metric=metric,kind=kind,group=g,side=side,
                       actual=actual,random_mean=draws.mean(),gap=actual-draws.mean(),
                       q025=np.quantile(draws,.025),q975=np.quantile(draws,.975),trials=len(draws),
                       tail=np.mean(dev[:,j,k]>=delta-1.e-12),joint_tail=np.mean(mx>=delta-1.e-12),
                       joint_radius=np.quantile(mx,.95,method='higher'),family=len(keys)*len(sides))


def summary(ds,cat,actual,mu,var):
    for j,(kind,g) in enumerate(AXES):
        x,y,z=mu[:,j]
        h=actual[j]
        require(abs(x+(y-x)+(z-y)+(h-z)-h)<1.e-12,'identity')
        yield dict(dataset=ds,category=cat,kind=kind,group=g,observed=h,
                   random=x,binary=y,three=z,binary_add=y-x,micro_add=z-y,
                   excess_binary=h-y,excess_three=h-z,
                   sd_random=np.sqrt(var[0,j]),sd_binary=np.sqrt(var[1,j]),sd_three=np.sqrt(var[2,j]))


def collect(ds,folder,verify):
    q,x,meta=p.data('test',ds,prior.p.check())
    root=run_dir(prior.NAME+ds)
    rec=load(root/'accepted.json')
    require(rec['scope']['stamp']==prior.check()['stamp'],'wrong P15b')
    def original(name):
        require(rec['files'][name]['sha256']==hashfile(root/name),'parent changed')
        return root/name
    prod={r['category']:r for r in csv_rows(original('products.csv'))}
    freq=Counter(i['group_id'] for i in q)
    tables=defaultdict(list)
    files={}
    pool=defaultdict(list)
    exact=[]
    cats=sorted(set(i['category'] for i in q))
    for j,cat in enumerate(cats):
        idx=np.flatnonzero([s['category']==cat for s in q])
        items=[q[i] for i in idx]
        require(keyset(items)==prod[cat]['keyset'],'row keys')
        allow=np.array([freq[r['group_id']]==1 for r in items])
        labels=prior.labels(items)
        high=meta['risk'][idx]>=2.
        def read(tag):
            return np.load(original(tag+'-'+cat+'.npy'),allow_pickle=False)
        x0=read('influence')
        old=read('ap')
        masks=read('masks')
        require(np.array_equal(high,masks[0]) and x0.shape==(len(idx),len(AXES)),'coefficient alignment')
        signed=(2.*high-1.)@x0
        np.testing.assert_allclose(signed,-np.diff(read('auroc')[0],axis=1)[:,0],atol=1.e-12,rtol=0)
        exact_terms=[]
        for level in [1,*LEVELS]:
            classes=np.where(allow,np.minimum(labels,level-1),-1)
            exact_terms.append(moment(high,classes,x0))
            for c in sorted(set(classes)):
                pos=classes==c
                tables['counts'].append(dict(dataset=ds,category=cat,strata=level,cell=c,
                       images=int(pos.sum()),high=int(high[pos].sum()),positive=int((labels[pos]>0).sum()),
                       high_positive=int((high[pos]&(labels[pos]>0)).sum()),micro=int((labels[pos]==1).sum()),
                       high_micro=int((high[pos]&(labels[pos]==1)).sum())))
            if level==1:
                continue
            trial=shuffle(high,classes,[42,15,level,DS.index(ds),j])
            roc=risk_contributions(trial,x0)
            raw=np.stack([compute_ap(labels>0,x[idx],kind,trial,old[i]) for i,kind in enumerate(prior.PRE)])
            for name,a in [('masks',trial),('auroc',roc),('ap',raw)]:
                f=folder/f'{name}-{level}-{cat}.npy'
                files[f.name]=prior.save(f,a,verify)
            for metric,v in [('auroc',roc),('ap',raw.mean(1).transpose(1,0,2))]:
                tables['reference'].extend(describe(ds,cat,level,metric,v))
                pool[level,metric].append(v)
        mu,var=np.stack(exact_terms).transpose(1,0,2)
        tables['components'].extend(summary(ds,cat,signed,mu,var))
        exact.append((signed,mu,var))
    for (level,metric),values in pool.items():
        tables['reference'].extend(describe(ds,'ALL',level,metric,np.mean(values,axis=0)))
    n=len(cats)
    a,mu,var=zip(*exact,strict=True)
    tables['components'].extend(summary(ds,'ALL',np.mean(a,0),np.mean(mu,0),np.sum(var,0)/n**2))
    require(len(tables['components'])==12*(n+1) and len(tables['reference'])==102*(n+1),'inventory')
    return tables,files


def run(verify):
    ctrl=check()
    all_rows=defaultdict(list)

    for ds in DS:
        src=[run_dir(n).name for n in parents(ds)]
        tag=NAME+ds
        spec=dict(stamp=ctrl['stamp'],dataset=ds,receipts=ctrl['spec']['inputs'][ds])
        start,cpu=time.time(),time.process_time()
        if not verify:
            require(start<END,'execution target elapsed')
        folder=run_dir(tag) if verify else allocate(tag,src,**spec)
        cfg=load(folder/'config.json')
        require(cfg['scope']==spec and cfg['run']==folder.name and cfg['parents']==src and
                cfg['plan']==PLAN and cfg['authorization']==AUTH and cfg['budgets']==GUARD and
                ctrl['sealed']<=cfg['created']<END,'registration')
        tables,files=collect(ds,folder,verify)
        for name,data in tables.items():
            files[name+'.csv']=checked_csv(folder/(name+'.csv'),data,verify)
            all_rows[name].extend(data)
        meta=dict(files=files,scope=spec,configuration=hashfile(folder/'config.json'),run=folder.name)
        require(hashfile(run_dir(prior.NAME+ds)/'accepted.json')==spec['receipts'],'changed input')
        dest=folder/'accepted.json'
        if not dest.exists() and not verify:
            put(dest,dict(**meta,start=start,sealed=time.time(),cpu_seconds=time.process_time()-cpu),pretty=True)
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
    args=ap.parse_args()
    require(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
    install()
    if args.mode=='seal':
        require(not LOCK.exists() and time.time()<END,'already sealed or expired')
        spec=form()
        test()
        require(form()==spec,'drift')
        put(LOCK,dict(spec=spec,stamp=digest(spec),sealed=time.time()),pretty=True)
        print('sealed',check()['stamp'])
    else:
        run(args.verify)
