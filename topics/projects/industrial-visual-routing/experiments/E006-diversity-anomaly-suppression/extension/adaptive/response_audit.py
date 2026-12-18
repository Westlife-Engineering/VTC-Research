"""Provenance, external map check and response-shift estimates for development-only selectors."""
import argparse
import os
from pathlib import Path
import time

import numpy as np

from analysis6 import checked_csv
from common6 import (DS, cohort, digest, hashfile, keyset, load, put, require, run_dir, verify_entry)
from contract6 import read_row, unpack
from normal_support import AR, HERE_A, MAP_ORDER, reference, stable_array
from response_plan import TAG, ARMS, FLEET, LOCK, check, install, jobs

OUT=HERE_A/'results'


def refs(ds,cat):
    return cohort(ds,'cal')[0][cat]


def response_path(ds,cat):
    return run_dir(TAG)/'slices'/f'{ds}-{cat}.npy'


def responses(ds,cat):
    seal=load(run_dir(TAG)/'accepted.json')
    row=seal['products'][f'{ds}/{cat}']
    where=response_path(ds,cat)
    require(seal['arms']==list(ARMS) and row['sha256']==hashfile(where)
            and row['keys']==keyset(refs(ds,cat)) and seal['stamp']==load(LOCK)['stamp'],'response identity')
    x=np.load(where,allow_pickle=False)
    require(x.shape==(len(refs(ds,cat)),len(ARMS)) and x.dtype==np.float64 and
            np.isfinite(x).all(),'response matrix')
    return x


def check_item(row,job,i,normal,bank):
    images=refs(job['dataset'],job['category'])
    s=images[i]
    remaining=images[:i]+images[i+1:]
    require(row['excluded']==i and row['template']==remaining[0]['id'] and
            row['membership']==keyset(remaining) and row['image']==s['sha256'] and
            all(row[k]==s[k] for k in ('id','group_id','category','source','split')) and
            row['fingerprint']==digest(job) and row['experiment']==job['experiment'] and
            row['library']==job['bank'] and row['run']==job['run'] and row['end']>row['start'] and
            set(row['outputs'])==set(ARMS) and set(row['maps'])==set(MAP_ORDER),'reference mismatch')
    require(bank['order'][i]['id']==s['id'] and all(row['mapping'][f]==bank['order'][i][f]
            for f in ('input_hash','visual_hash','position_hash')),'held-out image mismatch')
    equal={}
    for a,r in row['outputs'].items():
        verify_entry(r,192)
        output=(r['s'],r['yes'],r['no'],r['position_hash'],r['generated_ids'])
        require(equal.setdefault(tuple(r['selected']),output)==output,'entry mismatch')
    wanted={a:digest(row['outputs'][a]) for a in ARMS} if i==0 else {}
    require(wanted==row['repeats'],'missing or divergent repeats')
    maps=np.stack([unpack(row['maps'][k]) for k in MAP_ORDER])
    errors=np.abs(maps-normal[i])
    require(float(errors.max())<=1e-4,'CPU/GPU reference map drift')
    return np.array([row['outputs'][a]['s'] for a in ARMS]), errors.max(axis=1),len(equal)


def audit(verify):
    from contract6 import bank_source
    parent=install()
    stamp=check(parent)
    folder=run_dir(TAG)
    tasks=jobs(folder,parent)
    require(load(folder/'jobs.json')==tasks,'reference assignments changed')
    idx={}
    vectors={}
    diagnostics={}
    banks={}
    max_mem=max_reserved=repeats=0
    start,stop=float('inf'),0
    for k,job in tasks.items():
        ds,cat=job['dataset'],job['category']
        sub=ds+'/'+cat
        if sub not in vectors:
            normal=reference(ds,cat)
            banks[sub]=load(bank_source(ds,cat,parent)[0]/'bank.json')
            vectors[sub]=np.full((len(normal),len(ARMS)),np.nan,dtype=np.float64)
            diagnostics[sub]=[]
        done=load(FLEET.DONE/k)
        attempt=Path(done['attempt'])
        record=load(attempt/'done.json')
        task=load(attempt/'task.json')
        require(record['experiment']==stamp and done['job']==task['job']==job and
                task['fingerprint']==done['fingerprint']==record['fingerprint']==digest(job) and
                task['key']==record['key']==k and attempt.parent==folder/'jobs'/k[:-5] and
                task['uuid']==record['uuid'] and task['physical']==record['physical'] and
                hashfile(attempt/'done.json')==done['sha256'] and record['start']>=done['created'] and
                record['images']==len(record['rows'])==job['stop']-job['start'],'shard mismatch')
        start=min(start,record['start'])
        stop=max(stop,record['end'])
        max_mem=max(max_mem,record['peak_allocated'])
        max_reserved=max(max_reserved,record['peak_reserved'])
        for j,r in enumerate(record['rows']):
            i=j+job['start']
            key=sub+f'/{i}'
            require(key not in idx and Path(r['path']).parent.parent==attempt.parent and
                    Path(r['path']).name==f'{j:04d}.json.gz','duplicate or misplaced normal query')
            idx[key]=r
            row=read_row(r)
            orig=load(Path(r['path']).parent/'task.json')
            require(row['uuid']==orig['uuid'] and row['physical']==orig['physical'],'source GPU')
            scores,errors,count=check_item(row,job,i,normal,banks[sub])
            repeats+=len(row['repeats'])
            vectors[sub][i]=scores
            diagnostics[sub].append([*errors,count])
    require(len(idx)==876 and repeats==616 and len(vectors)==28,'normal reference count')
    summary=[]
    checks=[]
    products={}
    for sub,values in vectors.items():
        ds,cat=sub.split('/')
        q=refs(ds,cat)
        require(np.isfinite(values).all(),'unfilled normal entry')
        path=response_path(ds,cat)
        signature=stable_array(path,values,verify)
        products[sub]=dict(keys=keyset(q),sha256=signature,library=banks[sub]['sha256'],
                           map_receipt=hashfile(AR/'library'/f'{ds}-{cat}'/'accepted.json'))
        stats=np.asarray(diagnostics[sub])
        checks.append(dict(dataset=ds,category=cat,references=len(q),min_distinct=int(stats[:,-1].min()),
                           max_distinct=int(stats[:,-1].max()),repeated=len(ARMS),
                           **{'max_abs_'+k:float(stats[:,i].max()) for i,k in enumerate(MAP_ORDER)}))
        means=values.mean(axis=0)
        lo,hi=means.argmin(),means.argmax()
        for j,a in enumerate(ARMS):
            v=values[:,j]
            summary.append(dict(dataset=ds,category=cat,arm=a,n=len(q),mean=means[j],std=v.std(),
                         median=np.median(v),q95=np.quantile(v,.95),min=v.min(),max=v.max(),
                         mean_minus_AP192=means[j]-means[ARMS.index('AP192')],
                         min_arm=ARMS[lo],max_arm=ARMS[hi],spread=means[hi]-means[lo]))
    for f,items in (('reference_checks',checks),('reference_scores',summary)):
        checked_csv(OUT/(f+'.csv'),items,verify)
    if not verify and not (folder/'index.json').is_file():
        put(folder/'index.json',idx)
    require(load(folder/'index.json')==idx,'reference index mismatch')
    result=dict(stamp=stamp,run=folder.name,phase='normal_loo',jobs=len(tasks),images=len(idx),
                scored=len(ARMS)*len(idx),repeats=repeats,index_sha256=hashfile(folder/'index.json'),
                products=products,arms=list(ARMS),start=start,end=stop,peak_allocated=max_mem,
                peak_reserved=max_reserved,checker=hashfile(__file__))
    target=folder/'accepted.json'
    if not target.exists() and not verify:
        put(target,dict(**result,sealed=time.time()))
    require(result=={k:v for k,v in load(target).items() if k!='sealed'},'response audit mismatch')
    print('accepted',folder.name,len(idx),len(ARMS)*len(idx),repeats,hashfile(target))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    audit(parser.parse_args().verify)
