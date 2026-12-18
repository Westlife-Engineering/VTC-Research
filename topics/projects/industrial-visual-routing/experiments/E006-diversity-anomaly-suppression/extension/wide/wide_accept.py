"""Reconcile raw query records, controls, selected-set aliases, and the optional score matrix."""
import argparse
from pathlib import Path
import time

import numpy as np
from common6 import (digest, hashfile, keyset, load, put, require, run_dir, verify_entry)
from contract6 import read_row
from history6 import Archive
from stage6 import read_index
import wide_plan as w
from stages import array_file, load_scores, read_index as factor_index, immutable


def bound(phase,stamp):
    folder=run_dir(w.tag(phase))
    data=load(folder/'accepted.json')
    order=w.cohort(w.DS,phase)[1]
    require(data['experiment']==stamp and data['order']==keyset(order)
            and data['arms']==list(w.specification()) and data['run']==folder.name
            and data['config']==hashfile(folder/'config.json') and data['index']==hashfile(folder/'index.json')
            and data['scores']==hashfile(folder/'scores.npy') and data['protocol']==hashfile(w.LOCK),
            'score receipts')
    x=np.load(folder/'scores.npy',allow_pickle=False)
    refs=load(folder/'index.json')
    require(set(refs)=={s['id'] for s in order} and x.shape==(len(order),len(data['arms']))
         and x.dtype==np.float64 and np.isfinite(x).all(),'incomplete wide sweep')
    return order,x,refs


def check_row(s,ref,job,prior,record,challenge,historical,arms,stamp):
    item=read_row(ref)
    baseline=read_row(prior)
    old=read_row(record)
    require(item['parent_row']==prior['sha']==old['parent_row'] and item['extended_row']==record['sha']
            and item['run']==job['run'] and item['fingerprint']==digest(job)
            and item['experiment']==stamp and item['phase']==job['phase'] and item['start']<item['end']
            and item['mapping']==old['mapping']==baseline['mapping']==historical['mapping']
            and item['bank']==old['bank']==historical['bank']
            and item['library']==old['library']==baseline['library']
            and item['image']==s['sha256']==old['image']==baseline['image']
            and all(item[k]==s[k]==old[k]==baseline[k] for k in ('id','source','category','split','group_id')),
            'input or bank mismatch')
    latest=read_row(challenge)
    require(latest['parent_row']==prior['sha'] and latest['image']==item['image']
          and latest['mapping']==item['mapping'] and latest['library']==item['library'],'challenge rows')
    others={**historical['arms'],**baseline['outputs'],**old['outputs'],**latest['outputs']}
    require(len(others)==229,'missing archived calls')
    info=item['diagnostics']
    require(info['top1024']==old['features']['top1024'] and len(info['indices'])==len(info['distances'])==64
            and info['anchor_orders']==digest({a:others[a]['selection_order'] for a in w.ANCHOR})
            and set(arms)==set(item['outputs'])==set(info['fallback'])==set(item['timings']['by_arm']),
            'selection regression')
    sig={}
    shared=0
    for a,y in {**others,**item['outputs']}.items():
        k=tuple(y['selected'])
        if a in arms:
            verify_entry(y,192)
            shared+=int(k in sig)
        v=[y[key] for key in ('s','yes','no','position_hash','generated_ids')]
        require(sig.setdefault(k,v)==v,'equal input produced different result')
    pilot=w.cohort(w.DS,'smoke')[1]
    expected={a:digest(item['outputs'][a]) for a in arms} if s['id'] in (pilot[0]['id'],pilot[8]['id']) else {}
    require(item['repeats']==expected,'reverse consistency')
    return [item['outputs'][a]['s'] for a in arms],len(expected),shared


def accept(phase,stamp,base,verify=False):
    require(w.check()==stamp,'wrong version')
    start=time.time()
    folder=run_dir(w.tag(phase))
    arms=w.specification()
    scope=load(folder/'config.json')
    jobs=w.tasks(phase,folder,stamp)
    require(jobs==load(folder/'jobs.json') and load(w.LOCK)['sealed']<scope['created']
        and scope['scope']['inputs']==w.gates(phase) and scope['scope']['protocol']==hashfile(w.LOCK)
        and all(load(run_dir(k)/'config.json')['created']<scope['created'] for k in w.dependencies(phase)),
        'wrong stage')
    primary=factor_index('dev',w.DS,w.main_check())
    import confirm
    challenge=confirm.index('dev',w.DS,confirm.check())
    initial=read_index('dev',base)
    old=Archive(validate=True)
    values={}
    index={}
    repeated=shared=peak=reserve=0
    for key,spec in jobs.items():
        event=load(w.fleet.DONE/key)
        attempt=Path(event['attempt'])
        result=load(attempt/'done.json')
        task=load(attempt/'task.json')
        rows=w.check_job(spec,key,stamp)
        require(event['job']==task['job']==spec and task['key']==result['key']==key
                and digest(spec)==task['fingerprint']==event['fingerprint']==result['fingerprint']
                and hashfile(attempt/'done.json')==event['sha256'] and attempt.parent==folder/'jobs'/key[:-5]
                and result['keys']==keyset(rows) and result['physical']==task['physical']
                and result['uuid']==task['uuid'] and event['created']<=result['start']<result['end']
                and result['images']==len(result['rows'])==len(rows) and result['phase']==phase
                and result['dataset']==w.DS and result['run']==folder.name and result['experiment']==stamp,
                'incomplete shard')
        peak=max(peak,result['peak_allocated'])
        reserve=max(reserve,result['peak_reserved'])
        for j,(s,row) in enumerate(zip(rows,result['rows'],strict=True)):
            i=s['id']
            file=Path(row['path'])
            at=load(file.parent/'task.json')
            require(row['id']==i and i not in index and file.parent.parent==attempt.parent
                 and file.name==f'{j:04d}.json.gz' and at['job']==spec and read_row(row)['uuid']==at['uuid']
                 and read_row(row)['physical']==at['physical'],'misassigned wide record')
            v,n,l=check_row(s,row,spec,initial[i],primary[i],challenge[i],old.get(s),arms,stamp)
            values[i]=v
            index[i]=row
            repeated+=n
            shared+=l
    fresh=len(values)
    require(repeated==(len(arms)*2 if phase=='smoke' else 0),'unexpected replay count')
    if phase=='dev':
        pilot,y,subset=bound('smoke',stamp)
        require(not set(index)&set(subset) and len(pilot)==16 and fresh==615,'pilot images overlap')
        values.update({s['id']:v for s,v in zip(pilot,y,strict=True)})
        index.update(subset)
    q=w.cohort(w.DS,phase)[1]
    require(len(index)==len(q) and set(index)=={s['id'] for s in q} and w.check()==stamp,'identifiers')
    x=np.array([values[s['id']] for s in q],dtype=np.float64)
    require(x.shape==(len(q),len(arms)) and np.isfinite(x).all(),'invalid scores')
    if verify:
        require((folder/'accepted.json').exists() and (folder/'index.json').exists(),'not yet signed')
    info=dict(run=folder.name,phase=phase,experiment=stamp,arms=list(arms),protocol=hashfile(w.LOCK),
              order=keyset(q),images=len(q),new=fresh,forwards=fresh*len(arms),reversed=repeated,
              same_set=shared,peak_allocated=peak,peak_reserved=reserve,
              index=immutable(folder/'index.json',index),scores=array_file(folder/'scores.npy',x,verify),
              config=hashfile(folder/'config.json'),shards=hashfile(folder/'jobs.json'))
    if not verify and not (folder/'accepted.json').exists():
        put(folder/'accepted.json',info)
    require(load(folder/'accepted.json')==info,'verification failed')
    bound(phase,stamp)
    print('wide accepted',phase,fresh,len(arms),repeated,shared,time.time()-start,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=('smoke','dev'))
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    root=w.install()
    accept(args.phase,w.check(),root,args.verify)
