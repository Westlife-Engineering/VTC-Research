"""Sharded queue, immutable acceptance and per-product calibration for the extension."""
import argparse
from functools import lru_cache
import io
import math
from pathlib import Path
import time

import numpy as np

from common6 import (ALL, DS, R, allocate, cohort, digest, encode, hashfile, keyset, load,
                     publish, put, require, run_dir, sha, verify_entry)
from contract6 import (bank_source, items_for, read_row, unpack, worklist)
from dispatch import fleet
from stage6 import load_scores as parent_scores, read_index as parent_index
from statistics6 import calibrate, read_calibration, write_calibration
from freeze import LOCK, check, install, original, tag, PHASES
from design import ADDED, COMBINED, BASE, SHARED, NEW


def ready(parent):
    return (R/'control'/(parent+'-id')).is_file() and (run_dir(parent)/'accepted.json').is_file()


def dependencies(phase,ds):
    dep=['synthesis',original(phase,ds),'banks']
    if phase!='smoke':
        dep.append(tag('smoke','KSDD2'))
    if phase in ('cal','test'):
        dep.append(tag('dev','KSDD2'))
    if phase=='test':
        dep.append(tag('cal',ds))
    return dep


def gates(phase,ds):
    files={str(run_dir(p)/'accepted.json'):hashfile(run_dir(p)/'accepted.json')
           for p in dependencies(phase,ds)}
    if phase=='test':
        cal=run_dir(tag('cal',ds))
        receipt=load(cal/'accepted.json')
        path=cal/'cuts.json'
        require(receipt['thresholds']==len(cohort(ds,'cal')[0])*len(COMBINED)
                and hashfile(path)==receipt['cuts_sha256'] and not path.stat().st_mode & 0o222,
                'test requires all sealed old and new cutoffs')
        files[str(path)]=receipt['cuts_sha256']
    return files


def check_job(job,stamp):
    phase,ds=job['phase'],job['dataset']
    folder=run_dir(tag(phase,ds))
    require((phase,ds) in PHASES and job['experiment']==stamp and job['mode']=='quality'
            and job['run']==folder.name and job['folder']==str(folder)
            and job['gates']==gates(phase,ds) and job['config']==hashfile(folder/'config.json'),
            'wrong job or dependency')
    require(load(folder/'config.json')['scope']['experiment']==stamp,'different protocol')
    return items_for(job)


def tasks(phase,ds,folder,stamp,bound):
    priority=PHASES.index((phase,ds))
    parts=worklist(ds,phase,'quality')
    chunk={'smoke':2,'dev':10,'cal':16,'test':12}[phase]
    for category,items in parts.items():
        n=math.ceil(len(items)/chunk)
        if phase in ('dev','cal','test'):
            n=math.ceil(n/8)*8 if n>=8 else n
        for i in range(n):
            start,stop=len(items)*i//n,len(items)*(i+1)//n
            require(0<stop-start<=chunk,'bad shard')
            key=f'{priority:02}-{tag(phase,ds)}-{category}-{i:04d}.json'
            yield key,dict(run=folder.name,folder=str(folder),config=hashfile(folder/'config.json'),
                experiment=stamp,mode='quality',phase=phase,dataset=ds,category=category,
                start=start,stop=stop,keyset=keyset(items[start:stop]),gates=bound)


def immutable(path,data):
    if not path.exists():
        put(path,data)
    require(encode(load(path))==encode(data),'immutable drift '+str(path))
    return hashfile(path)


def submit(phase,ds,stamp):
    require(stamp==check(),'changed extension')
    parents=dependencies(phase,ds)
    require(all(ready(p) for p in parents),'premature queue')
    bound=gates(phase,ds)
    folder=allocate(tag(phase,ds),[run_dir(p).name for p in parents],archive=BASE,
                    experiment=stamp,phase=phase,dataset=ds,dependencies=bound,
                    freeze_sha256=hashfile(LOCK),implementation='extension/pipeline.py')
    plan=dict(tasks(phase,ds,folder,stamp,bound))
    immutable(folder/'jobs.json',plan)
    for name,job in plan.items():
        fleet.enqueue(name,job)
    print('submitted',tag(phase,ds),len(plan),folder.name,time.time(),flush=True)
    return plan


def array_file(path,values,verify=False):
    fp=io.BytesIO()
    np.save(fp,values,allow_pickle=False)
    raw=fp.getvalue()
    if not path.exists() and not verify:
        buf=path.with_name(path.name+'.'+str(time.time_ns())+'.tmp')
        buf.write_bytes(raw)
        buf.chmod(0o400)
        publish(buf,path)
    require(hashfile(path)==sha(raw),'matrix mismatch')
    return sha(raw)


def load_scores(phase,ds,stamp):
    path=run_dir(tag(phase,ds))
    data=load(path/'accepted.json')
    q=cohort(ds,phase)[1]
    grid=path/'scores.npy'
    require(data['experiment']==stamp and data['order']==keyset(q)
            and data['scores_sha256']==hashfile(grid) and tuple(data['arms'])==COMBINED,'wrong matrix')
    scores=np.load(grid,allow_pickle=False)
    require(scores.shape==(len(q),len(COMBINED)) and scores.dtype==np.float64
            and np.isfinite(scores).all(),'incomplete matrix')
    return q,scores


def read_index(phase,ds,stamp):
    path=run_dir(tag(phase,ds))
    data=load(path/'accepted.json')
    require(data['experiment']==stamp and data['index_sha256']==hashfile(path/'index.json'),
            'wrong source matrix')
    return load(path/'index.json')


def validated_jobs(phase,ds,stamp):
    folder=run_dir(tag(phase,ds))
    plan=dict(tasks(phase,ds,folder,stamp,gates(phase,ds)))
    require(plan==load(folder/'jobs.json'),'different job list')
    for key,job in plan.items():
        rec=load(fleet.DONE/key)
        dest=Path(rec['attempt'])
        done=load(dest/'done.json')
        task=load(dest/'task.json')
        require(job==rec['job']==task['job'] and digest(job)==rec['fingerprint']==done['fingerprint']
                ==task['fingerprint'] and rec['sha256']==hashfile(dest/'done.json')
                and dest.parent==folder/'jobs'/key[:-5] and done['experiment']==stamp
                and done['key']==key and done['run']==folder.name and done['keys']==job['keyset']
                and done['physical']==task['physical'] and done['uuid']==task['uuid']
                and done['start']>=rec['created'] and done['end']>done['start'],'shard seal')
        yield key,job,rec,done


def reconcile(row,s,receipt,prior,history,bank,job):
    require(row['experiment']==job['experiment'] and row['run']==job['run']
            and row['image']==s['sha256'] and row['fingerprint']==digest(job)
            and row['phase']==job['phase'] and row['parent_row']==receipt['sha']
            and row['parent_run']==prior['run'] and row['mapping']==prior['mapping']==history['mapping']
            and row['bank']==history['bank'] and row['library']==bank==prior['library']
            and all(row[k]==s[k] for k in ('source','category','id','group_id','split'))
            and row['end']>row['start'],'original identity drift')
    old={**history['arms'],**prior['outputs']}
    require(row['anchor_order_hash']==digest({a:old[a]['selection_order'] for a in SHARED}),
            'anchor order mismatch')
    require(set(row['outputs'])==set(row['diagnostics'])==set(row['timings']['by_arm'])==set(ADDED),
            'missing configuration')
    for field in ('ref16','residual10'):
        unpack(row['features'][field])
    equiv={}
    fields=('s','yes','no','position_hash','generated_ids')
    for a,item in (old | row['outputs']).items():
        if a in row['outputs']:
            verify_entry(item,192)
        ids=tuple(item['selected'])
        vec=[item[k] for k in fields]
        require(equiv.setdefault(ids,vec)==vec,'identical entries produced different readouts')
    for a,spec in NEW.items():
        if spec['c']=='rank':
            m=row['diagnostics'][a]
            require(abs(m['sum_candidates_c']-m['sum_candidates_c0'])<=1e-8 and
                    m['max_step_candidate_mass_error']<=1e-9,'coverage mass drift')
    repeated=0
    if job['phase']=='smoke':
        pilot=cohort('KSDD2','smoke')[1]
        if s['id'] in (pilot[0]['id'],pilot[8]['id']):
            require(set(row['repeats'])==set(ADDED),'missing reversed repeat')
            repeated=len(ADDED)
    require(len(row['repeats'])==repeated,'unplanned forwards')
    require(all(digest(row['outputs'][a])==r for a,r in row['repeats'].items()),
            'reversed repeat digest drift')
    return [row['outputs'][a]['s'] for a in ADDED],repeated,len(old)+len(ADDED)-len(equiv)


def accept(phase,ds,stamp,verify=False):
    from history6 import Archive
    require(check()==stamp,'configuration before verification')
    folder=run_dir(tag(phase,ds))
    archive=Archive(validate=True)
    base=load(LOCK)['spec']['parent_stamp']
    q,prior_scores=parent_scores(original(phase,ds),base)
    prior=parent_index(original(phase,ds),base)
    index,values={},{}
    start,stop,first=float('inf'),0,float('inf')
    repeats=aliases=jobs=total=peak=reserved=0
    for key,job,rec,done in validated_jobs(phase,ds,stamp):
        group=check_job(job,stamp)
        lib=load(bank_source(ds,job['category'],base)[0]/'bank.json')['sha256']
        require(len(done['rows'])==len(group)==done['images'] and lib==done['bank'],'coverage')
        start,stop,first=min(start,done['start']), max(stop,done['end']),min(first,rec['created'])
        peak=max(peak,done['peak_allocated'])
        reserved=max(reserved,done['peak_reserved'])
        jobs+=1
        for i,(s,r) in enumerate(zip(group,done['rows'],strict=True)):
            k=s['id']
            require(k==r['id'] and k not in index,'repeated or misordered sample')
            row=read_row(r)
            require(row['physical']==load(Path(r['path']).parent/'task.json')['physical']
                    and row['uuid']==load(Path(r['path']).parent/'task.json')['uuid']
                    and Path(r['path']).parent.parent==Path(rec['attempt']).parent
                    and Path(r['path']).name==f'{i:04d}.json.gz','source job binding')
            vals,extra,equal=reconcile(row,s,prior[k],read_row(prior[k]),archive.get(s),lib,job)
            values[k]=vals
            index[k]=r
            repeats+=extra
            aliases+=equal
            total+=1
        if jobs%25==0:
            print('verified',ds,phase,jobs,total,time.time(),flush=True)
    if phase=='dev':
        pilot=read_index('smoke',ds,stamp)
        pilot_q,pilot_scores=load_scores('smoke',ds,stamp)
        require(not set(index)&set(pilot) and len(pilot)==16,'duplicate pilot')
        index.update(pilot)
        for s,sc in zip(pilot_q,pilot_scores,strict=True):
            values[s['id']]=sc[len(ALL):].tolist()
    require(len(index)==len(q) and set(index)==set(values)=={s['id'] for s in q},'missing cases')
    if phase=='cal':
        for i,s in enumerate(q):
            probe=load(R/'extension'/'support'/str(i%8)/f'{ds}-{i:05d}.json')
            row=read_row(index[s['id']])
            require(probe['id']==s['id'] and probe['original']==row['parent_row']
                    and probe['bank']==row['library'] and probe['top1024']==row['features']['top1024']
                    and probe['reference16']==row['features']['ref16'],'calibration feature drift')
    scores=np.column_stack((prior_scores,np.asarray([values[s['id']] for s in q],dtype=np.float64)))
    require(scores.shape==(len(q),len(COMBINED)) and np.isfinite(scores).all(),'incomplete scores')
    if verify:
        require((folder/'index.json').is_file() and (folder/'accepted.json').is_file(),'unsealed')
    result=dict(experiment=stamp,run=folder.name,dataset=ds,phase=phase,jobs=jobs,
        parent=run_dir(original(phase,ds)).name,order=keyset(q),arms=list(COMBINED),
        index_sha256=immutable(folder/'index.json',index),scores_sha256=array_file(folder/'scores.npy',scores,verify),
        start=start,end=stop,first_job_created=first,images=len(q),images_new=total,
        extra_forwards=repeats,scored_new=total*len(ADDED),equal_entries=aliases,
        peak_allocated=peak,peak_reserved=reserved,jobs_sha256=hashfile(folder/'jobs.json'))
    if phase=='cal':
        calibration=calibrate(ds,q,scores,arm_ids=COMBINED)
        old=read_calibration(run_dir(original(phase,ds))/'cuts.json')
        require(all(calibration.cuts[k][a]==cut for k,group in old.cuts.items()
                    for a,cut in group.items()),'old thresholds changed')
        path=folder/'cuts.json'
        if not path.exists() and not verify:
            write_calibration(path,calibration)
            path.chmod(0o400)
        require(read_calibration(path)==calibration and not path.stat().st_mode & 0o222,'cuts')
        result.update(cuts_sha256=hashfile(path),calibration_sha256=calibration.digest,
                      cal_input_sha256=calibration.input_sha256,thresholds=len(calibration.rows))
    if phase=='test':
        previous=load(run_dir(tag('cal',ds))/'accepted.json')
        require(first>=previous['sealed'],'test queue predates calibration')
        result.update(calibration_sha256=previous['calibration_sha256'],sealed_before_jobs=first-previous['sealed'])
    require(stamp==check(),'configuration during acceptance')
    if (folder/'accepted.json').exists():
        result['sealed']=load(folder/'accepted.json')['sealed']
    else:
        result['sealed']=time.time()
    immutable(folder/'accepted.json',result)
    print('accepted',ds,phase,len(q),total,aliases,repeats,result['sealed'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('phase')
    ap.add_argument('ds',choices=DS)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    install()
    accept(args.phase,args.ds,check(),args.verify)
