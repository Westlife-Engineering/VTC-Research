"""E006 stage construction and acceptance. Run on CPU with CUDA disabled."""
from __future__ import annotations

from collections import defaultdict
import io
import math
from pathlib import Path
import time
import uuid

import numpy as np

import evaluate as legacy
import industrial6
from common6 import (ALL, DIRECT, DS, EXTERNAL, HERE, HISTORY, R, SELECTORS, allocate, cohort,
                     digest, encode, hashfile, keyset, load, previous, publish, put, require,
                     run_dir, sha, verify_entry)
from contract6 import (LOCK, QWEN_NEW, bank_source, check, check_job, elected, gated, items_for,
                       job_key, read_row, unpack, unpack_edges, worklist)
from fleet6 import DONE, enqueue
from history6 import Archive, tag_for
from statistics6 import ARM_IDS, calibrate, read_calibration, write_calibration

# Per product, jobs are contiguous balanced slices in the immutable E005 ordering.
ORDER = {'banks':0, 'replay-smoke-KSDD2':1, 'smoke':2, 'dev':20,
         **{'replay-cal-'+ds:23+j for j,ds in enumerate(DS)},
         **{'cal-'+ds:30+j*2 for j,ds in enumerate(DS)},
         **{'replay-test-'+ds:27+j for j,ds in enumerate(DS)},
         **{'test-'+ds:40+j for j,ds in enumerate(DS)}}
BANK_PRIORITY = {'KSDD2':0,'VisA':10,'MVTec':12}


def stages():
    yield 'banks', 'bank', 'bank', ('KSDD2','VisA','MVTec'), 32
    yield 'replay-smoke-KSDD2', 'replay', 'smoke', ('KSDD2',), 4
    yield 'smoke', 'quality', 'smoke', ('KSDD2',), 2
    yield 'dev', 'quality', 'dev', ('KSDD2',), 20
    for phase in ('cal','test'):
        for ds in DS:
            yield f'replay-{phase}-{ds}', 'replay', phase, (ds,), 2
            yield f'{phase}-{ds}', 'quality', phase, (ds,), 24 if phase=='cal' else 16


def layout(stage):
    tag,mode,phase,datasets,chunk=stage
    seen=set()
    for ds in datasets:
        priority=BANK_PRIORITY[ds] if mode=='bank' else ORDER[tag]
        for cat,rows in worklist(ds,phase,mode).items():
            n=math.ceil(len(rows)/chunk)
            for part in range(n):
                key=job_key(priority,tag,cat,part)
                start,stop=len(rows)*part//n,len(rows)*(part+1)//n
                require(key not in seen and 0<stop-start<=chunk,'shard plan')
                seen.add(key)
                yield key,dict(mode=mode,phase=phase,dataset=ds,category=cat,start=start,stop=stop,
                               keyset=keyset(rows[start:stop]))


def dependencies(stage):
    tag,mode,phase,datasets,_=stage
    ds=datasets[0]
    parents=['history','inputs']
    if phase=='smoke':
        # The first product can enter smoke while the other 27 libraries are built.
        parents.append('banks')
    elif phase=='dev':
        parents+=['smoke','replay-smoke-KSDD2']
    elif phase in ('cal','test'):
        parents+=['dev','banks','smoke']
        if phase=='test':
            parents+=['cal-'+ds,'inputs-test-'+ds]
    if mode=='quality':
        parents += [industrial6.tag(ds,phase)]
        if phase!='dev':
            parents += ['replay-'+phase+'-'+ds]
    return parents


def ready(tag):
    return (R/'control'/(tag+'-id')).exists() and (run_dir(tag)/'accepted.json').exists()


def gates_for(stage,stamp):
    paths=[]
    parents=dependencies(stage)
    for parent in parents:
        if parent=='banks' and stage[2]=='smoke':
            key=job_key(0,'banks','surface')
            if not (DONE/key).exists():
                return None
            folder,_=bank_source('KSDD2','surface',stamp)
            paths.extend([DONE/key,folder/'bank.json'])
        elif ready(parent):
            paths.append(run_dir(parent)/'accepted.json')
        else:
            return None
    if stage[2]=='test':
        paths.append(run_dir('cal-'+stage[3][0])/'cuts.json')
    return paths


def immutable(path,data,pretty=False):
    if not path.is_file():
        put(path,data,pretty=pretty)
    else:
        require(encode(load(path))==encode(data),f'previous output does not match {path}')
    return hashfile(path)


def submit(stage,stamp,runtime):
    tag,mode,phase,datasets,chunk=stage
    gates=gates_for(stage,stamp)
    require(gates is not None and check()==stamp, 'missing prerequisite')
    parents=[run_dir(p).name for p in dependencies(stage)]
    raw=dict(layout(stage))
    gate_hashes=gated(gates)
    folder=allocate(tag,parents,stamp=stamp,mode=mode,phase=phase,datasets=datasets,
                    chunk=chunk,shards=len(raw),partition=digest(raw),gates=gate_hashes)
    tasks={k:dict(**v,tag=tag,run=folder.name,folder=str(folder),stamp=stamp,gates=gate_hashes)
           for k,v in raw.items()}
    first=next(iter(tasks.values()))
    check_job(first,stamp)
    manifest=immutable(folder/'jobs.json',tasks)
    if not (folder/'submitted.json').exists():
        for key,job in sorted(tasks.items()):
            enqueue(key,job)
        put(folder/'submitted.json',dict(stamp=stamp,run=folder.name,sha256=manifest,at=time.time(),
                                         runtime=runtime))
    return tasks


def read_jobs(tag,stamp):
    folder=run_dir(tag)
    sub=load(folder/'submitted.json')
    require(sub['stamp']==stamp and sub['run']==folder.name
            and sub['sha256']==hashfile(folder/'jobs.json'),'unverified submission')
    jobs=load(folder/'jobs.json')
    conf=load(folder/'config.json')
    stage=next(s for s in stages() if s[0]==tag)
    require(conf['scope']['stamp']==stamp and conf['scope']['partition']==digest(dict(layout(stage)))
            and conf['scope']['gates']==gated(gates_for(stage,stamp)),'bad plan or gate')
    expected={k:dict(**v,tag=tag,run=folder.name,folder=str(folder),stamp=stamp,
                     gates=conf['scope']['gates']) for k,v in layout(stage)}
    require(jobs==expected and len(jobs)==conf['scope']['shards'],'incomplete dispatch')
    check_job(next(iter(jobs.values())),stamp)
    return jobs


def audit_bank(data,archive,folder,job,done):
    ds,cat=job['dataset'],job['category']
    b=load(folder/'bank.json')
    cache=folder/'bank.safetensors'
    original=archive.banks[ds+'/'+cat]
    require(done['bank_sha']==hashfile(folder/'bank.json')
            and b['sha256']==done['bank_file_sha']==hashfile(cache)
            and b['size']==cache.stat().st_size and b['keyset']==job['keyset']
            and b['bank_hash']==done['bank_hash']==original['bank_hash']
            and b['protocol']==job['stamp'] and (b['dataset'],b['product'])==(ds,cat)
            and b['layer32_remerges']==len(data)==len(original['references'])==len(b['order'])
            and all({k:new[k] for k in old}==old
                    for old,new in zip(original['references'],b['order'])), 'library audit')
    return dict(sha256=done['bank_sha'],cache=b['sha256'],size=b['size'],
                bank=b['bank_hash'],inv=b['inv_window_hash'],orthogonality=b['orthogonality'],
                layer32=b['layer32_remerges'],timing=b['timing'])


def audit_one(s,rec,job,prior,expert,library,*,full=False):
    row=read_row(rec)
    require(row['stamp']==job['stamp'] and row['fingerprint']==digest(job) and row['run']==job['run']
            and row['phase']==job['phase'] and row['source']==job['dataset']
            and row['image']==s['sha256'] and row['end']>=row['start']
            and all(row[k]==s[k] for k in ('id','source','split','category','group_id'))
            and row['mapping']==prior['mapping'] and row['bank']==prior['bank']
            and row['previous']==prior['run'] and row['shard']==prior['shard']
            and row['first_line']==prior['first_line'],'raw row without same-image provenance')
    if job['mode']=='replay':
        require(row['verified']==list(HISTORY) and set(row['replayed'])==set(HISTORY),'old replay')
        for a,x in prior['arms'].items():
            require(all(x[k]==row['replayed'][a][k] for k in x),f'old replay {a}')
            if a in ('ST','DY','AN'):
                require(row['replayed'][a]['anomaly']==prior['a0'],'old replay anomaly')
        return row,None
    require(row['historical_order_check']==list(HISTORY) and row['library']==library
            and row['direct']==expert['scores'] and set(row['direct'])==set(DIRECT)
            and row['expert_bank']==expert['bank'] and row['external_sha']==expert['sha256']
            and row['expert_run']==expert['source'] and expert['image']==s['sha256']
            and set(row['outputs'])==set(QWEN_NEW)==set(row['signal_keys'])
            and set(row['signal_keys'].values())==set(row['signals'])
            and set(row['route_diagnostics'])==set(SELECTORS)
            and set(row['timings']['by_arm'])==set(QWEN_NEW),'incomplete integrated result')
    require(np.array_equal(unpack(row['signals']['a0']),prior['a0']),'A0 vector')
    unpack_edges(row['neighbor_cosines'])
    if full or job['phase']=='smoke':
        maps={k:unpack(v) for k,v in row['signals'].items()}
        orders,signals,_=industrial6.lookup(s,job['phase'])
        for a in EXTERNAL:
            require(np.array_equal(maps[a],signals[a]) and
                    row['outputs'][a]['selection_order']==orders[a].tolist(),'expert map/order')
    for a,out in row['outputs'].items():
        verify_entry(out,192)
    values={a:x['s'] for a,x in {**prior['arms'],**row['outputs']}.items()}
    values.update(row['direct'])
    require(set(values)==set(ALL),'score join')
    return row,[values[a] for a in ALL]


def read_index(tag,stamp):
    folder=run_dir(tag)
    acceptance=load(folder/'accepted.json')
    require(acceptance['stamp']==stamp and acceptance['index_sha256']==hashfile(folder/'index.json'),
            'invalid index')
    return load(folder/'index.json')


def load_scores(tag,stamp):
    folder=run_dir(tag)
    a=load(folder/'accepted.json')
    query=cohort(a['datasets'][0],a['phase'])[1]
    path=folder/'scores.npy'
    require(a['stamp']==stamp and a['scores_sha256']==hashfile(path)
            and a['order']==keyset(query) and tuple(a['arms'])==ALL,'wrong score file')
    scores=np.load(path,allow_pickle=False)
    require(scores.dtype==np.float64 and scores.shape==(len(query),64)
            and np.isfinite(scores).all(), 'missing scores')
    return query,scores


def development(query,scores):
    """Non-adaptive, threshold-free checks only. All configurations move forward."""
    labels=np.array([s['gold'] for s in query],dtype=np.int64)
    result={}
    for a,v in zip(ALL,scores.T):
        order=np.argsort(-v,kind='stable')
        end=np.flatnonzero(np.r_[np.diff(v[order])!=0.,True])
        hits=labels[order].cumsum()[end]
        ap=float(np.sum(np.diff(np.r_[0,hits])/labels.sum()*hits/(end+1)))
        result[a]=dict(auroc=legacy.auc(zip(labels,v)),ap=ap)
    return result


def scores_to_disk(folder,values,query):
    require(len(query)==len(values) and {s['id'] for s in query}==set(values),'coverage mismatch')
    scores=np.array([values[s['id']] for s in query],dtype=np.float64)
    require(scores.shape==(len(query),len(ALL)) and np.isfinite(scores).all() and ARM_IDS==ALL,
            'invalid score matrix')
    buf=io.BytesIO()
    np.save(buf,scores,allow_pickle=False)
    path=folder/'scores.npy'
    if not path.exists():
        temp=folder/('scores.'+uuid.uuid4().hex)
        temp.write_bytes(buf.getvalue())
        temp.chmod(0o400)
        publish(temp,path)
    require(hashfile(path)==sha(buf.getvalue()),'previously saved scores differ')
    return scores


def thresholds(folder,ds,query,scores):
    c=calibrate(ds,query,scores)
    path=folder/'cuts.json'
    if not path.is_file():
        write_calibration(path,c)
    path.chmod(0o400)
    require(c==read_calibration(path) and c.missing=={} and len(c.rows)==len(c.cuts)*64,
            'calibration roundtrip')
    old=load(previous(tag_for(ds,'cal'))/'result.json')['cuts']
    require(set(c.cuts)==set(old) and all(
            dict(value=row['cutoff'],n=row['n'],ties=row['ties'],fp=row['false_positives'])
            ==old[row['category']][row['arm']] for row in c.rows if row['arm'] in HISTORY),
            'old threshold values, counts, ties or alarms differ')
    return dict(dataset=ds,cuts_sha256=hashfile(path),calibration_sha256=c.digest,thresholds=len(c.rows),
                historical_cutoffs=len(old)*5)


def accept(tag,stamp,*,full=False):
    """Independently join elected shards to the registered population. Test opens only on acceptance."""
    require(stamp==check(),'changed science configuration')
    folder=run_dir(tag)
    jobs=read_jobs(tag,stamp)
    _,mode,phase,datasets,_=next(s for s in stages() if s[0]==tag)
    archive=Archive(validate=True)
    ds=datasets[0]
    if mode=='quality':
        expert=industrial6.index(ds,phase)['records']
    index,values,shards,products,repeats={},{},{},{},{}
    total=peak=reserved=0
    core_seconds=[]
    timings=defaultdict(float)
    start=float('inf')
    stop=0.
    for key,job in jobs.items():
        dest,done,actual=elected(key,stamp)
        data=items_for(job)
        require(job==actual and done['keys']==job['keyset'] and done['images']==len(data)
                and done['run']==folder.name and done['start']<=done['end']
                and all(done[k]==job[k] for k in ('mode','phase','dataset','category')),
                'elected job receipt')
        shards[key]=hashfile(DONE/key)
        start=min(start,done['start'])
        stop=max(stop,done['end'])
        total+=len(data)
        peak=max(peak,done['peak_allocated'])
        reserved=max(reserved,done['peak_reserved'])
        if mode=='bank':
            products[job['dataset']+'/'+job['category']]=audit_bank(data,archive,dest,job,done)
            continue
        bankdir,_=bank_source(ds,job['category'],stamp)
        library=load(bankdir/'bank.json')['sha256']
        require(len(data)==len(done['rows']),'partial shard')
        for s,rec in zip(data,done['rows']):
            sid=s['id']
            require(sid==rec['id'] and sid not in index, 'repeated prediction')
            ext=expert[sid] if mode=='quality' else None
            row,v=audit_one(s,rec,job,archive.get(s),ext,library,full=full)
            index[sid]=rec
            if mode=='quality':
                values[sid]=v
                for k,val in row['timings'].items():
                    if k!='by_arm':
                        timings[k]+=val
                core_seconds.append(row['end']-row['start']-row['timings']['only_smoke_checks'])
                if phase=='smoke':
                    diag=row['diagnostic']
                    require(len(diag['layer_hashes'])==4 and diag['mmr'],'smoke verification')
                    if 'repeat' in diag:
                        r=diag['repeat']
                        require([x['arm'] for x in r['verified']]==list(reversed(QWEN_NEW))
                                and all(x['sha']==digest(row['outputs'][x['arm']])
                                        for x in r['verified']),'separate/reverse mismatch')
                        repeats[r['mode']]=sid
    record=dict(run=folder.name,tag=tag,mode=mode,phase=phase,stamp=stamp,datasets=list(datasets),
                start=start,end=stop,shards=shards,images_new=total,peak_allocated=peak,
                peak_reserved=reserved,job_sha256=hashfile(folder/'jobs.json'))
    if mode=='bank':
        require(len(products)==28 and total==876 and len({v['inv'] for v in products.values()})==1,
                'incomplete normal banks')
        record['products']=products
    elif mode=='replay':
        require(len(index)==total==(16 if phase=='smoke' else 2*len(cohort(ds,phase)[0])),
                'replay population')
        record.update(arms=list(HISTORY),forwards=total*5)
    else:
        query=cohort(ds,phase)[1]
        if phase=='dev':
            pilot=read_index('smoke',stamp)
            pilot_q,pilot_scores=load_scores('smoke',stamp)
            require(len(pilot)==16 and not set(pilot)&set(index) and total==615,
                    'pilot must count exactly once')
            index.update(pilot)
            values.update({s['id']:v for s,v in zip(pilot_q,pilot_scores)})
        scores=scores_to_disk(folder,values,query)
        record.update(arms=list(ALL),scores_sha256=hashfile(folder/'scores.npy'),order=keyset(query),
                      images=len(query),forwards=total*57,qwen_seconds=dict(timings),
                      per_image_seconds=float(np.mean(core_seconds)))
        if phase in ('smoke','dev'):
            record['diagnostic']=development(query,scores)
        if phase=='smoke':
            require(len(query)==16 and repeats=={'isolated':query[0]['id'],'reverse':query[8]['id']},
                    'pilot independent forward check missing')
            record.update(repeats=repeats,extra_forwards=2*57,
                          remaining_core_hours_estimate=(17030-16)*record['per_image_seconds']/3600)
        if phase=='cal':
            record.update(thresholds(folder,ds,query,scores))
        if phase=='test':
            require(len(index)==len(query) and len(index)==total,'test completeness')
    if mode!='bank':
        record['index_sha256']=immutable(folder/'index.json',index)
    require(stamp==check(),'configuration changed before acceptance')
    path=folder/'accepted.json'
    if path.is_file():
        existing=load(path)
        require(encode({k:existing[k] for k in record})==encode(record),'changed acceptance')
    else:
        put(path,dict(record,accepted=time.time()))
    print('ACCEPTED',time.time(),tag,len(jobs),total,peak,dict(timings),
          record.get('remaining_core_hours_estimate','-'),flush=True)
    return record

