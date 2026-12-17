"""Resource accounting for E006. Bill each live child from prelaunch through reap exactly once."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import numpy as np

from analysis6 import checked_csv
from common6 import (ALL, DS, GUARD, HERE, HISTORY, R, ROOT, SNAP, cohort, csv_rows, digest, hashfile,
                     load, p, put, require, run_dir, sha)
from contract6 import QWEN_NEW, bank_source, check, read_row
from fleet6 import ACTIVE, DONE, F, FAILED, P, SLOTS, WALL, elapsed_hours, past
from stage6 import read_index, ready, stages
from history6 import Archive


def utc(value):
    return datetime.fromtimestamp(value,timezone.utc).isoformat(timespec='milliseconds')


def gpu_observations(path,windows):
    """Read sampled per-PID peaks. Exclude all unrelated consumers from billed time and memory."""
    samples=defaultdict(list)
    conflicts=Counter()
    by_uuid=defaultdict(list)
    when=None
    for asset in windows:
        by_uuid[asset['uuid']].append(asset)
    with path.open() as fp:
        for line in fp:
            if line.startswith('20'):
                when=datetime.fromisoformat(line.strip()).timestamp()
            if not line.startswith('GPU-') or when is None:
                continue
            fields=line.strip().split(', ')
            if len(fields)!=3 or not fields[1].isnumeric() or not fields[2].isnumeric():
                continue
            uid,pid,used=fields
            for slot in by_uuid[uid]:
                if slot['start']-1<=when<=slot['end']:
                    if slot['pid']==int(pid):
                        samples[slot['slot']].append(int(used))
                    elif slot['start']+1<=when<=slot['end']-1:
                        conflicts[slot['slot']]+=1
    return samples,conflicts


def assignments():
    entries={}
    events=defaultdict(list)
    for line in (F/'events.jsonl').read_text().splitlines():
        v=json.loads(line)
        if v['event']=='assign':
            k=v['slot'],v['key'],v['attempt']
            require(k not in entries,'duplicate dispatch')
            entries[k]=v['time']
        events[v['event']].append(v)
    return entries,events


def dispatch_evidence(slots,events):
    """Measure handoff from the last observed PID transition to no clients, per card.

    Neither timestamp establishes the precise instant the previous process
    exited. Later gaps may include periods when no work was eligible.
    """
    launches={r['slot']:r for r in events['launch']}
    checkouts={r['slot']:r for r in events['release']}
    require(len(launches)==len(slots)==len(checkouts) and set(launches)==set(checkouts),
            'mismatched GPU lifecycle')
    for slot in slots:
        launch=launches[slot['slot']]
        release=checkouts[slot['slot']]
        g=slot['physical']
        seen=[v for v in events['process_change'] if v['gpu']==g and v['time']<=slot['start']]
        require(launch['gpu']==release['gpu']==g and launch['pid']==slot['pid'] and
                launch['uuid']==slot['uuid'] and release['rc']==slot['rc']
                and slot['start']<=launch['time']<=slot['end']<=release['time'],'wrong launched child')
        free=seen[-1]['time'] if seen and not seen[-1]['pids'] else None
        slot.update(observed_no_clients_utc=utc(free) if free is not None else None,
                    launch_utc=utc(launch['time']),
                    observed_no_clients_to_launch_s=launch['time']-free if free is not None else None)


def split_slot(window,tasks,assigned):
    # Exact partition. Load belongs to the first job. Handoff and final teardown
    # belong to the job preceding the handoff, including all failed attempts.
    seq=[assigned[window['slot'],t['key'],Path(t['attempt']).name] for t in tasks]
    require(len(tasks)>0 and seq==sorted(seq)
            and window['start']<=seq[0]<=seq[-1]<=window['end'],'wrong assignment order')
    times=[window['start'],*seq[1:],window['end']]
    chunks=[(t,l,r) for t,l,r in zip(tasks,times[:-1],times[1:],strict=True)]
    require(math.isclose(sum(r-l for t,l,r in chunks),window['end']-window['start'],abs_tol=1e-6),
            'incomplete lane accounting')
    return chunks


def windows():
    units={int(k):v['uuid'] for k,v in load(F/'inventory.json').items()}
    last=defaultdict(float)
    for folder in sorted(SLOTS.glob('g*-*')):
        assert (folder/'end.json').is_file(),f'live GPU worker {folder}'
        begin=load(folder/'start.json')
        end=load(folder/'end.json')
        g=begin['physical']
        pid=load(folder/'pid.json')['pid']
        require(begin['start']>=last[g] and units[g]==begin['uuid'] and begin['observed']['pids']==[]
                and begin['observed']['used']<=800 and begin['observed']['free']>=23500,
                'GPU overlap or invalid launch')
        last[g]=end['end']
        loaded=load(folder/'loaded.json') if (folder/'loaded.json').exists() else None
        if loaded:
            before=load(folder/'before.json')
            require(before['state']['pids']==[] and before['pid']==pid and
                    before['state']['uuid']==loaded['uuid']==units[g] and
                    begin['start']<=before['time']<=loaded['time']<=end['end'],'not exclusive')
        yield dict(slot=folder.name,physical=g,uuid=units[g],pid=pid,start=begin['start'],end=end['end'],
                   jobs=end['jobs'],rc=end['rc'],start_utc=utc(begin['start']),end_utc=utc(end['end']),
                   launch_check_free_MiB=begin['observed']['free'],launch_check_used_MiB=begin['observed']['used'],
                   gpu_hours=(end['end']-begin['start'])/3600,
                   preparation_s=loaded['time']-begin['start'] if loaded else None,
                   load_peak_allocated=loaded['peak_allocated'] if loaded else 0,
                   load_peak_reserved=loaded['peak_reserved'] if loaded else 0,
                   worker_log_sha256=hashfile(folder/'lane.log'))


def audit_gpu():
    require(not list(ACTIVE.glob('*.json')) and not list(P.glob('*.json')),'queue not drained')
    slots=list(windows())
    require(len(slots)>0,'did not run')
    samples,conflicts=gpu_observations(R/'monitor/logs/gpus.log',slots)
    issued,events=assignments()
    dispatch_evidence(slots,events)
    accepted=set()
    receipts=[]
    by_stage=defaultdict(list)
    for slot in slots:
        name=slot['slot']
        data=samples[name]
        slot['matched_pid_samples']=len(data)
        slot['sampled_peak_MiB']=max(data) if data else None
        slot['concurrent_samples']=conflicts[name]
        directory=SLOTS/name
        tasks=[load(f) for f in sorted(directory.glob('job-*.json'))]
        require(len(tasks)==slot['jobs'],'slot tasks changed')
        for t,begin,end in split_slot(slot,tasks,issued):
            job=t['job']
            folder=Path(t['attempt'])
            key=t['key']
            require(t==load(folder/'task.json') and t['physical']==slot['physical']
                    and t['uuid']==slot['uuid'] and t['fingerprint']==digest(job)
                    and t['slot']==name,'bad task or GPU identity')
            rec=load(DONE/key)
            elected=rec['attempt']==str(folder)
            require(rec['job']==job,'unregistered rerun')
            counts=Counter()
            log=folder/'worker.log'
            started=(folder/'begin.json').exists()
            if started:
                s=load(folder/'begin.json')
                require(s['state']['pids']==[slot['pid']] and s['pid']==slot['pid']
                        and s['state']['uuid']==slot['uuid'],'unexpected other GPU consumer')
            if elected:
                done=load(folder/'done.json')
                require(key not in accepted and rec['sha256']==hashfile(folder/'done.json')
                        and done['uuid']==slot['uuid'] and done['pid']==slot['pid']
                        and done['key']==key and done['physical']==slot['physical'] and started
                        and abs(done['end']-done['start'])<=end-begin+.5,
                        'invalid completion')
                accepted.add(key)
                counts.update(images=done['images'],peak_allocated=done['peak_allocated'],
                              peak_reserved=done['peak_reserved'],processing=done['end']-done['start'])
                for row in done.get('rows',[]):
                    counts['prior_images']+=Path(row['path']).parent!=folder
                    counts['raw_bytes']+=row['nbytes']
                if job['mode']=='bank':
                    counts['raw_bytes']+=(folder/'bank.safetensors').stat().st_size
                state='accepted'
            else:
                state='interrupted'
                if (folder/'failure.json').exists():
                    marker=load(folder/'failure.json')
                    counts.update(peak_allocated=marker['peak_allocated'],peak_reserved=marker['peak_reserved'])
                require(list(FAILED.glob(key+'.*')),'missing failure receipt')
            row=dict(tag=job['tag'],run_id=job['run'],stage=job['phase'],dataset=job['dataset'],
                     mode=job['mode'],category=job['category'],slot=name,physical=slot['physical'],key=key,
                     attempt=folder.name,window_start=begin,window_end=end,status=state,
                     gpu_hours=(end-begin)/3600,processing_s=counts['processing'],
                     accepted_images=counts['images'],recovered_images=counts['prior_images'],
                     peak_allocated=counts['peak_allocated'],peak_reserved=counts['peak_reserved'],
                     accepted_raw_bytes=counts['raw_bytes'],task_sha256=hashfile(folder/'task.json'),
                     log_sha256=hashfile(log) if log.exists() else None)
            receipts.append(row)
            by_stage[job['tag']].append(row)
    require(len(accepted)==len(list(DONE.glob('*.json')))==sum(len(load(run_dir(s[0])/'jobs.json'))
            for s in stages()) and len(receipts)==len(issued),'coverage of launched jobs')
    require(len(events['failed'])==len(receipts)-len(accepted),'failed tasks missing')
    total=sum(r['gpu_hours'] for r in slots)
    first=min(r['start'] for r in slots)
    last=max(r['end'] for r in slots)
    used=sum(r['gpu_hours'] for r in receipts)
    require(abs(total-used)<1e-6 and abs(total-elapsed_hours(past(),time.time()))<1e-6,
            'unattributed GPU time')
    devices=[]
    for g in sorted({s['physical'] for s in slots}):
        group=[s for s in slots if s['physical']==g]
        jobs=[s for s in receipts if s['physical']==g]
        devices.append(dict(physical=g,uuid=group[0]['uuid'],sessions=len(group),
            start_utc=group[0]['start_utc'],end_utc=group[-1]['end_utc'],
            first_observed_no_clients_utc=group[0]['observed_no_clients_utc'],first_launch_utc=group[0]['launch_utc'],
            first_observed_no_clients_to_launch_s=group[0]['observed_no_clients_to_launch_s'],
            first_launch_check_free_MiB=group[0]['launch_check_free_MiB'],
            gpu_hours=sum(s['gpu_hours'] for s in group),assignments=len(jobs),
            accepted=sum(j['status']=='accepted' for j in jobs),
            matched_pid_samples=sum(s['matched_pid_samples'] for s in group),
            concurrent_samples=sum(s['concurrent_samples'] for s in group),
            sampled_peak_MiB=max((s['sampled_peak_MiB'] for s in group if s['matched_pid_samples']),default=None),
            peak_allocated=max([s['load_peak_allocated'] for s in group]+[r['peak_allocated'] for r in jobs]),
            peak_reserved=max([s['load_peak_reserved'] for s in group]+[r['peak_reserved'] for r in jobs])))
    resources=[]
    for tag,mode,phase,datasets,_ in stages():
        group=by_stage[tag]
        a=load(run_dir(tag)/'accepted.json')
        n=sum(s['accepted_images'] for s in group)
        require(n==a['images_new'] and len(a['shards'])==sum(r['status']=='accepted' for r in group),
                'stage accounting')
        resources.append(dict(tag=tag,run_id=a['run'],mode=mode,phase=phase,datasets='|'.join(datasets),
              physical_cards='|'.join(map(str,sorted({r['physical'] for r in group}))),
              first_utc=utc(min(s['window_start'] for s in group)),
              last_utc=utc(max(s['window_end'] for s in group)),gpu_hours=sum(r['gpu_hours'] for r in group),
              pending_count_at_close=0,jobs=len(a['shards']),attempts=len(group),
              failed_attempts=sum(s['status']!='accepted' for s in group),images_new=n,
              recovered_images=sum(r['recovered_images'] for r in group),
              qwen_new=n*57 if mode=='quality' else 0,replay=n*5 if mode=='replay' else 0,
              smoke_repeats=a.get('extra_forwards',0),peak_allocated=max(s['peak_allocated'] for s in group),
              peak_reserved=max(s['peak_reserved'] for s in group),
              accepted_raw_bytes=sum(s['accepted_raw_bytes'] for s in group),
              processing_s=sum(s['processing_s'] for s in group),
              receipt_sha256=hashfile(run_dir(tag)/'accepted.json')))
    require(sum(r['qwen_new'] for r in resources)==970710
            and sum(r['replay'] for r in resources)==640
            and sum(r['smoke_repeats'] for r in resources)==114,'forward accounting')
    budget=load(F/'peak.json')
    require(total<GUARD['gpu_hours'] and last-first<GUARD['hours_from_first']*3600
            and last<WALL and budget['bytes']<GUARD['disk_gib']*2**30 and
            len(devices)<=GUARD['max_gpus'],'budget overrun')
    summary=dict(first_utc=utc(first),last_utc=utc(last),elapsed_hours=(last-first)/3600,
                 gpu_hours=total,gpus=len(devices),sessions=len(slots),assignments=len(receipts),
                 accepted=len(accepted),failed_attempts=len(receipts)-len(accepted),
                 concurrent_samples=sum(s['concurrent_samples'] for s in devices),
                 peak_allocated=max(s['peak_allocated'] for s in devices),
                 peak_reserved=max(s['peak_reserved'] for s in devices),
                 sessions_without_samples=sum(s['matched_pid_samples']==0 for s in slots),
                 sampled_peak_MiB=max((s['sampled_peak_MiB'] for s in devices if s['matched_pid_samples']),default=None),
                 fleet_peak_bytes=budget['bytes'],gpu_log_sha256=hashfile(R/'monitor/logs/gpus.log'),
                 events_sha256=hashfile(F/'events.jsonl'),resources_sha256=hashfile(F/'resources.jsonl'),
                 previous_gpu_hours=sum(float(r['gpu_hours']) for r in csv_rows(p.HERE/'results/resources.csv')))
    return dict(gpu_sessions=slots,gpus=devices,resources=resources,attempts=receipts,gpu_summary=[summary])


def banks(stamp):
    old=Archive(validate=True).banks
    for ds in DS:
        for cat,rows in cohort(ds,'cal')[0].items():
            path,metadata=bank_source(ds,cat,stamp)
            b=load(path/'bank.json')
            t=b['tensors']
            require(b['bank_hash']==old[ds+'/'+cat]['bank_hash']==t['merger']['sha']
                    and b['layer32_remerges']==len(rows) and b['inv_window_hash'],'bank match')
            yield dict(dataset=ds,category=cat,images=len(rows),merger_rows=len(rows)*576,
                     rows_per_block=len(rows)*2304,merger_sha256=b['bank_hash'],manifest_sha256=metadata,
                     cache_sha256=b['sha256'],cache_bytes=b['size'],merger_bytes=t['merger']['bytes'],
                     intermediate_bytes=sum(t['layer'+str(n)]['bytes'] for n in (8,16,24,32)),
                     ref_order=b['keyset'],inverse_window_hash=b['inv_window_hash'],
                     layer32_remerges=b['layer32_remerges'],pca_orthogonality_error=b['orthogonality'],
                     center_sha256=t['center']['sha'],basis_sha256=t['basis']['sha'],
                     spectrum_sha256=t['spectrum']['sha'],loo_sha256=t['loo']['sha'],
                     min_std_cells_1=b['loo_std_floor']['1'],min_std_cells_3=b['loo_std_floor']['3'],
                     min_std_cells_5=b['loo_std_floor']['5'],**{k+'_s':v for k,v in b['timing'].items()})


def measurements(stamp):
    """Actual shared-pass component times. Not standalone latency or a speedup experiment."""
    timing=[]
    repeats=[]
    for tag,mode,phase,datasets,_ in stages():
        if mode!='quality':
            continue
        idx=read_index(tag,stamp)
        phases=Counter()
        fields=list(QWEN_NEW)
        counts=Counter()
        labels=Counter()
        rows=[]
        for rec in idx.values():
            row=read_row(rec)
            if row['phase']=='smoke' and phase=='dev':
                continue
            require(row['phase']==phase and row['run']==run_dir(tag).name,'misattributed timing row')
            for a in fields:
                x=row['outputs'][a]
                counts[a]+=x['nt']
                labels[a]+=x['first_id'] in (9454,2753)
            for k,val in row['timings'].items():
                if k!='by_arm':
                    phases[k]+=val
            rows.append([row['timings']['by_arm'][a] for a in fields])
            if phase=='smoke':
                diag=row['diagnostic']
                mmr=diag['mmr']
                repeats.append(dict(case_sha256=sha(row['id'].encode()),run=row['run'],
                    first_pick=mmr['first_pick'],checked=mmr['steps_checked'],mmr_fp32_ties=mmr['mmr_fp32_tie_steps'],
                    st_fp32_ties=mmr['st_fp32_tie_steps'],mmr_scaled_ties=mmr['scaled_fp64_tie_steps'],
                    alternate_disagreements=mmr['mmr_fp32_vs_scaled_fp64_disagreements'],
                    mismatches=len(mmr['mismatches']),repeat=diag.get('repeat',{}).get('mode',''),
                    repeats_checked=len(diag.get('repeat',{}).get('verified',[])),
                    **{'block'+str(k)+'_sha256':v for k,v in diag['layer_hashes'].items()}))
        n=len(rows)
        a=load(run_dir(tag)/'accepted.json')
        require(n==a['images_new'] and all(math.isclose(v,a['qwen_seconds'][k],rel_tol=1e-10,abs_tol=1e-10)
                for k,v in phases.items()),'timing reconstruction')
        draws=np.asarray(rows)
        for j,arm in enumerate(fields):
            x=draws[:,j]
            timing.append(dict(tag=tag,dataset=datasets[0],phase=phase,arm=arm,images=n,
                      entry_decode_sum_s=float(x.sum()),mean_ms=float(x.mean()*1000),
                      median_ms=float(np.median(x)*1000),p95_ms=float(np.quantile(x,.95)*1000),
                      generated_tokens=counts[arm],first_yes_or_no=labels[arm]))
        print('measured',tag,n,flush=True)
    return dict(measurements=timing,smoke_checks=repeats,
                shared_components=[dict(tag=tag,images_new=load(run_dir(tag)/'accepted.json')['images_new'],
                                        **load(run_dir(tag)/'accepted.json')['qwen_seconds'])
                                   for tag,mode,*_ in stages() if mode=='quality'])


def write(folder,verify=False):
    stamp=check()
    require((F/'control/stop').exists() and (R/'monitor/control/STOP').exists() and
            all(ready(s[0]) for s in stages()),'wait for both monitors and inference to close')
    data=audit_gpu()
    data['banks']=list(banks(stamp))
    data.update(measurements(stamp))
    outputs={}
    for name,rows in data.items():
        target=(folder if name=='attempts' else HERE/'results')/(name+'.csv')
        outputs[name]=checked_csv(target,rows,verify)
    print('resource check',data['gpu_summary'][0],flush=True)
    return outputs

