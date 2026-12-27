"""GPU39 only. Summarize completed host logs without relying on sampled peak coincidence."""
from __future__ import annotations

from collections import Counter
import json

import pandas as pd

from signalops.dispatch import active, task_dir
from signalops.provenance import ROOT, checked, read, sha, t0, write
from .hardware import processes, smi


def sessions():
    rows = []
    receipts = {}
    for path in sorted((ROOT/'logs').glob('*-gpu39-*/finish.json')):
        folder = path.parent
        done = read(path)
        for filename,fp in done['files'].items():
            checked(folder/filename,fp)
        initial = read(folder/'start.json')
        assert initial['plan']==sha(folder/'plan.json')
        used = [read(f) for f in folder.glob('gpu[0-9]*.json')]
        assert len({g['gpu'] for g in used})==len(used)
        assert abs(sum(g['seconds'] for g in used)/3600-done['gpu_hours'])<1e-9
        ids = {(g['uuid'],g['pid']):g for g in used}
        counts = Counter()
        by_role = Counter()
        samples = 0
        for text in (folder/'gpu-processes.jsonl').read_text().splitlines():
            entry = json.loads(text)
            if 'error' in entry:
                counts['errors'] += 1
                continue
            samples += 1
            physical = {q[1]:int(q[2]) for q in (r.split(', ') for r in entry['devices'].splitlines())}
            for u,pid,n in (r.split(', ') for r in entry['pids'].splitlines()):
                g = ids.get((u,int(pid)))
                if g:
                    by_role[g['role']] = max(by_role[g['role']],int(n))
                    counts['device'] = max(counts['device'],physical[u])
                    counts['process'] = max(counts['process'],int(n))
                    counts['verified'] += 1
        if done['status']=='passed':
            assert set(initial['producers']+initial['scorers'])=={g['gpu'] for g in used}
            assert samples and counts['verified']>0 and all(g['rc']==0 for g in used)
            assert done['attempted']==done['accepted']
        rows.append(dict(session=folder.name,kind=initial['kind'],stage=initial['stage'],
             status=done['status'],attempted=done['attempted'],accepted=done['accepted'],
             producers=len(initial['producers']),scorers=len(initial['scorers']),cards=len(used),
             measurements=samples,errors=counts['errors'],max_device_MiB=counts['device'],
             max_process_MiB=counts['process'],max_query_process_MiB=by_role['quality'],
             max_pixel_process_MiB=by_role['pixel'],gpu_hours=done['gpu_hours'],**done['execution']))
        receipts[folder.name] = sha(path)
    assert len(rows)==len(list((ROOT/'logs').glob('*-gpu39-*/start.json')))
    return pd.DataFrame(rows),receipts


def quality(stage):
    rec = read(stage/'quality-accepted.json')
    peak = []
    for j in read(checked(stage/'quality-plan.json',rec['plan'])):
        proof = read(checked(task_dir(j)/'accepted.json',rec['tasks'][j['task']]))
        path = active(j)
        assert read(path/'done.json')==proof and proof['gpu']!=proof['pixel_gpu']
        for fn,h in proof['files'].items():
            checked(path/fn,h)
        seal = read(path/'seal.json')
        pixel = read(path/'pixel.json')
        assert pixel['seal']==sha(path/'seal.json')
        assert pixel['n']==seal['queries'] and seal['methods']==j['methods']
        peak.append(dict(arm=j['arm'],category=j['cat'],packet=j['op'],outputs=len(j['methods']),
              query_gpu=proof['gpu'],pixel_gpu=proof['pixel_gpu'],query_bytes=seal['peak'],
              query_reserved_bytes=seal['reserved'],ap_bytes=pixel['peak'],pixels_per_method=pixel['pixels'],
              query_s=seal['time']['seconds'],ap_s=pixel['time']['seconds'],
              ranking_s=pixel['ranking']['time']['seconds'],packet_s=proof['time']['seconds']))
    assert len(peak)==len(rec['tasks'])
    return pd.DataFrame(peak)


def disk():
    log = ROOT/'logs/space.tsv'
    data = pd.read_csv(log,sep='\t',names=['utc','disk','ram_disk'])
    assert len(data) and data.disk.min()>=30*2**30
    return dict(measurements=len(data),start=data.utc.iloc[0],last=data.utc.iloc[-1],
                first_free=int(data.disk.iloc[0]),last_free=int(data.disk.iloc[-1]),
                disk_min=int(data.disk.min()),shm_min=int(data.ram_disk.min()),log=sha(log))


def recorded(stage,output):
    table,receipts = sessions()
    memory = quality(stage)
    used = table.gpu_hours.sum()
    # The second study uses the already-tested runtime and compiler outputs.
    hardware = read(ROOT/'meta/hardware.json')
    probes = hardware['gpu_hours'] if stage.name=='redistribution' else 0
    memory.to_csv(output/'memory.csv',index=False)
    table.to_csv(output/'sessions.csv',index=False)
    return dict(gpu_hours=used+probes,hardware_preflight_hours=probes,service_hours=used,
                hardware_run=hardware['attempt'],sessions=receipts,query_bytes=int(memory.query_bytes.max()),
                query_reserved_bytes=int(memory.query_reserved_bytes.max()),ap_bytes=int(memory.ap_bytes.max()),
                max_device_MiB=int(table.max_device_MiB.max()),max_process_MiB=int(table.max_process_MiB.max()),
                samples=int(table.measurements.sum()),errors=int(table.errors.sum()),disk=disk())


def release():
    # Only look for PIDs attributable to our service events. Other jobs are untouched.
    active_ids = {(u,pid) for u,group in processes().items() for pid in group}
    ours = {(g['uuid'],g['pid']) for g in (
            read(p) for p in (ROOT/'logs').glob('*-gpu39-*/gpu[0-9]*.json'))}
    assert not active_ids.intersection(ours)
    from signalops.dispatch import SHM
    assert not SHM.exists() or not any(SHM.iterdir())
    sample = smi('--query-gpu=index,uuid,memory.used,utilization.gpu')
    fields = dict(time=t0(),measured_processes=len(ours),current_own_workers=0,remaining_scratch=0,
                  gpu=sample)
    write(ROOT/'meta/released.json',fields)
    print('checked release',fields['measured_processes'],'processes')


if __name__=='__main__':
    release()
