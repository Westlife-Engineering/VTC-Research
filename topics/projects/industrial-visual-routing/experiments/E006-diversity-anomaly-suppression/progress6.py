"""Read-only tmux companion. Report work and return early on a stage, fault or GPU change."""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
import json
from pathlib import Path
import time

from common6 import R, load, run_dir
from fleet6 import F, ACTIVE, CONTROL, DONE, FAILED, P, SLOTS, elapsed_hours, past


def active_rows():
    for p in sorted(ACTIVE.glob('*.json')):
        try:
            j=load(p)['job']
            attempts=sorted((Path(j['folder'])/'jobs'/p.stem).glob('attempt-*'))
            if not attempts:
                continue
            a=attempts[-1]
            task=load(a/'task.json')
            log=a/'worker.log'
            if not log.exists():
                log=SLOTS/task['slot']/'lane.log'
            stamp=max((a/'task.json').stat().st_mtime,log.stat().st_mtime if log.exists() else 0.)
            made=0 if j['mode']=='bank' else len(list(a.glob('*.json.gz.ok')))
            if p.exists() and not (DONE/p.name).exists():
                yield task,j,made,stamp,log
        except FileNotFoundError:
            continue  # handoff between scheduler and worker


def overdue():
    now=time.time()
    if (CONTROL/'pause').exists() or now-(CONTROL/'heartbeat').stat().st_mtime>30:
        return 'scheduler paused or unavailable'
    pipe=R/'pipeline/events.jsonl'
    if pipe.exists() and now-pipe.stat().st_mtime>180:
        return 'verify coordinator status'
    for task,job,_,stamp,_ in active_rows():
        if now-stamp>180:
            return f"no write for over 180s on GPU {task['physical']}, {task['key']}"


def events(files,limit):
    offsets={p:p.stat().st_size if p.exists() else 0 for p in files}
    end=time.monotonic()+limit
    revisit=0
    while time.monotonic()<end:
        time.sleep(min(2,max(0,end-time.monotonic())))
        if time.monotonic()>=revisit or (CONTROL/'pause').exists():
            alert=overdue()
            if alert:
                print(alert,flush=True)
                return
            revisit=time.monotonic()+10
        for p in files:
            if not p.exists():
                continue
            with p.open() as f:
                f.seek(offsets[p])
                for line in f:
                    if not line.endswith('\n'):
                        break
                    offsets[p]+=len(line.encode())
                    if p.suffix=='.jsonl':
                        v=json.loads(line)
                        if v.get('event') in ('assign','status','complete'):
                            continue
                    elif not any(k in line for k in ('Traceback','stage sealed','ERROR','Exception')):
                        continue
                    print(p.name,line[:300].strip())
                    return


def last(p):
    if p.exists() and p.stat().st_size:
        with p.open('rb') as f:
            f.seek(max(0,p.stat().st_size-4096))
            return f.read().decode(errors='replace').strip().splitlines()[-1]
    return ''


def summary():
    now=time.time()
    print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
          'armed',(CONTROL/'enabled').exists(),'pause',(CONTROL/'pause').exists(),
          'heartbeat_s',round(now-(CONTROL/'heartbeat').stat().st_mtime,1))
    print('pending',len(list(P.glob('*.json'))),'active',len(list(ACTIVE.glob('*.json'))),
          'complete',len(list(DONE.glob('*.json'))),'failed_attempts',len(list(FAILED.glob('*'))),
          'gpu_hours',round(elapsed_hours(past(),now),4),'peak_GiB',round(load(F/'peak.json')['bytes']/2**30,3))
    completed=Counter()
    per_stage=Counter()
    for p in DONE.glob('*.json'):
        job=load(p)['job']
        completed[job['mode']]+=job['stop']-job['start']
        per_stage[job['tag']]+=1
    print('sealed_shard_images',dict(completed),'shards',dict(sorted(per_stage.items())))
    active=list(active_rows())
    print('quality images including live attempts',
          completed['quality']+sum(n for _,job,n,_,_ in active if job['mode']=='quality'),'/ 17030')
    for task,job,n,stamp,log in sorted(active,key=lambda item:item[0]['physical']):
        print('GPU',task['physical'],Path(task['key']).stem,'last_s',max(round(now-stamp),0),last(log)[-102:])
    for name in sorted((R/'control').glob('expert-*-id')):
        tag=name.name[:-3]
        folder=run_dir(tag)
        if not (folder/'accepted.json').exists():
            print(tag,'maps',sum(1 for path in folder.glob('jobs/*/attempt-*/out/queries/*.npz')))
    for p in (F/'events.jsonl', R/'pipeline/events.jsonl'):
        print(last(p)[:260])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--watch-seconds',type=int,default=0)
    args=ap.parse_args()
    if args.watch_seconds:
        events([F/'events.jsonl',R/'pipeline/events.jsonl',*sorted((R/'logs').glob('expert-pre-*.log'))],
               args.watch_seconds)
    summary()

