"""CPU coordinator for the fixed E006 queue. Start in its own tmux window."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from common6 import DS, HERE, R, ROOT, hashfile, load, put, require, run_dir
from contract6 import check, runtime_snapshot
from fleet6 import ACTIVE, CONTROL, DONE, P, WALL, init
from stage6 import accept, gates_for, read_jobs, ready, stages, submit

OPS=R/'pipeline'
PY=os.environ['PY']


def notice(event,**data):
    line=json.dumps(dict(t=time.time(),event=event,**data),allow_nan=False)
    with (OPS/'events.jsonl').open('a') as fp:
        print(line,file=fp)
    print(line,flush=True)


def spawn(name,script,*args):
    base=OPS/name
    dest=base/f'attempt-{len(list(base.glob("attempt-*")))+1:03}'
    dest.mkdir(parents=True)
    cmd=[PY,'-B','-u',str(HERE/script),*args]
    put(dest/'start.json',dict(time=time.time(),cmd=cmd,script=hashfile(HERE/script)))
    with (dest/'worker.log').open('xb') as log:
        child=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    put(dest/'pid.json',dict(pid=child.pid))
    notice('begin',name=name,directory=str(dest),pid=child.pid)
    return child,dest


def follow(stamp,*,arm):
    require(not os.environ.get('CUDA_VISIBLE_DEVICES'), 'CPU coordinator must not see CUDA')
    init()
    OPS.mkdir(exist_ok=True)
    handle=(OPS/'coordinator.lock').open('a')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    runtime=runtime_snapshot()
    known={}
    background={}
    sealed=set()
    enabled=False
    notice('begin_coordinator',stamp=stamp,arm=arm,runtime=runtime)
    all_stages=tuple(stages())
    for root in OPS.glob('*/attempt-*'):
        if (root/'pid.json').exists() and not (root/'end.json').exists():
            pid=load(root/'pid.json')['pid']
            require(not Path(f'/proc/{pid}').exists(),'previous CPU task still active')
            put(root/'end.json',dict(time=time.time(),rc=None,recovered=True))
    def poll():
        for name,(child,dest) in list(background.items()):
            if child.poll() is not None:
                put(dest/'end.json',dict(time=time.time(),rc=child.returncode,sha=hashfile(dest/'worker.log')))
                del background[name]
                notice('cpu_exit',name=name,rc=child.returncode)
                require(child.returncode==0 and ready(name),f'{name} failed, see {dest}')
    def accepted(tag):
        if tag not in sealed and ready(tag):
            a=load(run_dir(tag)/'accepted.json')
            require(a['stamp']==stamp and a['tag']==tag,'wrong acceptance')
            sealed.add(tag)
            notice('accepted',name=tag,images=a.get('images',a['images_new']),
                   seconds=a.get('per_image_seconds'),forecast=a.get('remaining_core_hours_estimate'),
                   peak=a['peak_allocated'],sha256=hashfile(run_dir(tag)/'accepted.json'))
        return tag in sealed
    try:
        next_log=0
        while True:
            poll()
            require(time.time()<WALL-130 and not (CONTROL/'stop').exists()
                    and time.time()-(CONTROL/'heartbeat').stat().st_mtime<45,'stop or scheduler lost')
            # Only after the corresponding all-arm calibration has been sealed.
            for ds in DS:
                if accepted('cal-'+ds):
                    for prefix,script,opts in (
                        ('inputs-test-','inputs6.py',('--test',ds)),
                        ('expert-test-','industrial6.py',('test','--dataset',ds,'--workers','8'))):
                        name=prefix+ds
                        if not ready(name) and name not in background:
                            background[name]=spawn(name,script,*opts)
            done={p.name for p in DONE.glob('*.json')}
            for stage in all_stages:
                tag=stage[0]
                if accepted(tag) or tag in background:
                    continue
                if tag not in known:
                    if gates_for(stage,stamp) is None:
                        continue
                    if (R/'control'/(tag+'-id')).exists() and (run_dir(tag)/'submitted.json').is_file():
                        tasks=read_jobs(tag,stamp)
                    else:
                        tasks=submit(stage,stamp,runtime)
                    known[tag]=set(tasks)
                    notice('submitted',name=tag,shards=len(tasks),run=run_dir(tag).name)
                if known[tag]<=done:
                    background[tag]=spawn(tag,'pipeline6.py','accept','--tag',tag)
            if arm and not enabled:
                require('banks' in known or 'banks' in sealed,'no GPU tasks')
                require(time.time()-(CONTROL/'heartbeat').stat().st_mtime<12,'watcher missing')
                (CONTROL/'enabled').touch()
                notice('armed',pending=len(list(P.glob('*.json'))))
                enabled=True
            if len(sealed)==len(all_stages) and not background:
                require(not list(P.glob('*.json')) and not list(ACTIVE.glob('*.json')),
                        'unexpected GPU backlog')
                notice('finished',stages=sorted(sealed))
                return
            if time.time()>=next_log:
                notice('status',sealed=len(sealed),running=sorted(set(known)-sealed),
                       done=len(done),pending=len(list(P.glob('*.json'))),
                       cpu=sorted(background),pause=(CONTROL/'pause').exists(),
                       watch_age=time.time()-(CONTROL/'heartbeat').stat().st_mtime)
                next_log=time.time()+60
            time.sleep(.8)
    except BaseException:
        (CONTROL/'pause').touch()
        notice('coordinator_error',trace=traceback.format_exc())
        # Stop only our own isolated CPU process groups on a hard stop or supervisor loss.
        for name,(child,dest) in background.items():
            while child.poll() is None:
                try:
                    current=time.time()
                    hard=(current>WALL-130 or (CONTROL/'stop').exists()
                          or current-(CONTROL/'heartbeat').stat().st_mtime>=45)
                except OSError:
                    hard=True
                if hard:
                    try:
                        os.killpg(child.pid,signal.SIGTERM)
                        child.wait(timeout=10)
                    except ProcessLookupError:
                        pass
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL)
                    break
                time.sleep(1)
            rc=child.wait()
            put(dest/'end.json',dict(time=time.time(),rc=rc,sha=hashfile(dest/'worker.log')))
        raise


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('cmd',choices=('follow','accept','verify'))
    ap.add_argument('--arm',action='store_true')
    ap.add_argument('--tag')
    args=ap.parse_args()
    stamp=check()
    if args.cmd=='follow':
        follow(stamp,arm=args.arm)
    else:
        require(args.tag and (args.cmd=='accept' or ready(args.tag)),'expected accepted tag')
        accept(args.tag,stamp,full=args.cmd=='verify')

