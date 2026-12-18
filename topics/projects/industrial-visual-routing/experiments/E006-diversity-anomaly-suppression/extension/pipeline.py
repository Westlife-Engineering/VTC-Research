"""Submit only eligible stages, verify asynchronously, shut down when the final GPU work drains."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from common6 import R, load, require, run_dir
from dispatch import fleet
from freeze import PHASES, check, install, tag
from design import DIR, RUN
from stages import dependencies, ready, submit


def launch(phase,ds):
    logdir=RUN/'handoffs'
    logdir.mkdir(exist_ok=True)
    dest=logdir/f'{tag(phase,ds)}-{time.time_ns()}.log'
    cmd=[sys.executable,'-B','-u',str(DIR/'stages.py'),phase,ds]
    with dest.open('xb') as fd:
        process=subprocess.Popen(cmd,stdout=fd,stderr=subprocess.STDOUT)
    print('auditing',phase,ds,process.pid,dest,time.time(),flush=True)
    return process,dest


def follow(enable):
    fleet.init()
    lock=(RUN/'coordinator.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    install()
    stamp=check()
    if enable:
        (fleet.CONTROL/'enabled').touch()
    plans={}
    checks={}
    while True:
        for stage,(proc,path) in list(checks.items()):
            status=proc.poll()
            if status is not None:
                print('audited',stage,status,path,time.time(),flush=True)
                Path(str(path)+'.rc').write_text(str(status)+'\n')
                if status:
                    (fleet.CONTROL/'pause').touch()
                    raise RuntimeError(f'review {path}')
                require(ready(tag(*stage)),'missing acceptance')
                del checks[stage]
        for stage in PHASES:
            name=tag(*stage)
            if ready(name) or stage in checks:
                continue
            if not all(ready(parent) for parent in dependencies(*stage)):
                continue
            if stage not in plans:
                plans[stage]=submit(*stage,stamp)
            if all((fleet.DONE/key).is_file() for key in plans[stage]):
                checks[stage]=launch(*stage)
        if not checks and all(ready(tag(*s)) for s in PHASES):
            require(not list(fleet.P.glob('*.json')) and not list(fleet.ACTIVE.glob('*.json')),
                    'unexpected pending work')
            # No worker is needed for further analysis; exit after the dispatcher's own reaping.
            while any(not (p/'end.json').exists() for p in fleet.SLOTS.glob('g*-*')):
                time.sleep(.5)
            (fleet.CONTROL/'stop').touch()
            print('extension complete',stamp,time.time(),flush=True)
            return
        time.sleep(.7)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--enable',action='store_true')
    follow(ap.parse_args().enable)
