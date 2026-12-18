"""Run one finite phase or the full P5 continuation. Never preempt a running shard."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from common6 import require
from challenger_fleet import (DIR, ROOT, ENABLE, DEFERRED, MAIN, fleet, transfer, release, live,
                              main, slots, all_assigned)
from challenger_plan import PHASES, check, dependencies, install, ready, submit, tag


def audit(stage):
    path=ROOT/f'{tag(*stage)}-{time.time_ns()}.log'
    with path.open('xb') as fp:
        process=subprocess.Popen([sys.executable,'-B','-u',str(DIR/'confirm.py'),*stage],
                                 stdout=fp,stderr=subprocess.STDOUT)
    print('checking',*stage,path,time.time(),flush=True)
    return process,path


def assigned():
    if list(fleet.P.glob('*.json')):
        return False
    active=[d for d in fleet.SLOTS.glob('g*-*') if not (d/'end.json').exists()]
    return all((d/'loaded.json').exists() for d in active)


def batch(selected,stamp,final):
    plans,checks={},{}
    dispatched=ENABLE.exists()
    while True:
        live(fleet)
        for stage,(proc,path) in list(checks.items()):
            rc=proc.poll()
            if rc is not None:
                Path(str(path)+'.rc').write_text(str(rc)+'\n')
                if rc or not ready(tag(*stage)):
                    (fleet.CONTROL/'pause').touch()
                    raise RuntimeError('inspect '+str(path))
                print('accepted',*stage,path,time.time(),flush=True)
                del checks[stage]
        for stage in selected:
            if stage in checks or ready(tag(*stage)):
                continue
            if not all(ready(t) for t in dependencies(*stage)):
                continue
            if stage not in plans:
                plans[stage]=submit(*stage,stamp)
            if all((fleet.DONE/key).is_file() for key in plans[stage]):
                checks[stage]=audit(stage)
        if not dispatched and list(fleet.P.glob('*.json')):
            transfer(final)
            dispatched=True
        if ENABLE.exists() and all(ready(tag(*s)) or s in plans for s in selected) and assigned():
            release(final)
        if not checks and all(ready(tag(*s)) for s in selected):
            require(not list(fleet.P.glob('*.json')) and not list(fleet.ACTIVE.glob('*.json')),
                    'queue discrepancy')
            if ENABLE.exists() or (not final and DEFERRED.exists()):
                release(final)
            while any('end' not in s for s in slots(fleet.F)):
                live(fleet)
                time.sleep(.5)
            print('finished',selected,time.time(),flush=True)
            return
        time.sleep(.45)


def run(mode):
    fleet.init()
    lock=(ROOT/'process.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    install()
    stamp=check()
    if mode=='pilot':
        # One full 16-image shard. Other cards continue the factorial work.
        batch(PHASES[:1],stamp,False)
        require(MAIN.exists(),'main scheduler must be live between handoffs')
        batch(PHASES[1:3],stamp,False)
        require(MAIN.exists(),'did not restore the main scheduler')
    else:
        require(all(ready(tag(*s)) for s in PHASES[:3]),'pilot and references first')
        require(all_assigned(),'let main assign final shards')
        batch(PHASES[3:],stamp,True)
        (fleet.CONTROL/'stop').touch()
    print('challenge',mode,'complete',stamp,time.time(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('pilot','formal'))
    run(parser.parse_args().mode)
