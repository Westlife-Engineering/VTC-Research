"""Independent GPU41 queue, giving way to the sealed 155-arm run at handoff."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common6 import HERE, R, load, require
from fleet6 import elapsed_hours

ADIR=Path(__file__).resolve().parent
XR=R/'extension'
ROOT=XR/'adaptive'
QUEUE=ROOT/'response-fleet'


def active_fleet():
    spec=importlib.util.spec_from_file_location('reference_fleet',HERE/'fleet6.py')
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    obj.F=QUEUE
    obj.HERE=ADIR
    for name in ('P','DONE','ACTIVE','FAILED','SLOTS','CONTROL'):
        setattr(obj,name,obj.F/getattr(obj,name).name)
    original_devices=obj.devices
    inspect_disk=obj.disk

    def devices():
        state=original_devices()
        with (QUEUE/'samples.jsonl').open('a') as file:
            print(json.dumps(dict(time=time.time(),devices=state)),file=file)
        return state

    def disk():
        for count in range(4):
            try:
                return inspect_disk()
            except subprocess.CalledProcessError as exc:
                if count==3 or exc.cmd[0]!='du':
                    raise
                obj.announce('resample_disk',attempt=count+1)
                time.sleep(.1)
    obj.devices=devices
    obj.disk=disk
    # At this handoff accumulated cost is < 60 GPU h. This isolated
    # development job has an additional 2 h cap, checked below.
    def hours(records,now):
        total=elapsed_hours(records,now)
        if total>=1.99:
            (obj.CONTROL/'stop').touch()
        return total
    obj.elapsed_hours=hours
    return obj


def end_or_retry(fleet):
    require(not list(fleet.ACTIVE.glob('*.json')),'inspect unfinished children')
    require(not list(fleet.P.glob('*.json')),'unassigned tasks')
    require(not (fleet.CONTROL/'pause').exists(),'paused')


def transfer(fleet):
    """Only after all dev shards have already been assigned, never preempt a live job."""
    control=XR/'fleet/control'
    old=control/'enabled'
    token=control/'deferred-for-reference'
    require(not (control/'pause').exists() and not (control/'stop').exists(),'main queue paused')
    require(not list((XR/'fleet/pending').glob('01-extra-dev*.json')) and
            (R/'control/extra-dev-id').is_file(),'wait for last assigned development job')
    require(not list((XR/'fleet/active').glob('*extra-cal*')),'calibration already underway')
    require(time.time()-(control/'heartbeat').stat().st_mtime<8,'main scheduler')
    require(time.time()-(fleet.CONTROL/'heartbeat').stat().st_mtime<8,'reference scheduler')
    require(old.exists() and not token.exists(),'cannot park main queue')
    with (XR/'fleet/resources.jsonl').open() as file:
        latest=json.loads(file.readlines()[-1])
    require(latest['hours']<60 and latest['used']<60*2**30 and latest['free']>40*2**30,'budget check')
    require(list(fleet.P.glob('*.json')),'nothing queued')
    old.rename(token)
    print('reference handoff',time.time(),flush=True)
    # Observing the next heartbeat avoids a race with a main queue scan.
    switched=time.time()
    while (control/'heartbeat').stat().st_mtime<=switched:
        require(time.time()-switched<12,'main scheduler failed')
        time.sleep(.1)
    (fleet.CONTROL/'enabled').touch()


def restore(fleet):
    control=XR/'fleet/control'
    token=control/'deferred-for-reference'
    old=control/'enabled'
    if token.exists():
        require(not old.exists() and not list(fleet.P.glob('*.json')),'handoff under load')
        require(not (fleet.CONTROL/'pause').exists(),'inspect interrupted assignments')
        # All remaining work has a bound child. The main dispatcher rechecks
        # UUID, every active PID and memory before taking each released GPU.
        token.rename(old)
        print('all references assigned, resumed main dispatch',time.time(),flush=True)


if __name__=='__main__':
    fleet=active_fleet()
    fleet.init()
    task=sys.argv[1]
    if task=='watch':
        fleet.serve()
    elif task=='retry':
        fleet.retry(sys.argv[2])
    elif task=='status':
        print({d.name:len(list(d.glob('*.json*'))) for d in
               (fleet.P,fleet.ACTIVE,fleet.DONE,fleet.FAILED)})
        print('gpu_hours',elapsed_hours(fleet.past(),time.time()))
    elif task=='give-back':
        restore(fleet)
    else:
        raise ValueError(task)
