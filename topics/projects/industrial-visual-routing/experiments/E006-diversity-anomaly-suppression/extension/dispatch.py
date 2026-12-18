"""An isolated instance of the measured GPU41 dispatcher for E006 extension jobs."""
from pathlib import Path
import importlib.util
import json
import os
import subprocess
import sys
import time

from common6 import HERE, R, csv_rows, load, require
from fleet6 import elapsed_hours

DIR = Path(__file__).resolve().parent
RUN = R/'extension'
ORIGINAL = float(csv_rows(HERE/'results/gpu_summary.csv')[0]['gpu_hours'])


def preparation(now):
    intervals = []
    for tag in ('replay','support'):
        for f in sorted((RUN/tag).glob('*/start.json')):
            v = load(f)
            end = f.parent/'end.json'
            intervals.append(dict(start=v['start'],end=load(end)['end'] if end.exists() else now))
    return elapsed_hours(intervals,now)


def isolate():
    # A private module instance keeps all read paths to historical fleet6 (notably
    # contract6.DONE and its elected normal feature libraries) unchanged.
    spec=importlib.util.spec_from_file_location('extension_scheduler', HERE/'fleet6.py')
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    obj.HERE=DIR
    obj.F=RUN/'fleet'
    for key in ('P','DONE','ACTIVE','FAILED','SLOTS','CONTROL'):
        setattr(obj,key,obj.F/getattr(obj,key).name)
    original_query=obj.devices
    def with_samples():
        state=original_query()
        with (obj.F/'samples.jsonl').open('a') as fp:
            print(json.dumps(dict(time=time.time(),devices=state)),file=fp)
        return state
    if __name__=='__main__' and sys.argv[1:]==['watch']:
        obj.devices=with_samples
    inspect_disk=obj.disk
    def disk_with_retries():
        # A concurrent atomic publish can remove a temporary name while du
        # traverses it. Never use a partial total, retry the full measurement.
        for count in range(4):
            try:
                return inspect_disk()
            except subprocess.CalledProcessError as error:
                if count==3 or error.cmd[0]!='du':
                    raise
                obj.announce('resample_disk',attempt=count+1)
                time.sleep(.1)
    obj.disk=disk_with_retries
    obj.elapsed_hours=lambda records,now: ORIGINAL+preparation(now)+elapsed_hours(records,now)
    return obj


fleet=isolate()

if __name__=='__main__':
    fleet.init()
    action=sys.argv[1]
    if action=='watch':
        fleet.serve()
    elif action=='retry':
        fleet.retry(sys.argv[2])
    elif action=='status':
        print({p.name:len(list(p.glob('*.json*'))) for p in (fleet.P,fleet.ACTIVE,fleet.DONE,fleet.FAILED)})
        now=time.time()
        print('hours first,preparation,extension',ORIGINAL,preparation(now),elapsed_hours(fleet.past(),now))
    else:
        raise ValueError(action)
