"""Effective continuation authorization. Existing run receipts are never relabelled."""
from datetime import datetime
from pathlib import Path
import fcntl
import os
import subprocess
import time

import common6 as c

DIR=Path(__file__).resolve().parent
SOURCE=DIR/'current.json'
GUARD=c.load(SOURCE)
AUTH=c.hashfile(SOURCE)
END=datetime.fromisoformat(GUARD['stop_utc'].replace('Z','+00:00')).timestamp()
c.require(END==datetime.fromisoformat(GUARD['local_target']).timestamp()
          and GUARD['host']=='gpu41' and GUARD['max_gpus']==8 and GUARD['require_free_device']
          and all(GUARD[k] is None for k in ('gpu_hours','hours_from_first','disk_gib')),
          'wrong operating scope')


def allocate(tag,parents=(),**cfg):
    """Register new evidence under the current authorization and validate old runs in place."""
    c.require(tag==Path(tag).name and c.hashfile(SOURCE)==AUTH,'unexpected authorization change')
    ctl=c.R/'control'
    with (ctl/'registry.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        base=dict(tag=tag,plan=c.PLAN,parents=list(parents),scope=cfg)
        marker=ctl/(tag+'-id')
        if marker.exists():
            path=c.run_dir(tag)
            rec=c.load(path/'config.json')
            c.require(c.encode({k:rec[k] for k in base})==c.encode(base) and path.name==rec['run'],
                      'changed run '+tag)
            if 'authorization' in rec:
                c.require(rec['authorization']==AUTH and rec['budgets']==GUARD,'scope drift')
            return path
        run=subprocess.check_output([os.environ['TP'],'-B','tools/register_run.py',
                                    '--new-id','--host',GUARD['host']],cwd=c.ROOT,text=True).strip()
        path=c.R/'runs'/run
        path.mkdir(parents=True)
        c.put(path/'config.json',dict(**base,budgets=GUARD,authorization=AUTH,run=run,
                                      created=time.time()),pretty=True)
        with marker.open('x') as stream:
            print(run,file=stream)
        return path


def install():
    # The scientific archive verifies its original scope. Only new run registration changes.
    c.allocate=allocate
