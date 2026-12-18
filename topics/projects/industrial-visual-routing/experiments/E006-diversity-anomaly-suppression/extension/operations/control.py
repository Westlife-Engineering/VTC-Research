"""E006 execution under the current authorization. Older receipts remain immutable."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import runpy
import shutil
import socket
import sys
import time
import traceback

from context import AUTH, BASE, END, GUARD, HERE, ROOT, SCOPES, charges, install, setup, sources, stop
from common6 import R, load, put, require

SPACE_FLOOR=10*2**30  # real bytes left on the shared filesystem, independent of per-study usage


def halt(now,free,requested):
    return requested or now>=END-120 or free<SPACE_FLOOR


def lockfile(path,blocking=False):
    fp=path.open('a')
    try:
        fcntl.flock(fp,fcntl.LOCK_EX|(0 if blocking else fcntl.LOCK_NB))
    except BaseException:
        fp.close()
        raise
    return fp


def pending_slots(slots):
    return {int(load(d/'start.json')['physical']):d for d in slots if not (d/'end.json').exists()}


class Handoff:
    """A running dispatcher finishes its own active shards, one card at a time."""
    def __init__(self,f,adopt):
        self.f=f
        self.enabled=f.CONTROL/'enabled'
        self.moved=None
        self.takeover=lockfile(f.F/'current.lock')
        self.old=[]
        self.owned=None
        self.sent=None
        try:
            self.owned=lockfile(f.F/'scheduler.lock')
        except BlockingIOError:
            require(adopt,'already scheduled')
        if self.owned:
            require(not adopt and not list(f.ACTIVE.glob('*.json')) and
                    not pending_slots(f.SLOTS.glob('g*-*')),'unexpected active work')
            return
        beat=f.CONTROL/'heartbeat'
        require(not any((f.CONTROL/v).exists() for v in ('pause','stop')) and
                time.time()-beat.stat().st_mtime<15,'inspect previous dispatcher')
        if self.enabled.exists():
            self.moved=self.enabled.with_name('drain-'+str(time.time_ns()))
            self.enabled.rename(self.moved)
        # Two complete scans after disabling the previous consumer.
        deadline=time.time()+35
        observed=beat.stat().st_mtime_ns
        beats=0
        while beats<2:
            time.sleep(.2)
            current=beat.stat().st_mtime_ns
            if current>observed:
                observed=current
                beats+=1
            require(time.time()<deadline,'waiting for previous watcher')
        self.old=list(f.SLOTS.glob('g*-*'))
        open_slots=pending_slots(self.old)
        require(len(open_slots)==sum(not (d/'end.json').exists() for d in self.old),'duplicate GPU')
        f.announce('start_handoff',running=sorted(open_slots),enabled=bool(self.moved),authorization=AUTH)

    def advance(self):
        if self.owned:
            return {}
        f=self.f
        waiting=pending_slots(self.old)
        if waiting:
            return waiting
        # The previous loop now has no live children and reads the ordinary stop marker.
        if self.sent is None:
            self.sent=time.time()
            put(f.CONTROL/'stop',dict(retire_scheduler=AUTH,time=self.sent))
        try:
            self.owned=lockfile(f.F/'scheduler.lock')
        except BlockingIOError:
            require(time.time()-self.sent<30,'old scheduler did not exit')
            return {}
        flag=f.CONTROL/'stop'
        require(load(flag)==dict(retire_scheduler=AUTH,time=self.sent),'unknown stop request')
        flag.rename(f.CONTROL/('retired-'+str(time.time_ns())))
        if self.moved:
            require(not self.enabled.exists(),'two consumers')
            self.moved.rename(self.enabled)
        f.announce('handoff_complete',authorization=AUTH)
        return {}

    def accepting(self):
        return self.enabled.exists() or (not self.owned and self.moved is not None)


def predecessor(name):
    """Serial queues consume signed products. The primary/P5 rolling handoff is separate."""
    if name=='wide':
        from wide_fleet import ready
        require(ready(),'check both groups of accepted results')
    elif name=='expanded_normal':
        from en_fleet import wide_ready
        require(wide_ready(),'check P10 release')
    elif name=='site_intervention':
        from site_fleet import predecessor_release
        require(predecessor_release() is not None,'check P16 evidence')
    elif name=='spatial_coverage':
        from wc_fleet import predecessor_release
        require(predecessor_release() is not None,'check P17 evidence')


def serve(name,adopt=False):
    f=setup(name)
    predecessor(name)
    f.init()
    require(socket.gethostname().split('.')[0]==GUARD['host'],'wrong host')
    initial=f.devices()
    require(len(initial)==GUARD['max_gpus'],'GPU count')
    if not (f.F/'inventory.json').exists():
        put(f.F/'inventory.json',initial)
    identity={int(k):v['uuid'] for k,v in load(f.F/'inventory.json').items()}
    require(identity=={g:v['uuid'] for g,v in initial.items()},'GPU inventory changed')
    handoff=Handoff(f,adopt)
    f.announce('watch_current',inventory=identity,authorization=AUTH,scope=GUARD,sources=sources())
    running={}
    previous={}
    last_ok=time.time()
    next_disk=next_log=0.
    while True:
        try:
            waiting=handoff.advance()
            now=time.time()
            for g,slot in list(running.items()):
                if slot['proc'].poll() is not None:
                    f.reap(slot)
                    del running[g]
                else:
                    f.settle(slot)
            busy=set(waiting)|set(running)
            require(not set(waiting)&set(running) and len(busy)<=GUARD['max_gpus'],'overlap')
            if now>=next_disk:
                current,free=f.disk()
                peak=f.F/'peak.json'
                if not peak.exists() or load(peak)['bytes']<current:
                    tmp=f.F/f'peak-{time.time_ns()}.json'
                    tmp.write_text(json.dumps(dict(bytes=current,time=now)))
                    tmp.replace(peak)
                next_disk=now+25
            free=shutil.disk_usage(R).free
            closing=halt(now,free,stop(f,now))
            pause=(f.CONTROL/'pause').exists() or not handoff.accepting()
            inventory={}
            if not closing:
                try:
                    dev=f.devices()
                    require(identity=={g:v['uuid'] for g,v in dev.items()},'GPU changed')
                    last_ok=time.time()
                    inventory=dev
                    with (f.F/'samples.jsonl').open('a') as out:
                        print(json.dumps(dict(time=time.time(),devices=dev)),file=out)
                except Exception as error:
                    f.announce('inventory_unavailable',reason=str(error))
                    pause=True
                    closing=time.time()-last_ok>30
            for g,d in inventory.items():
                if previous.get(g)!=d['pids']:
                    f.announce('process_change',gpu=g,pids=d['pids'],free=d['free'])
                previous[g]=d['pids']
                if g in running and set(d['pids'])-{running[g]['proc'].pid}:
                    f.interrupted(running[g],'concurrent user')
            (f.CONTROL/'heartbeat').touch()
            (f.CONTROL/'current-heartbeat').touch()
            keys=sorted(k.name for k in f.P.glob('*.json'))
            if now>=next_log:
                stamp=dict(time=now,authorization=AUTH,hours=charges(name,now),
                           wall=(now-min(load(d/'start.json')['start'] for d in (R/'fleet/slots').glob('g*-*')))/3600.,
                           used=current,free=free,queue=len(keys),draining=sorted(waiting),
                           active={g:s['key'] for g,s in running.items()},pause=pause,stop=closing)
                with (f.F/'resources.jsonl').open('a') as out:
                    print(json.dumps(stamp),file=out)
                next_log=now+15
            if closing:
                for slot in running.values():
                    f.interrupted(slot,'explicit stop, end of authorization, missing telemetry or low free disk')
                if not running and not waiting:
                    f.announce('shutdown',hours=charges(name,time.time()),remaining=len(keys),free=free)
                    return
            else:
                for g,slot in running.items():
                    if slot['key'] is None and not (slot['dir']/'exit').exists():
                        if keys and not pause and 'stopping' not in slot:
                            f.send(slot,keys.pop(0))
                        elif pause or now-slot['idle_since']>5:
                            f.retire(slot)
                if not pause and keys:
                    for g,d in inventory.items():
                        if g not in busy and f.is_free(d):
                            child=f.spawn(g,d,keys[0])
                            if child:
                                running[g]=child
                                keys.pop(0)
                            if not keys:
                                break
            time.sleep(.75 if running or keys or not handoff.owned else 2.)
        except Exception:
            traceback.print_exc()
            (f.CONTROL/'pause').touch()
            f.announce('scheduler_error',details=traceback.format_exc()[-500:])
            time.sleep(2.)


def launch(argv):
    """Use this entry for the still-sealed producers. Only the new evidence metadata changes."""
    install()
    path=Path(argv[0]).resolve()
    require(BASE in path.parents and path.suffix=='.py','only E006 extension studies')
    sys.path.insert(0,str(path.parent))
    sys.argv=[str(path),*argv[1:]]
    print('authorization',AUTH,GUARD,flush=True)
    runpy.run_path(str(path),run_name='__main__')


if __name__=='__main__':
    if sys.argv[1:2]==['run']:
        launch(sys.argv[2:])
    else:
        ap=argparse.ArgumentParser()
        ap.add_argument('action',choices=('watch','adopt','check'))
        ap.add_argument('queue',choices=tuple(SCOPES))
        args=ap.parse_args()
        if args.action=='check':
            f=setup(args.queue)
            print(GUARD,f.F,charges(args.queue,time.time()),sources())
        else:
            serve(args.queue,args.action=='adopt')
