"""gpu41 E006 dispatch. One persistent process per physical GPU, sealed jobs only.

Runs in a dedicated tmux window. No CUDA import in the scheduler. Resource accounting
includes loading, waiting for a handoff, any failed attempt and process teardown.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import sys
import time
import traceback
import uuid

from common6 import GUARD, HERE, R, ROOT, digest, hashfile, load, put, require

F = R / 'fleet'
P = F / 'pending'
DONE = F / 'completed'
ACTIVE = F / 'active'
FAILED = F / 'failed'
SLOTS = F / 'slots'
CONTROL = F / 'control'
WALL = datetime.fromisoformat(GUARD['stop_utc'].replace('Z','+00:00')).timestamp()
PY = os.environ['PY']


def init():
    for p in [P, DONE, ACTIVE, FAILED, SLOTS, CONTROL]:
        p.mkdir(exist_ok=True, parents=True)


def announce(event, **fields):
    payload = dict(time=time.time(), stamp=datetime.now().astimezone().isoformat(timespec='seconds'),
                   event=event, **fields)
    line = json.dumps(payload, allow_nan=False)
    with (F/'events.jsonl').open('a') as f:
        print(line, file=f)
    print(line, flush=True)


def devices():
    def query(flag):
        raw = sp.check_output(['nvidia-smi', flag, '--format=csv,noheader,nounits'],
                              timeout=8, text=True)
        return [[t.strip() for t in row.split(',')] for row in raw.splitlines() if row.strip()]
    units = {}
    for idx, uid, name, total, used, util in query(
            '--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu'):
        require(name.endswith('RTX 3090') and int(idx) in range(8), 'unexpected GPU inventory')
        units[int(idx)] = dict(uuid=uid, used=int(used), util=int(util), free=int(total)-int(used), pids=[])
    for uid, pid in query('--query-compute-apps=gpu_uuid,pid'):
        for entry in units.values():
            if entry['uuid']==uid:
                entry['pids'].append(int(pid))
    require(len(units)==8 and len({d['uuid'] for d in units.values()})==8, 'GPU count')
    return units


def is_free(state):
    # Utilization may cover the previous sampling window after the last PID exits.
    return not state['pids'] and state['free'] >= 23500 and state['used'] <= 800


def elapsed_hours(records, now):
    return sum((r.get('end', now)-r['start'])/3600 for r in records)


def past():
    records = []
    for folder in sorted(SLOTS.glob('g*-*')):
        begin = load(folder/'start.json')
        if (folder/'end.json').exists():
            begin['end'] = load(folder/'end.json')['end']
        records.append(begin)
    return records


def disk():
    used = int(sp.check_output(['du','-sB1',str(R)],text=True).split()[0])
    monitor = (R/'monitor').resolve()
    if monitor != R/'monitor' and monitor.exists():
        used += int(sp.check_output(['du','-sB1',str(monitor)],text=True).split()[0])
    return used, shutil.disk_usage(R).free


def enqueue(key, job):
    """The producer owns gating. Immutable identifiers prevent duplicate dispatch."""
    init()
    require(key.endswith('.json') and key == Path(key).name and len(key)<180, 'bad job id')
    for d in (DONE, ACTIVE, P):
        if (d/key).exists():
            item = load(d/key)
            require(item['job']==job and item['fingerprint']==digest(job), f'changed job {key}')
            return False
    if list(FAILED.glob(key+'.*')):
        return False  # explicit recovery after inspection
    payload = dict(job=job, fingerprint=digest(job), created=time.time())
    put(P/key, payload)
    return True


def retry(key):
    require(Path(key).name==key and not any((d/key).exists() for d in (P,ACTIVE,DONE)), 'duplicate retry')
    failed = sorted(FAILED.glob(key+'.*'))[-1]
    item = load(failed)
    require(item['fingerprint']==digest(item['job']), 'changed failed job')
    put(P/key, dict(item, retry_of=failed.name, created=time.time()))


def send(slot, key):
    src = P/key
    payload = load(src)
    require(digest(payload['job'])==payload['fingerprint'], 'pending payload drift')
    attempts = Path(payload['job']['folder'])/'jobs'/key[:-5]
    require(R in attempts.resolve().parents, 'wrong job output')
    attempts.mkdir(exist_ok=True, parents=True)
    attempt = attempts / f"attempt-{len(list(attempts.glob('attempt-*')))+1:03d}"
    attempt.mkdir()
    src.rename(ACTIVE/key)
    slot['n'] += 1
    slot['key'], slot['attempt'] = key, attempt
    task = dict(payload, key=key, attempt=str(attempt), slot=slot['dir'].name,
                physical=slot['g'], uuid=slot['uuid'])
    put(attempt/'task.json', task)
    put(slot['dir']/f"job-{slot['n']:05d}.json", task)
    announce('assign', gpu=slot['g'], key=key, attempt=attempt.name, slot=slot['dir'].name)


def spawn(g, dev, key):
    """Check both UUID and process list again just before creating the child."""
    state = devices()[g]
    if dev['uuid'] != state['uuid'] or not is_free(state):
        return None
    folder = SLOTS / f'g{g}-{time.time_ns()}'
    folder.mkdir()
    uid = state['uuid']
    cmd = [PY, '-B','-u',str(HERE/'lane6.py'),str(folder)]
    slot = dict(dir=folder, g=g, uuid=uid, n=0, key=None, start=time.time())
    put(folder/'start.json', dict(start=slot['start'], physical=g, uuid=uid, observed=state,
                                  command=cmd, fleet_sha=hashfile(__file__)))
    send(slot, key)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uid, CUDA_DEVICE_ORDER='PCI_BUS_ID')
    with (folder/'lane.log').open('xb') as log:
        proc = sp.Popen(cmd, cwd=ROOT, stdout=log, stderr=sp.STDOUT, env=env, start_new_session=True)
    slot['proc'] = proc
    put(folder/'pid.json', dict(pid=proc.pid))
    announce('launch', gpu=g, uuid=uid, pid=proc.pid, key=key, slot=folder.name)
    return slot


def settle(slot):
    key = slot['key']
    if key is None:
        return True
    attempt = slot['attempt']
    if (attempt/'done.json').exists():
        marker = load(attempt/'done.json')
        require(load(ACTIVE/key)['fingerprint']==marker['fingerprint'], 'wrong completion')
        put(DONE/key, dict(load(ACTIVE/key), attempt=str(attempt), sha256=hashfile(attempt/'done.json')))
        (ACTIVE/key).unlink()
        announce('complete', gpu=slot['g'], key=key, seconds=marker['end']-marker['start'])
        slot['key'] = None
        slot['idle_since'] = time.time()
        return True
    return False


def interrupted(slot, reason):
    # Terminate only the exact process that this Python parent launched.
    if slot['proc'].poll() is None and 'stopping' not in slot:
        announce('stop_own_process', gpu=slot['g'], key=slot['key'], reason=reason)
        slot['proc'].terminate()
        slot['stopping'] = time.time()
    elif slot['proc'].poll() is None and time.time()-slot['stopping']>15:
        slot['proc'].kill()


def retire(slot):
    if not (slot['dir']/'exit').exists():
        (slot['dir']/'exit').touch()


def reap(slot):
    rc = slot['proc'].returncode
    end = time.time()
    put(slot['dir']/'end.json', dict(rc=rc, end=end, jobs=slot['n']))
    done = settle(slot)
    if not done:
        key = slot['key']
        (ACTIVE/key).rename(FAILED/(key+'.'+str(time.time_ns())))
        announce('failed', gpu=slot['g'], key=key, rc=rc, attempt=str(slot['attempt']))
        # Pause new assignments on failures; other active jobs may finish.
        (CONTROL/'pause').touch()
    announce('release', gpu=slot['g'], slot=slot['dir'].name, rc=rc, seconds=end-slot['start'])
    return dict(start=slot['start'], end=end)


def serve():
    init()
    require(socket.gethostname().split('.')[0]=='gpu41', 'authorized host only')
    lock = (F/'scheduler.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    running, finished = {}, past()
    require(all('end' in r for r in finished) and not list(ACTIVE.glob('*.json')),
            'inspect existing lanes before restarting')
    installed = hashfile(__file__)
    inventory = devices()
    if not (F/'inventory.json').exists():
        put(F/'inventory.json', inventory)
    identity = {int(k):d['uuid'] for k,d in load(F/'inventory.json').items()}
    announce('watch', fleet=installed, inventory=identity, cap=GUARD)
    previous = {}
    next_log = next_disk = 0
    notice = False
    lost_since = None
    while True:
        try:
            now = time.time()
            for g, slot in list(running.items()):
                if slot['proc'].poll() is not None:
                    finished.append(reap(slot))
                    del running[g]
                else:
                    settle(slot)
            records = finished+list(running.values())
            used = elapsed_hours(records, now)
            wall = (now-min(r['start'] for r in records))/3600 if records else 0.
            if now >= next_disk:
                current, free = disk()
                peak = max(current, load(F/'peak.json')['bytes'] if (F/'peak.json').exists() else 0)
                if current == peak:
                    temp = F/'peak-tmp.json'
                    temp.write_text(json.dumps(dict(bytes=peak, time=now)))
                    temp.replace(F/'peak.json')
                next_disk = now + 20
            if not notice and (used >= 120 or current > 75*2**30 or wall>=22.5):
                announce('budget_warning', hours=used, wall=wall, bytes=current)
                notice = True
            stop = ((CONTROL/'stop').exists() or now > WALL - 120 or wall >= 29.95
                    or used >= 159.85 or current > 94*2**30 or free < 10*2**30)
            pause = ((CONTROL/'pause').exists() or not (CONTROL/'enabled').exists())
            inventory = {}
            if not stop:
                try:
                    observed = devices()
                    require(all(v['uuid']==identity[g] for g,v in observed.items()), 'GPU changed')
                    inventory, lost_since = observed, None
                except Exception as exc:
                    if lost_since is None:
                        lost_since = now
                        announce('inventory_unavailable', reason=str(exc))
                    pause = True
                    if now-lost_since > 30:
                        stop = True
            for g, dev in inventory.items():
                if previous.get(g) != dev['pids']:
                    announce('process_change', gpu=g, pids=dev['pids'], free=dev['free'])
                previous[g] = dev['pids']
                if g in running and set(dev['pids']) - {running[g]['proc'].pid}:
                    interrupted(running[g], 'concurrent user')
            # One 32-image product library takes less than 1 GiB. Leave room for eight writers.
            if current > 85*2**30:
                pause = True
            (CONTROL/'heartbeat').touch()
            keys = sorted(x.name for x in P.glob('*.json'))
            if now >= next_log:
                state = dict(time=now, hours=used, wall=wall, used=current, free=free,
                             queue=len(keys), active={g:s['key'] for g,s in running.items()},
                             pause=pause, stop=stop)
                with (F/'resources.jsonl').open('a') as fp:
                    print(json.dumps(state),file=fp)
                next_log = now + 15
            if stop:
                for slot in running.values():
                    interrupted(slot,'stop requested or budget limit')
                if not running:
                    announce('shutdown', hours=used, remaining=len(keys))
                    return
            else:
                for g, slot in running.items():
                    if slot['key'] is None and not (slot['dir']/'exit').exists():
                        if keys and not pause and 'stopping' not in slot:
                            send(slot, keys.pop(0))
                        elif pause or now - slot['idle_since'] > 5:
                            retire(slot)
                if not pause and keys:
                    for g, dev in inventory.items():
                        if g not in running and is_free(dev):
                            slot = spawn(g, dev, keys[0])
                            if slot:
                                running[g]=slot
                                keys.pop(0)
                            if not keys:
                                break
            time.sleep(.8 if running or keys else 2)
        except Exception:
            traceback.print_exc()
            (CONTROL/'pause').touch()
            announce('scheduler_error', details=traceback.format_exc()[-500:])
            time.sleep(2)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('cmd',choices=['watch','retry','status'])
    ap.add_argument('key',nargs='?')
    args=ap.parse_args()
    if args.cmd=='watch':
        serve()
    elif args.cmd=='retry':
        retry(args.key)
    else:
        init()
        print({p.name:len(list(p.glob('*.json*'))) for p in (P,ACTIVE,DONE,FAILED)})
        print('active', sorted(p.name for p in ACTIVE.iterdir()))
        print('failed', sorted(p.name for p in FAILED.iterdir()))
        print('GPU hours',elapsed_hours(past(),time.time()))

