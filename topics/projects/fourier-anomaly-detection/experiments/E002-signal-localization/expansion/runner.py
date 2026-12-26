"""One trusted coordinator. The worker receives only anonymous RGB keys and geometry."""
from __future__ import annotations
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from signalops.dispatch import (Service, POOL, SHM, META, STAGES, devices, check_gpu, query,
                                reserve, attempt_job, active, completed)
from signalops.provenance import (ARMS, HERE, ROOT, PLAN_SHA, capture, checked, digest, read, write,
                                  sha, elapsed, t0, stamp, new_id)
from .catalog import OPS, OUTPUTS, TIMERS, DIAGNOSTIC_PAIRS, contrasts, permission
from .prepare import BASE, CUDA

STUDY = STAGES/'extension'
LOCK = STUDY/'lock.json'
CORE = ('__init__.py','modes.py','background.py','structures.py','bank.py','catalog.py',
        'nearest.cu','prepare.py','worker.py','pilot.py')
ESTIMATE = dict(RPCA=1300,VMD=550,BEMD=250,OSCFAR=200,GoDec=130,MCA=110,LogGabor=90,
                K4Near=100,K16Near=260,K16Dir=70,K16Scale=70,K4Dir=70,K4Scale=70,
                LineNFA=60,RegionNFA=45,Notch=30,Lattice=50,BlockPC=60,Q14=60,Q18=20)


def snapshot(label):
    snap = capture(label)
    destination = ROOT/'source'/label
    for f in sorted((HERE/'expansion').rglob('*')):
        if f.suffix in ('.py','.cu','.md','.sh'):
            rel = f.relative_to(HERE)
            (destination/rel).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(f,destination/rel)
            snap['files'][str(rel)] = sha(destination/rel)
    snap['source'] = digest(snap['files'])
    write(destination/'fingerprints.json',snap['files'])
    return snap


def inputs():
    audit = read(META/'audit.json')
    check = read(META/'prepared.json')
    pool = read(META/'pool.json')
    pixels = read(META/'pixels.json')
    assert check['inputs']==sha(META/'audit.json') and check['source']==sha(HERE/'expansion/prepare.py')
    assert audit['base']==BASE.name and audit['pool']==digest(pool)
    assert audit['cfg']==digest(read(META/'inputs.json')) and audit['roster']==digest(read(ROOT/'private/roster.json'))
    assert check['decoded']==digest(pixels) and check['count']==len(pixels)==694
    assert set(pixels)=={u for s in pool.values() for u in s['queries']+s['cal']+s['bank']}
    assert all(len(s['bank'])==16 and len(s['cal'])>=19 for s in pool.values())
    return pool,pixels


def protocol():
    checked(HERE/'PLAN.md',PLAN_SHA)
    checked(ROOT/'build/integrals.so',CUDA)
    checked(META/'pip.freeze','f6e5a21449900e55e4971ad066c62942b42a287b263d1635120c2080822f4038')
    checked(META/'anonymous.key',read(META/'inputs.json')['key_sha256'])
    old = read(checked(BASE/'stages/P2b/accepted.json','4243c2cbb156ae5f1ecc5fa039941511cc52a0c7002146e0f53879813b6f8dac'))
    assert old['status']=='passed'
    shared = read(BASE/'stages/P0/protocol.json')
    assert digest(shared)==old['protocol']
    for name,fp in shared['implementation'].items():
        checked(HERE/'signalops'/name,fp)
    pool,pixels = inputs()
    return dict(plan=PLAN_SHA,parent=BASE.name,parent_protocol=old['protocol'],
                input_audit=sha(META/'audit.json'),prepared=sha(META/'prepared.json'),
                implementation={name:sha(HERE/'expansion'/name) for name in CORE},
                code={str(f.relative_to(HERE)):sha(f) for f in sorted((HERE/'signalops').glob('*.py'))},
                builds={f:sha(ROOT/'build'/f) for f in ['integrals.so','nearest.so']},
                versions=sha(META/'pip.freeze'),runtime=[sha(HERE/p) for p in ('run.sh','reserve.sh')],
                solvers=OPS,outputs=OUTPUTS,pairs=list(contrasts()),permissions={m:permission(m) for m in OPS},
                timing=TIMERS,diagnostic_pairs=DIAGNOSTIC_PAIRS,arms=ARMS,groups=['normal','tiny'],max_groups=8,all_lights=True,
                calibration='strict > ceil(.95*(n+1)) kth per class, scale, response and reference setting',
                timing_order=[1,-1,1,-1],warmup=5,primary=10,areas=[10,5,20],hot_per_mille=10,
                gate_per_mille=1,bootstrap=2000,seed=42,unit='scene/object within class and stratum',
                independent=True,confirm=False,selection=False,
                observation='dev only, no model predictions, normal training bank, separate cal')


def lock(tests):
    assert not LOCK.exists()
    assert ' passed' in tests.read_text() and 'failed' not in tests.read_text()
    value = protocol()
    label = new_id()
    snap = snapshot(label)
    write(LOCK,dict(hash=digest(value),protocol=value,source=snap,tests=str(tests),
                    test_sha=sha(tests),id=label,at=stamp()))
    print('solver lock',label,digest(value),len(OPS),'operators',len(OUTPUTS),'maps',flush=True)


def verify():
    entry = read(LOCK)
    checked(entry['tests'],entry['test_sha'])
    assert entry['hash']==digest(entry['protocol'])==digest(protocol())
    return entry['hash']


def plans(kind):
    return read(STUDY/(kind+'-plan.json'))


def require(kind):
    cert = read(STUDY/(kind+'-accepted.json'))
    assert cert['status']=='passed' and cert['protocol']==verify()
    assert cert['plan']==sha(STUDY/(kind+'-plan.json'))
    return cert


def pilot_costs():
    require('pilot')
    results = {}
    for j in plans('pilot'):
        assert completed_metadata(j)
        r = read(active(j)/'pilot.json')
        times = [t for t in r['trials'] if not t['constant']]
        elapsed_ms = times[-1]['runs'][0]['ms']
        results[j['op']] = max(float(elapsed_ms),0.1)
    assert set(results)==set(OPS)
    return results


def plan(kind):
    proto = verify()
    jobs = []
    pool,pixels = inputs()
    if kind=='pilot':
        for m in OPS:
            cases = [[213,159,True,1],[371,504,False,2],[728,609,False,1],[2448,2048,False,1]]
            if permission(m)<=1 or m.endswith(('Near','Wiener','Dir')):
                cases.append([4224,1056,False,1])
            req = dict(op=m,protocol=proto,synthetic=cases)
            jobs.append(dict(op=m,cat='synthetic',arm='-',ref='-',methods=OPS[m]['outputs'],
                             request=req,kind=kind,smoke=True,cost=ESTIMATE.get(m,10)))
    else:
        ms = pilot_costs()
        timer = kind=='timer'
        if timer:
            seal = require('quality')
            gates = read(checked(STUDY/'thresholds.json',seal['thresholds']))
        groups = TIMERS if timer else {m:s['outputs'] for m,s in OPS.items()}
        for c,s in sorted(pool.items()):
            for arm in ARMS:
                for op,names in groups.items():
                    k = permission(names[0])
                    assert all(permission(OUTPUTS[name])==k for name in names)
                    support = [] if timer else s['cal']
                    queries = s['timed'] if timer else s['queries']
                    refs = s['bank'][:k]
                    def key(u):
                        v = pixels[u]
                        return dict(uid=u,rgb=v['rgb'],effective=v['shapes'][arm]['rgb'])
                    uids = queries+support+refs
                    assert len(set(uids))==len(uids)
                    dims = {(pixels[u]['shapes'][arm]['width'],pixels[u]['shapes'][arm]['height']) for u in uids}
                    size, = dims
                    req = dict(protocol=proto,op=op,arm=arm,size=list(size),native=[s['width'],s['height']],
                               methods=names,reference=list(map(key,refs)),queries=list(map(key,queries)),
                               support=list(map(key,support)))
                    if timer:
                        req['thresholds'] = {m:gates[c][arm][m] for m in names}
                    mp = math.prod(size)/1e6
                    native = s['width']*s['height']/1e6
                    cost = sum(ms[m] for m in (names if timer else [op]))
                    cost = (cost*max(mp/5,0.15)+len(names)*(native*2+mp*(.25 if timer else 6))+1)
                    cost *= (4*len(queries)+6) if timer else len(queries)+len(support)
                    jobs.append(dict(op=op,cat=c,arm=arm,ref=f'{k}',methods=names,
                                     request=req,kind=kind,smoke=False,cost=cost))
    for j in jobs:
        j['task'] = digest([kind,j['request']])
    assert len(set(j['task'] for j in jobs))==len(jobs)
    if kind=='timer':
        # Assign entire contrasts by synthetic workload only. No outcome-dependent order.
        weights = {(a,g):sum(j['cost'] for j in jobs if j['arm']==a and j['op']==g)
                   for a in ARMS for g in TIMERS}
        load = {i:0 for i in POOL}
        device = {}
        for key,work in sorted(weights.items(),key=lambda item:-item[1]):
            g = min(POOL,key=load.get)
            device[key] = g
            load[g] += work
        for j in jobs:
            j['gpu'] = device[j['arm'],j['op']]
    return sorted(jobs,key=lambda j:-j['cost'])


def completed_metadata(j):
    path = active(j)
    req = read(path/'request.json')
    assert digest([j['kind'],req])==j['task']
    return completed(dict(**j,request=req))


class Anonymous(Service):
    def __init__(self,role,uuid,log,module='expansion.worker'):
        self.log = log
        self.role = role
        before = time.monotonic_ns()
        self.process = subprocess.Popen([sys.executable,'-B','-u','-m',module,role],
                env={**os.environ,'CUDA_VISIBLE_DEVICES':uuid},text=True,stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,stderr=log,bufsize=1,cwd=HERE)
        event = self.response()
        event['spawn_to_ready_ms'] = (time.monotonic_ns()-before)*1e-6
        assert event['gpu']==uuid and self.process.pid==event['pid'] and '3090' in event['device']
        print('ready',role,json.dumps(event),file=log,flush=True)


def launch(kind,jobs,*,study=STUDY,record_source=snapshot,validate=verify,module='expansion.worker'):
    assert POOL==tuple(range(1,8)) and 0 not in POOL
    label = new_id()
    folder = ROOT/'logs'/label
    folder.mkdir()
    clock = t0()
    source = record_source(label)
    meta = [{k:v for k,v in j.items() if k!='request'} for j in jobs]
    write(folder/'plan.json',meta)
    main = study/(kind+'-plan.json')
    if main.exists():
        assert digest(read(main))==digest(meta)
    else:
        write(main,meta)
    queues = {g:queue.Queue() for g in POOL}
    work = queue.Queue()
    # A timing session must be clean end to end. Keep every interrupted attempt
    # and its former acceptance receipt, then remeasure the affected session.
    if kind=='timer':
        for j in jobs:
            if completed(j):
                accepted = active(j).parent/'accepted.json'
                old = read(accepted)
                result = ROOT/'logs'/old['session']/'finish.json'
                if not result.exists() or read(result)['status']!='passed':
                    dst = accepted.with_name('superseded-'+old['attempt']+'.json')
                    assert not dst.exists()
                    accepted.rename(dst)
                    print('repeat incomplete timer session',old['session'],j['task'],flush=True)
    pending = [j for j in jobs if not completed(j)]
    print('session',label,kind,'pending',len(pending),'total',len(jobs),flush=True)
    if not pending:
        return
    for j in pending:
        (queues[j['gpu']] if kind=='timer' else work).put(j)
    SHM.mkdir(exist_ok=True,mode=0o700)
    devs = devices()
    assert len(set(devs.values()))==8
    if kind=='quality':
        need = sorted([math.prod(j['request']['size'])*4*len(j['methods'])*len(j['request']['queries'])
                       for j in pending],reverse=True)[:len(POOL)]
        assert sum(need)+8*1024**3<=shutil.disk_usage(SHM).free
    assert shutil.disk_usage(ROOT).free>12*1024**3
    fp = validate()
    write(folder/'start.json',dict(stage=study.name,kind=kind,start=clock,source=source,
          devices=devs,plan=sha(folder/'plan.json'),protocol=fp,cmd=sys.argv,
          worker='python -B -u -m '+module+' {role}',scorer='python -B -u -m signalops.worker pixel'))
    active_cards = list(POOL) if kind!='timer' else [g for g in POOL if not queues[g].empty()]
    ready = threading.Barrier(len(active_cards)+1,timeout=180)
    failures = []
    failed_tasks = []
    def run_gpu(g):
        services = []
        start = t0()
        with (folder/f'gpu{g}.log').open('w') as log:
            try:
                check_gpu(devs[g],[])
                services.append(Anonymous(kind,devs[g],log,module))
                if kind=='quality':
                    services.append(Service('pixel',devs[g],log))
                check_gpu(devs[g],[s.process.pid for s in services])
                ready.wait()
                while True:
                    try:
                        j = (queues[g] if kind=='timer' else work).get_nowait()
                    except queue.Empty:
                        break
                    try:
                        attempt_job(j,g,devs[g],services,label)
                    except Exception:
                        failed_tasks.append([g,j['op'],j['task'],traceback.format_exc()])
                        write(folder/(j['task']+'.error.json'),failed_tasks[-1])
                        print('FAILED',g,j['op'],j['cat'],j['arm'],failed_tasks[-1][-1],flush=True)
                        raise
            except BaseException:
                ready.abort()
                failures.append([g,traceback.format_exc()])
                print('interrupted GPU',g,failures[-1][1],flush=True)
            finally:
                for s in services:
                    s.close()
                write(folder/f'gpu{g}.json',dict(gpu=g,uuid=devs[g],**elapsed(start)))
    stopped = threading.Event()
    def monitor():
        with (folder/'gpu-processes.jsonl').open('w') as log:
            while not stopped.is_set():
                try:
                    print(json.dumps(dict(at=time.time(),utc=stamp(),
                        devices=query('--query-gpu=index,uuid,memory.used,utilization.gpu,temperature.gpu'),
                        pids=query('--query-compute-apps=gpu_uuid,pid,used_memory'))),file=log,flush=True)
                except Exception:
                    print(json.dumps(dict(at=time.time(),error=traceback.format_exc())),file=log,flush=True)
                stopped.wait(10)
    watcher = threading.Thread(target=monitor,daemon=True)
    watcher.start()
    status = 'failed'
    try:
        reserve('check')
        reserve('stop')
        with ThreadPoolExecutor(max_workers=len(active_cards)) as workers:
            runs = [workers.submit(run_gpu,g) for g in active_cards]
            try:
                ready.wait()
            except threading.BrokenBarrierError:
                print('device initialization failed',flush=True)
            # Only a released card is reclaimed by the user's idle-card supervisor.
            reserve('start')
            for run in runs:
                run.result()
        if failures or not work.empty() or not all(completed(j) for j in jobs):
            raise RuntimeError(f'incomplete {kind}, {len(failures)} failures, {work.qsize()} pending')
        status = 'passed'
    finally:
        stopped.set()
        watcher.join()
        reserve('start')
        write(folder/'finish.json',dict(status=status,failures=failures,failed_tasks=failed_tasks,**elapsed(clock)))
        print('session finished',label,status,elapsed(clock),flush=True)


def accept(kind, **fields):
    write(STUDY/(kind+'-accepted.json'),dict(status='passed',kind=kind,protocol=verify(),
          at=stamp(),plan=sha(STUDY/(kind+'-plan.json')),**fields))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode',choices=['lock','pilot','quality','timer'])
    ap.add_argument('--tests',type=Path)
    ap.add_argument('--check',action='store_true')
    args = ap.parse_args()
    with (ROOT/'dispatch.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=='lock':
            return lock(args.tests)
        jobs = plan(args.mode)
        print(len(jobs),'jobs',sum(len(j['methods']) for j in jobs),'method cells',flush=True)
        if not args.check:
            launch(args.mode,jobs)
            if args.mode=='pilot':
                for j in jobs:
                    record = read(active(j)/'pilot.json')
                    assert record['op']==j['op'] and record['protocol']==j['request']['protocol']
                    assert len(record['trials'])==len(j['request']['synthetic'])
                accept('pilot',n=len(jobs))


if __name__=='__main__':
    main()
