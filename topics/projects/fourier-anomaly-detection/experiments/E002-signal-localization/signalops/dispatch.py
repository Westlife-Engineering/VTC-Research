"""Trusted task planner and GPU allocation; each service only sees one physical UUID."""
from __future__ import annotations
import argparse
import fcntl
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .provenance import (ROOT, HERE, ARMS, BASE, read, write, sha, digest, canonical, checked,
                         capture, stamp, t0, elapsed, new_id)
from .catalog import invariants, catalog, suite, timing_suite
from .prepare import manifest
from .pixels import sealed_predictions

STAGES=ROOT/'stages'
TASKS=ROOT/'tasks'
META=ROOT/'meta'
POOL=tuple(range(1,8))
# One physical GPU per resolution x observation-permission comparison,
# constant across datasets, classes, repeats and stages. The two L groups
# are short and use the same GPU, one after the other.
TIMING_GPU={'LQ':1,'LR':1,'MQ':2,'MR':3,'HQ':4,'HR':5,'NQ':6,'NR':7}
SHM=Path('/dev/shm')/('fad-e002-'+ROOT.name)


def query(*args):
    return subprocess.check_output(['nvidia-smi',*args,'--format=csv,noheader,nounits'],text=True).strip()


def devices():
    return {int(i):uuid for i,uuid in (line.split(', ') for line in query('--query-gpu=index,uuid').splitlines())}


def check_gpu(uuid,pids):
    rows=query('--query-compute-apps=gpu_uuid,pid,used_memory')
    others={int(p) for u,p,_ in (r.split(', ') for r in rows.splitlines()) if u==uuid}
    if others!=set(pids):
        raise RuntimeError(f'GPU {uuid} unexpected processes {others}, expected {set(pids)}')


def reserve(mode):
    subprocess.run([str(HERE/'reserve.sh'),mode],check=True)


def verify_lock():
    freeze=read(STAGES/'P2b/freeze.json')
    lock=read(checked(STAGES/'P2b/candidate-lock.json',freeze['lock_sha']))
    assert digest(invariants())==freeze['protocol']
    assert freeze['p2b']==sha(STAGES/'P2b/accepted.json')
    assert digest(read(META/'inputs.json')['stages']['P3'])==freeze['confirmation_ids']
    assert freeze['statistics']==sha(HERE/'signalops/statistics.py')
    for name,fp in freeze['pipeline'].items():
        checked(HERE/'signalops'/name,fp)
    from .statistics import frozen_comparisons
    assert lock['confirmation_independence'] and lock['m']==len(frozen_comparisons(lock))
    assert lock['run_methods']=={a:suite('P3',a,'main',lock) for a in ARMS}
    return lock


def gate(stage):
    frozen=read(STAGES/'P0/accepted.json')
    assert frozen['protocol']==digest(invariants()),'P0 protocol, dataset, environment or frontend changed'
    before={'P1':'P0','P2a':'P1','P2b':'P2a','P3':'P2b'}[stage]
    status=read(STAGES/before/'accepted.json')
    assert status['status']=='passed' and status['protocol']==frozen['protocol']
    if stage=='P3':
        return verify_lock()


def p0(tests):
    ids,cfg=manifest()
    assert digest(cfg)==digest(read(META/'inputs.json'))==read(META/'dev-verified.json')['config']
    check=read(META/'dev-pixels.json')
    assert digest(check)==read(META/'dev-verified.json')['decoded']
    assert all(check[u]['rgb']==ids[u]['rgb_sha256'] and set(check[u]['shapes'])==set(ARMS) for u in check)
    assert ' passed' in tests.read_text() and 'failed' not in tests.read_text()
    spec=invariants()
    assert len(spec['catalog']['base'])==32 and len(set((a,m) for a in ARMS for m in spec['catalog']['base']))==128
    p=STAGES/'P0'
    attempt=new_id()
    record=dict(stage='P0',status='passed',protocol=digest(spec),attempt=attempt,
                inputs=sha(META/'inputs.json'),dev_pixels=sha(META/'dev-pixels.json'),
                code=capture(attempt),tests=str(tests),test_sha=sha(tests),
                git=(META/'git-head').read_text().strip(),runtime=ROOT.name,gpu_hours=0,
                parent_from='E001 frozen role and matrix metadata; no model outcomes used for selection')
    write(p/(attempt+'.json'),record)
    write(p/'protocol.json',spec)
    write(p/'accepted.json',record)
    print('P0 passed',attempt,digest(spec),flush=True)


def job_data(stage,kind,c,arm,ref,methods,spec,pixels,protocol,thresholds):
    rarm='M' if ref=='M' else arm
    ruid=spec['refs'][ref if ref in ('ref2','ref3') else 'ref']
    def key(uid,a):
        rec=pixels[uid]
        return dict(uid=uid,rgb=rec['rgb'],effective=rec['shapes'][a]['rgb'])
    def size(uid,a):
        rec=pixels[uid]['shapes'][a]
        return [rec['width'],rec['height']]
    queries=spec['timed'] if kind=='timer' else spec['queries']
    support=spec['cal'] if kind=='quality' and stage!='P1' else []
    req=dict(protocol=protocol,arm=arm,native=[spec['width'],spec['height']],methods=methods,
             detailed=ref=='main' and stage!='P3',repeat=stage=='P1',
             size=size(queries[0],arm),reference_size=size(ruid,rarm),
             reference=key(ruid,rarm) if any(m.startswith('R') for m in methods) else None,
             queries=[key(u,arm) for u in queries],support=[key(u,arm) for u in support])
    if kind=='timer':
        req['thresholds']={m:thresholds[c][arm][m] for m in methods}
    return req


def jobs(stage,kind):
    lock=gate(stage)
    protocol=digest(invariants())
    config=read(META/'inputs.json')
    prefix='confirm' if stage=='P3' else 'dev'
    pixels=read(META/(prefix+'-pixels.json'))
    assert digest(pixels)==read(META/(prefix+'-verified.json'))['decoded']
    early=set(config['stages']['P2a'])
    thresholds=read(STAGES/stage/'thresholds.json') if kind=='timer' else None
    result=[]
    if stage=='P1':
        result.append(dict(cat='synthetic',arm='-',ref='-',methods=[],kind=kind,smoke=True,
                           request={'protocol':protocol,'test':sha(HERE/'signalops/pilot.py')},cost=1e12))
    for c,spec in config['stages'][stage].items():
        for arm in ARMS:
            refs=['main']
            if stage=='P2b' and kind=='quality':
                refs+=['ref2','ref3']+(['M'] if arm!='M' else [])
            for ref in refs:
                if kind=='timer':
                    if stage=='P2b' and c in early:
                        continue
                    methods=timing_suite(stage,arm,lock)
                else:
                    methods=suite(stage,arm,ref,lock)
                    if stage=='P2b' and c in early and ref=='main':
                        methods=sorted(set(methods)-set(suite('P2a',arm)))
                rec=pixels[spec['queries'][0]]['shapes'][arm]
                n=rec['width']*rec['height']*len(spec['queries'])
                # Never retain all maps. Each per-card shard fits 14 GiB of working memory.
                limit=max(1,min(55,(14*1024**3)//(4*n))) if kind=='quality' else len(methods)
                if stage=='P1':
                    limit=len(methods)
                if not methods:
                    continue
                parts=([m for m in methods if m.startswith(family)] for family in 'QR') if kind=='timer' else (
                    methods[start:start+limit] for start in range(0,len(methods),limit))
                for part in parts:
                    if not part:
                        continue
                    req=job_data(stage,kind,c,arm,ref,part,spec,pixels,protocol,thresholds)
                    cost=sum(1+{'Q14':12,'R05':11,'Q20':4,'Q21':5,'Q23':5,'R06':7}.get(m[:3],0) for m in part)
                    result.append(dict(cat=c,arm=arm,ref=ref,methods=part,kind=kind,smoke=False,
                                       request=req,cost=int(cost*(n+len(req['queries'])*spec['width']*spec['height']*.45))))
    expected=set()
    for job in result:
        job['task']=digest([kind,job['request']])
        for m in job['methods']:
            key=(job['cat'],job['arm'],job['ref'],m)
            assert key not in expected
            expected.add(key)
    assert len({j['task'] for j in result})==len(result)
    return sorted(result,key=lambda j:-j['cost'])


def task_dir(job):
    return TASKS/job['task']


def completed(job):
    d=task_dir(job)
    if not (d/'accepted.json').exists():
        return False
    done=read(d/'accepted.json')
    path=d/done['attempt']
    assert done['request']==digest(job['request'])
    for name,fp in done['files'].items():
        checked(path/name,fp)
    return True


def active(job):
    d=task_dir(job)
    return d/read(d/'accepted.json')['attempt']


class Service:
    def __init__(self,role,uuid,log):
        self.log=log
        self.role=role
        self.process=subprocess.Popen([sys.executable,'-B','-u','-m','signalops.worker',role],
                env={**os.environ,'CUDA_VISIBLE_DEVICES':uuid},text=True,stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,stderr=log,bufsize=1,cwd=HERE)
        event=self.response()
        assert event['gpu']==uuid and self.process.pid==event['pid']
        print('ready',role,event,file=self.log,flush=True)

    def response(self):
        for line in self.process.stdout:
            if line.startswith('E002_REPLY '):
                return json.loads(line[len('E002_REPLY '):])
            print(line,end='',file=self.log,flush=True)
        raise RuntimeError(f"{self.role} exited {self.process.wait()}")

    def execute(self,p,scratch,smoke=False):
        message=dict(dir=str(p),scratch=str(scratch),smoke=smoke)
        self.process.stdin.write(json.dumps(message)+'\n')
        self.process.stdin.flush()
        out=self.response()
        if not out['ok']:
            raise RuntimeError(out['error'])
        return out

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
        self.process.wait()


def attempt_job(job,g,dev,services,session):
    parent=task_dir(job)
    identifier=new_id()
    d=parent/identifier
    d.mkdir(parents=True)
    req=job['request']
    write(d/'request.json',req)
    clock=t0()
    pids=[s.process.pid for s in services]
    provenance=dict(attempt=identifier,session=session,request=digest(req),gpu=g,uuid=dev,pids=pids,
                    kind=job['kind'],task=job['task'])
    write(d/'launch.json',{**provenance,'time':clock})
    check_gpu(dev,pids)
    try:
        with tempfile.TemporaryDirectory(prefix=identifier,dir=SHM) as scratch:
            services[0].execute(d,scratch,job['smoke'])
            if job['kind']=='quality' and not job['smoke']:
                services[1].execute(d,scratch)
        check_gpu(dev,pids)
        names=[p.name for p in d.iterdir() if p.is_file()]
        files={p:sha(d/p) for p in names}
        done=dict(**provenance,time=elapsed(clock),files=files)
        write(d/'done.json',done)
        write(parent/'accepted.json',done)
        print(stamp(),'accepted',g,job['cat'],job['arm'],job['ref'],len(job['methods']),
              job['task'][:12],round(done['time']['seconds'],2),flush=True)
    except BaseException:
        write(d/'failed.json',dict(**provenance,time=elapsed(clock),error=traceback.format_exc()))
        raise


def run(stage,kind,plan):
    label=new_id()
    session=ROOT/'logs'/label
    session.mkdir()
    start=t0()
    source=capture(label)
    jobs_meta=[{k:v for k,v in j.items() if k!='request'} for j in plan]
    write(session/'plan.json',jobs_meta)
    write(STAGES/stage/(kind+'-plan.json'),jobs_meta)
    work=queue.Queue()
    for j in plan:
        if not completed(j):
            work.put(j)
    pinned={g:queue.Queue() for g in POOL}
    if work.empty():
        print('All shards already sealed',flush=True)
        return
    print('session',label,stage,kind,'pending',work.qsize(),'total',len(plan),flush=True)
    if kind=='timer':
        while not work.empty():
            j=work.get_nowait()
            pinned[TIMING_GPU[j['arm']+j['methods'][0][0]]].put(j)
    if not POOL or 0 in POOL:
        raise RuntimeError('forbidden GPU')
    SHM.mkdir(exist_ok=True,mode=0o700)
    devs=devices()
    assert len(set(devs.values()))==8
    if kind=='quality':
        required=sum(sorted([math.prod(j['request']['size'])*4*len(j['methods'])*len(j['request']['queries'])
                             for j in plan if not j['smoke']],reverse=True)[:len(POOL)])
        if required+5*1024**3>shutil.disk_usage(SHM).free:
            raise RuntimeError('insufficient tmpfs headroom')
    # Only a session owned by this experiment may run on these devices.
    record=dict(stage=stage,kind=kind,start=start,source=source,devices=devs,
                plan=sha(session/'plan.json'),protocol=digest(invariants()),cmd=sys.argv,
                worker_command=[sys.executable,'-B','-u','-m','signalops.worker','{role}'])
    write(session/'start.json',record)
    failures=[]
    ready=threading.Barrier(len(POOL)+1,timeout=180)
    def worker(g):
        services=[]
        clock=t0()
        with (session/f'gpu{g}.log').open('w') as log:
            try:
                check_gpu(devs[g],[])
                for role in (['quality','pixel'] if kind=='quality' else ['timer']):
                    services.append(Service(role,devs[g],log))
                check_gpu(devs[g],[s.process.pid for s in services])
                ready.wait()
                while True:
                    try:
                        j=(pinned[g] if kind=='timer' else work).get_nowait()
                    except queue.Empty:
                        break
                    attempt_job(j,g,devs[g],services,label)
            except BaseException:
                ready.abort()
                failures.append([g,traceback.format_exc()])
                print('FAILED',g,failures[-1][1],flush=True)
            finally:
                for s in services:
                    s.close()
                write(session/f'gpu{g}.json',dict(gpu=g,uuid=devs[g],**elapsed(clock)))
    status='failed'
    stopped=threading.Event()
    def monitor():
        with (session/'gpu-processes.jsonl').open('w') as log:
            while not stopped.is_set():
                try:
                    print(json.dumps(dict(at=time.time(),utc=stamp(),devices=query('--query-gpu=index,uuid,memory.used,utilization.gpu'),
                                          pids=query('--query-compute-apps=gpu_uuid,pid,used_memory'))),file=log,flush=True)
                except Exception:
                    print(json.dumps(dict(at=time.time(),error=traceback.format_exc())),file=log,flush=True)
                stopped.wait(10)
    watcher=threading.Thread(target=monitor,daemon=True)
    watcher.start()
    try:
        reserve('stop')
        with ThreadPoolExecutor(max_workers=len(POOL)) as pool:
            procs=[pool.submit(worker,g) for g in POOL]
            try:
                ready.wait()
            except threading.BrokenBarrierError:
                print('initialization interrupted',flush=True)
            # The supervisor sleeps on busy cards and takes over only a released card.
            reserve('start')
            for future in procs:
                future.result()
        if failures or not work.empty() or not all(completed(j) for j in plan):
            raise RuntimeError(f'incomplete {stage}/{kind}: {len(failures)} failures, {work.qsize()} pending')
        status='passed'
    finally:
        stopped.set()
        watcher.join()
        reserve('start')
        write(session/'finish.json',dict(status=status,failures=failures,**elapsed(start)))
        print('session finished',label,status,elapsed(start),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['P0','P1','P2a','P2b','P3'])
    ap.add_argument('mode',choices=['check','quality','timer'])
    ap.add_argument('--tests',type=Path)
    args=ap.parse_args()
    with (ROOT/'dispatch.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage=='P0':
            return p0(args.tests)
        kind='quality' if args.mode=='check' else args.mode
        plan=jobs(args.stage,kind)
        print(len(plan),'shards',sum(len(j['methods']) for j in plan),'class-method-resolutions')
        if args.mode!='check':
            run(args.stage,kind,plan)


if __name__=='__main__':
    main()
