"""Hardware-only supplement after explicit GPU 0 release. No change to treatment hashes."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import importlib
import json
import math
from pathlib import Path
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback

from signalops import dispatch as ds
from signalops.provenance import ROOT,HERE,read,write,digest,sha,checked,new_id,t0,elapsed
from expansion import runner as backend,verify,timing
from . import lanes

ZERO = 'GPU-35f143fb-349e-472c-ca50-1f0c7a86f6b6'
GRANT = '20261226T025111Z'
RUNS = dict(binding='20261226T035905Z-gpu41-0aefddc6addb4986847f1c7a06eb0630',
            mechanism='20261226T023406Z-gpu41-5ae645867473425a97533cad236387b9',
            sifting='20261226T024822Z-gpu41-fdd87aaf7b4c453d87362b28affff4f7',
            dispersion='20261226T030958Z-gpu41-69f5f7e04d0f4d368032f643417c5db7')
ALL = tuple(range(8))
GUARD = HERE/'additional/card0.sh'
PREVIOUS = verify.certify_job


def holder(mode):
    subprocess.run([str(GUARD),mode],cwd=HERE,check=True)


def certify(j):
    """Retain the seven-card check, and independently bind card zero to the new release."""
    d = ds.active(j)
    receipt = ds.task_dir(j)/'accepted.json'
    proof = read(receipt)
    if proof['gpu']!=0:
        return PREVIOUS(j)
    assert ds.completed(j) and read(d/'done.json')==proof and d.name==proof['attempt']
    launch = read(d/'launch.json')
    assert launch['gpu']==0 and launch['uuid']==ZERO and launch['time']['utc']>=GRANT
    assert proof['kind']==j['kind'] and proof['task']==j['task']
    assert j['request']==read(d/'request.json') and digest([j['kind'],j['request']])==j['task']
    session = ROOT/'logs'/proof['session']
    event = read(session/'start.json')
    assert event['release']==GRANT and event['start']['utc']>=GRANT
    assert 0 in event['cards'] and event['devices']['0']==proof['uuid']==ZERO
    assert event['protocol']==j['request']['protocol']
    assert proof['pids']==launch['pids']
    roles = ('quality','pixel') if j['kind']=='quality' else ('timer',)
    assert len(roles)==len(proof['pids'])
    for role,pid in zip(roles,proof['pids']):
        worker = read(d/f'{role}-worker.json')
        assert worker['ok'] and worker['pid']==pid and worker['gpu']==ZERO
        assert worker['tf32'] is False and worker['threads']==1 and worker['fft_cache']==128
        assert '3090' in worker['device'] and worker['torch']=='2.4.1+cu121'
    return d,sha(receipt),proof


@contextmanager
def hardware(engine,cards):
    # Bind only the engine's scheduling pool and the receipt check for this isolated CPU process.
    old = engine.POOL,verify.certify_job,timing.certify_job
    assert old[1]==old[2]==PREVIOUS and old[0]==ds.POOL
    try:
        engine.POOL = cards
        verify.certify_job = timing.certify_job = certify
        yield
    finally:
        engine.POOL,verify.certify_job,timing.certify_job = old


def supplemental_snapshot(suite,label):
    record = suite.snapshot(label)
    dest = ROOT/'source'/label
    (dest/'additional').mkdir(exist_ok=True)
    for path in [GUARD,HERE/'additional/released.py',HERE/'additional/lanes.py']:
        rel = path.relative_to(HERE)
        shutil.copyfile(path,dest/rel)
        record['files'][str(rel)] = sha(dest/rel)
    record['source'] = digest(record['files'])
    write(dest/'fingerprints.json',record['files'])
    return record


def cleared(which='cleared'):
    """Use only cards after closure of all pinned timing jobs on that card."""
    previous = Path(os.environ['E002_PREV'])
    stage = 'extension'
    timing_dir = previous/'logs/20261226T024434Z-gpu41-e5be8b860df94b199d593fd8af11fe93'
    if which=='freed-y':
        stage = 'frequency'
        previous = previous.parent/'20261226T020417Z-gpu41-c4ece5b41ab94652a6b32da78921b055'
        timing_dir = previous/'logs/20261226T034753Z-gpu41-14a62dae09634c5383ffe152aec0805b'
        passed = read(previous/'stages/frequency/quality-accepted.json')
        assert passed['status']=='passed' and passed['protocol']==read(timing_dir/'start.json')['protocol']
    entry = read(timing_dir/'start.json')
    plan = read(checked(timing_dir/'plan.json',entry['plan']))
    assert entry['kind']=='timer' and entry['stage']==stage
    assert not (timing_dir/'finish.json').exists()
    result = []
    for g in ds.POOL:
        close = timing_dir/f'gpu{g}.json'
        if close.is_file():
            assert read(close)['uuid']==ds.devices()[g]
            tasks = [j['task'] for j in plan if j['gpu']==g]
            assert tasks and all((previous/'tasks'/t/'accepted.json').is_file() for t in tasks)
            result.append(g)
    assert result
    return tuple(result)


def launch(suite,engine,kind,cards,batch=None,which=None,parallel=1):
    assert parallel==1 or (kind=='quality' and parallel in [2,3])
    jobs = engine.plan(kind)
    fp = engine.verify()
    label = new_id()
    start = t0()
    assert start['utc']>=GRANT
    if which=='selected':
        assert cards and tuple(sorted(set(cards)))==cards and set(cards)<=set(ALL)
        assert batch is None or (kind=='quality' and batch>0)
    elif 0 in cards:
        assert cards in [(0,),ALL] and not batch
    else:
        assert kind in ('pilot','quality') and set(cards)<=set(cleared(which))
        assert (kind=='pilot' and not batch) or (kind=='quality' and batch and batch>0)
    devs = ds.devices()
    assert len(set(devs.values()))==8 and devs[0]==ZERO
    module = suite.__package__+'.worker'
    directory = ROOT/'logs'/label
    directory.mkdir()
    source = supplemental_snapshot(suite,label)
    plan_path = suite.STUDY/(kind+'-plan.json')
    plan = [{k:v for k,v in j.items() if k!='request'} for j in jobs]
    if plan_path.exists():
        assert read(plan_path)==plan
    else:
        write(plan_path,plan)
    write(directory/'plan.json',plan)
    if kind=='timer':
        for j in jobs:
            if not ds.completed(j):
                continue
            f = ds.task_dir(j)/'accepted.json'
            old = read(f)
            done = ROOT/'logs'/old['session']/'finish.json'
            if not done.exists() or read(done)['status']!='passed':
                dest = f.with_name('superseded-'+old['attempt']+'.json')
                assert not dest.exists()
                f.rename(dest)
    pending = [j for j in jobs if not ds.completed(j)]
    if batch:
        pending = pending[:batch]
    print('session',label,kind,'pending',len(pending),'total',len(jobs),'cards',cards,flush=True)
    if pending:
        ds.SHM.mkdir(exist_ok=True,mode=0o700)
        if kind=='quality':
            sizes = sorted([math.prod(j['request']['size'])*4*len(j['methods'])*len(j['request']['queries'])
                            for j in pending],reverse=True)
            assert sum(sizes[:len(cards)])+8*1024**3<=shutil.disk_usage(ds.SHM).free
            space = lanes.Memory(shutil.disk_usage(ds.SHM).free-12*1024**3)
            assert max(sizes)<space.total
        assert shutil.disk_usage(ROOT).free>12*1024**3
        workers = {g:queue.Queue() for g in cards}
        shared = queue.Queue()
        for job in pending:
            (workers[job['gpu']] if kind=='timer' else shared).put(job)
        use = [g for g in cards if kind!='timer' or not workers[g].empty()]
        write(directory/'start.json',dict(stage=suite.STUDY.name,kind=kind,start=start,source=source,
            devices=devs,plan=sha(directory/'plan.json'),protocol=fp,cmd=sys.argv,release=GRANT,
            cards=list(cards),active=use,parallel=parallel,dispatched=[j['task'] for j in pending],batch=batch,
            worker='python -B -u -m '+module+' {role}',scorer='python -B -u -m signalops.worker pixel'))
        ready = threading.Barrier(len(use)+1,timeout=200)
        failures = []
        failed_tasks = []
        def execute(g):
            services = []
            clock = t0()
            with (directory/f'gpu{g}.log').open('x') as log:
                try:
                    uuid = devs[g]
                    ds.check_gpu(uuid,[])
                    for _ in range(parallel):
                        services.append(backend.Anonymous(kind,uuid,log,module))
                    if kind=='quality':
                        services.append(ds.Service('pixel',uuid,log))
                    ds.check_gpu(uuid,[s.process.pid for s in services])
                    ready.wait()
                    work = workers[g] if kind=='timer' else shared
                    if parallel>1:
                        lanes.execute(g,uuid,services,shared,label,directory,space)
                        return
                    while True:
                        try:
                            j = work.get_nowait()
                        except queue.Empty:
                            break
                        try:
                            ds.attempt_job(j,g,uuid,services,label)
                        except Exception:
                            failed_tasks.append([g,j['op'],j['task'],traceback.format_exc()])
                            write(directory/(j['task']+'.error.json'),failed_tasks[-1])
                            print('FAILED',g,j['op'],j['cat'],j['arm'],failed_tasks[-1][-1],flush=True)
                            raise
                except BaseException:
                    failures.append([g,traceback.format_exc()])
                    ready.abort()
                    print('interrupted GPU',g,failures[-1][1],flush=True)
                finally:
                    for s in services:
                        s.close()
                    write(directory/f'gpu{g}.json',dict(gpu=g,uuid=devs[g],**elapsed(clock)))
        stopped = threading.Event()
        def monitor():
            with (directory/'gpu-processes.jsonl').open('x') as log:
                while not stopped.is_set():
                    try:
                        print(json.dumps(dict(at=time.time(),devices=ds.query(
                                  '--query-gpu=index,uuid,memory.used,utilization.gpu,temperature.gpu'),
                                  pids=ds.query('--query-compute-apps=gpu_uuid,pid,used_memory'))),
                                  file=log,flush=True)
                    except Exception:
                        print(json.dumps(dict(at=time.time(),error=traceback.format_exc())),file=log,flush=True)
                    stopped.wait(10)
        watcher = threading.Thread(target=monitor,daemon=True)
        watcher.start()
        status = 'failed'
        try:
            if 0 in cards:
                holder('stop')
            if cards!=(0,):
                ds.reserve('check')
                ds.reserve('stop')
            with ThreadPoolExecutor(max_workers=len(use)) as pool:
                runs = [pool.submit(execute,g) for g in use]
                try:
                    ready.wait()
                except threading.BrokenBarrierError:
                    print('device initialization failed',flush=True)
                if cards!=(0,):
                    ds.reserve('start')
                if 0 in cards and len(cards)>1:
                    holder('start')
                for run in runs:
                    run.result()
            assert not failures and all(ds.completed(j) for j in (pending if batch else jobs))
            status = 'passed'
        finally:
            stopped.set()
            watcher.join()
            write(directory/'finish.json',dict(status=status,failures=failures,failed_tasks=failed_tasks,**elapsed(start)))
            print('session finished',label,status,elapsed(start),flush=True)
            if cards!=(0,):
                ds.reserve('start')
            if 0 in cards:
                holder('start')
    if kind=='pilot':
        for j in jobs:
            assert ds.completed(j)
            d = ds.active(j)
            p = read(d/'pilot.json')
            proof = read(d/'done.json')
            assert proof['uuid']==devs[proof['gpu']] and proof['gpu'] in ALL
            assert p['protocol']==fp and p['op']==j['op'] and len(p['cases'])==len(j['request']['cases'])
        if not (suite.STUDY/'pilot-accepted.json').exists():
            engine.accept(kind,tasks=len(jobs),cases=sum(len(j['request']['cases']) for j in jobs))
        else:
            engine.require('pilot')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('study',choices=tuple(RUNS))
    parser.add_argument('mode',choices=('pilot','quality','timer','verify-quality','verify-timer'))
    parser.add_argument('--cards',choices=('0','all','cleared','freed-y','selected'),required=True)
    parser.add_argument('--devices',help='comma-separated physical indices chosen after reviewing active jobs')
    parser.add_argument('--batch',type=int)
    parser.add_argument('--parallel',type=int,default=1,choices=[1,2,3])
    args = parser.parse_args()
    assert ROOT.name==RUNS[args.study] and ROOT.parent.name=='E002-signal-localization'
    suite = importlib.import_module(args.study+'.runner')
    assert suite.STUDY==ROOT/'stages'/args.study
    partial = args.cards in ('cleared','freed-y')
    cards = cleared(args.cards) if partial else ALL if args.cards=='all' else (0,)
    assert bool(args.devices)==(args.cards=='selected')
    if args.devices:
        cards = tuple(map(int,args.devices.split(',')))
        assert tuple(sorted(set(cards)))==cards and set(cards)<=set(ALL)
    assert not partial or args.mode in ('pilot','quality')
    with (ROOT/'dispatch.lock').open('a') as f,suite.configured() as use,hardware(use,cards):
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode.startswith('verify-'):
            original = use.snapshot
            try:
                use.snapshot = lambda label: supplemental_snapshot(suite,label)
                use.validate(args.mode[7:])
            finally:
                use.snapshot = original
        else:
            launch(suite,use,args.mode,cards,args.batch,args.cards,args.parallel)
