"""One service per physical Turing GPU. AP consumers never share a board with queries."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback

from signalops.dispatch import Service, SHM, check_gpu, completed, task_dir
from signalops.provenance import HERE, ROOT, digest, elapsed, new_id, read, sha, stamp, t0, write
from .hardware import idle, smi
from .space import guard, GIB


class Child(Service):
    def __init__(self, role, uuid, log, module):
        self.log, self.role, self.uuid = log,role,uuid
        self.cmd = [sys.executable,'-B','-u','-m',module,role]
        self.before = t0()
        assert uuid in idle().values()
        check_gpu(uuid,[])
        start = time.monotonic_ns()
        self.process = subprocess.Popen(self.cmd,cwd=HERE,env={**os.environ,'CUDA_VISIBLE_DEVICES':uuid},
            text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,bufsize=1)
        try:
            event = self.response()
            event['spawn_to_ready_ms'] = (time.monotonic_ns()-start)*1e-6
            assert event['gpu']==uuid and event['pid']==self.process.pid and '2080 Ti' in event['device']
            assert event['precision']['arch']==[7,5] and event['precision']['autocast'] is False
            assert event['threads']==1 and not event['tf32'] and event['fft_cache']==128
            check_gpu(uuid,[self.process.pid])
            print('ready',role,json.dumps(event),file=log,flush=True)
        except BaseException:
            self.close()
            raise

    def run(self, directory, scratch):
        check_gpu(self.uuid,[self.process.pid])
        start = t0()
        reply = self.execute(directory,scratch)
        check_gpu(self.uuid,[self.process.pid])
        if self.role in ('holdout','probe'):
            (directory/'pilot-worker.json').rename(directory/(self.role+'-worker.json'))
        assert reply['gpu']==self.uuid and reply['pid']==self.process.pid and reply['ok']
        return dict(role=self.role,gpu=self.uuid,pid=self.process.pid,cmd=self.cmd,time=elapsed(start))


def _account(service, folder, g):
    service.close()
    write(folder/f'gpu{g}.json',dict(gpu=g,uuid=service.uuid,role=service.role,
        cmd=service.cmd,pid=service.process.pid,rc=service.process.returncode,**elapsed(service.before)))


def _attempt(j, query, clients, label, on_pixel):
    guard()
    identifier = new_id()
    parent = task_dir(j)
    target = parent/identifier
    target.mkdir(parents=True)
    assert not (parent/'accepted.json').exists()
    request = j['request']
    write(target/'request.json',request)
    clock = t0()
    g,child = query
    proof = dict(attempt=identifier,session=label,request=digest(request),gpu=g,uuid=child.uuid,
        pids=[child.process.pid],kind=j['kind'],task=j['task'],services=[])
    write(target/'launch.json',dict(**proof,time=clock))
    try:
        with tempfile.TemporaryDirectory(prefix=identifier,dir=SHM) as scratch:
            if j['kind']=='quality':
                need = math.prod(request['size'])*len(request['queries'])*len(j['methods'])*4
                if shutil.disk_usage(SHM).free < need+8*GIB:
                    raise RuntimeError('insufficient shared memory for a complete query packet')
            proof['services'].append(child.run(target,scratch))
            if j['kind']=='quality':
                # Select the first available *separate* AP service, only after the RGB seal.
                with (target/'seal.json').open() as stream:
                    assert json.load(stream)['request']==digest(request)
                index,consumer = clients.get()
                try:
                    assert index != g and consumer.uuid != child.uuid
                    proof.update(pixel_gpu=index,pixel_uuid=consumer.uuid)
                    proof['pids'].append(consumer.process.pid)
                    proof['services'].append(consumer.run(target,scratch))
                finally:
                    clients.put((index,consumer))
                if on_pixel is not None:
                    on_pixel(j,target,Path(scratch))
        proof.update(time=elapsed(clock),files={p.name:sha(p) for p in target.iterdir() if p.is_file()})
        write(target/'done.json',proof)
        # A timer completion is provisional until all monitor records and process exits are checked.
        if j['kind']!='timer':
            write(parent/'accepted.json',proof)
        print(stamp(),'measured' if j['kind']=='timer' else 'accepted',g,j['cat'],j['arm'],j['op'],j['task'][:12],
              round(proof['time']['seconds'],2),flush=True)
    except BaseException:
        write(target/'failed.json',dict(**proof,time=elapsed(clock),error=traceback.format_exc()))
        raise


def _monitor(folder, stop, interval):
    with (folder/'gpu-processes.jsonl').open('x') as f:
        while not stop.is_set():
            try:
                device = smi('--query-gpu=index,uuid,memory.used,utilization.gpu,temperature.gpu')
                at = time.time()
                pids = smi('--query-compute-apps=gpu_uuid,pid,used_memory')
                row = dict(at=(at+time.time())/2,utc=stamp(),devices=device,pids=pids)
            except Exception:
                row = dict(at=time.time(),error=traceback.format_exc())
            print(json.dumps(row),file=f,flush=True)
            stop.wait(interval)


def _publish_timing(folder,jobs):
    """An interrupted timing session keeps all its attempts and publishes no partial group."""
    trace = [json.loads(row) for row in (folder/'gpu-processes.jsonl').read_text().splitlines()]
    assert trace and all('error' not in sample for sample in trace)
    receipts = []
    for j in jobs:
        parent = task_dir(j)
        matches = [read(p) for p in parent.glob('*/done.json')]
        proof, = [r for r in matches if r['session']==folder.name]
        assert not (parent/'accepted.json').exists()
        account = read(folder/f"gpu{proof['gpu']}.json")
        assert account['rc']==0 and account['role']=='timer'
        assert proof['pids']==[account['pid']] and proof['uuid']==account['uuid']
        assert proof['kind']=='timer' and proof['task']==j['task'] and proof['gpu']==j['gpu']
        path = parent/proof['attempt']
        assert all(sha(path/k)==v for k,v in proof['files'].items())
        start = read(path/'launch.json')['time']['wall']
        end = start+proof['time']['seconds']
        samples = [row for row in trace if start<row['at']<end]
        assert samples, ('no in-packet GPU sample',j['task'])
        for sample in samples:
            pids = [int(p) for u,p,_ in (r.split(', ') for r in sample['pids'].splitlines())
                    if u==proof['uuid']]
            assert pids==proof['pids'], (sample['at'],proof['gpu'],pids)
        receipts.append((parent,proof))
    for parent,proof in receipts:
        write(parent/'accepted.json',proof)


def launch(kind,jobs,study,snapshot,validate,*,module='redistribution.service',
           consumers=3,limit=10,on_pixel=None):
    guard()
    pending = [j for j in jobs if not completed(j)]
    if not pending:
        print('Already sealed',kind,len(jobs),flush=True)
        return
    devices = idle()
    known = read(ROOT/'meta/hardware.json')['devices']
    devices = {g:u for g,u in devices.items() if known.get(str(g))==u}
    assert devices
    label = new_id()
    folder = ROOT/'logs'/label
    folder.mkdir()
    clock = t0()
    SHM.mkdir(exist_ok=True,mode=0o700)
    if kind=='timer':
        targets = sorted({j['gpu'] for j in pending})
        assert len(targets)<=limit, 'timer map already uses more cards than --limit'
        assert set(targets) <= devices.keys(), ('wait for the original timer group GPUs',targets,devices)
        scorers = []
    else:
        slots = sorted(devices)[:limit]
        n = min(consumers,len(slots)-1,len(pending)) if kind=='quality' else 0
        assert n>0 or kind!='quality', 'need independent query and pixel GPUs'
        scorers,targets = slots[:n],slots[n:n+len(pending)]
        if kind=='quality':
            # One outstanding temporary directory per query process, including blocked producers.
            sizes = sorted((math.prod(j['request']['size'])*4*len(j['methods'])*len(j['request']['queries'])
                            for j in pending),reverse=True)
            while targets and sum(sizes[:len(targets)])+16*GIB>shutil.disk_usage(SHM).free:
                targets.pop()
            assert targets
    cards = scorers + targets
    assert set(targets).isdisjoint(scorers) and len(cards)==len(set(cards))
    print('session',label,kind,len(pending),'queries',targets,'pixel',scorers,flush=True)
    fp = validate()
    assert all(j['request']['protocol']==fp and j['task']==digest([kind,j['request']]) for j in pending)
    batch = [{k:v for k,v in j.items() if k!='request'} for j in pending]
    write(folder/'plan.json',batch)
    write(folder/'start.json',dict(stage=study.name,kind=kind,start=clock,devices=devices,
        source=snapshot(label),plan=sha(folder/'plan.json'),protocol=fp,cmd=sys.argv,module=module,
        producers=targets,scorers=scorers))
    queues = {g:queue.Queue() for g in targets}
    clients = queue.Queue()
    pending_jobs = queue.Queue()
    for j in pending:
        (queues[j['gpu']] if kind=='timer' else pending_jobs).put(j)
    failed = threading.Event()
    stop = threading.Event()
    def open_card(stack,g,role):
        log = stack.enter_context((folder/f'gpu{g}.log').open('x'))
        child = Child(role,devices[g],log,module)
        stack.callback(_account,child,folder,g)
        return child
    def run(g):
        work = queues[g] if kind=='timer' else pending_jobs
        try:
            with ExitStack() as stack:
                service = open_card(stack,g,kind)
                while not failed.is_set():
                    try:
                        j = work.get_nowait()
                    except queue.Empty:
                        break
                    _attempt(j,(g,service),clients,label,on_pixel)
        except BaseException:
            failed.set()
            write(folder/f'failure-{g}.json',dict(error=traceback.format_exc(),at=stamp()))
            print('failed',g,traceback.format_exc(),flush=True)
            raise
    monitor = threading.Thread(target=_monitor,args=(folder,stop,.7 if kind=='timer' else 1.5),daemon=True)
    monitor.start()
    status = 'failed'
    try:
        with ExitStack() as stack:
            for g in scorers:
                clients.put((g,open_card(stack,g,'pixel')))
            with ThreadPoolExecutor(len(targets)) as pool:
                processes = [pool.submit(run,g) for g in targets]
                for fut in processes:
                    fut.result()
        stop.set()
        monitor.join()
        assert fp==validate()
        if kind=='timer':
            _publish_timing(folder,pending)
        assert all(completed(j) for j in pending)
        status = 'passed'
    finally:
        stop.set()
        monitor.join()
        files = {p.name:sha(p) for p in folder.iterdir() if p.is_file()}
        cards_used = [read(p) for p in folder.glob('gpu[0-9]*.json')]
        write(folder/'finish.json',dict(status=status,execution=elapsed(clock),files=files,
            gpu_hours=sum(item['seconds'] for item in cards_used)/3600,attempted=len(pending),
            accepted=sum((task_dir(j)/'accepted.json').exists() for j in pending)))
    return label
