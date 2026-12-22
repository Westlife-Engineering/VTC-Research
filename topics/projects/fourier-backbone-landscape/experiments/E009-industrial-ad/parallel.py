"""Resume a four-worker prefix with all idle 3090s, retaining original evidence bytes."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import run
from inputs import DATASETS, METHODS, cohort, dump, p, records, check_ids

CFG = json.loads(Path('resolved.json').read_bytes())
ROOT = Path(CFG['root'])
PLAN = ROOT/'expanded.json'
PREFIX = ROOT/'initial-four'


def scan(path, partial=False):
    with path.open('rb') as f:
        for line in f:
            if partial and not line.endswith(b'\n'):
                continue
            x = json.loads(line)
            yield x['id'], line


def retained(ds,phase,rows):
    sources = []
    if (ds,phase)==('VisA','cal') and PREFIX.exists():
        for i in range(4):
            path = PREFIX/f'{i}.jsonl'
            ids = [x for x,_ in scan(path,True)]
            check_ids([s['id'] for s in run.shard(rows,i)[:len(ids)]],ids)
            sources.append(dict(path=str(path),ids=ids,fourier=i==0,prefix=True,gpu=i))
    return sources


def schedule(ds,phase,rows,folder):
    sources = retained(ds,phase,rows)
    info = run.device_info()
    devices = [gpu for gpu,(_,name,used,util) in info.items()
               if '3090' in name and int(used)<100 and int(util)<5]
    assert len(devices)>=2
    n_fft = max(1,round(len(devices)*.27))
    for fourier,pool in ((True,devices[:n_fft]),(False,devices[n_fft:])):
        done = {x for r in sources if r['fourier']==fourier for x in r['ids']}
        todo = [s['id'] for s in rows if s['id'] not in done]
        for i,gpu in enumerate(pool):
            ids = todo[i*len(todo)//len(pool):(i+1)*len(todo)//len(pool)]
            part = folder/f'worker-{gpu}'
            part.mkdir()
            sources.append(dict(path=str(part/('0.jsonl' if fourier else '1.jsonl')),
                                ids=ids,fourier=fourier,prefix=False,gpu=gpu))
    for fft in (True,False):
        check_ids(sorted(s['id'] for s in rows),
                  sorted(x for item in sources if item['fourier']==fft for x in item['ids']))
    dump(folder/'shards.json',sources)
    return sources,info


def worker(folder,ds,phase,gpu):
    parts = json.loads((folder/'shards.json').read_bytes())
    item, = [x for x in parts if x['gpu']==gpu and not x['prefix']]
    rank = 0 if item['fourier'] else 1
    wanted = set(item['ids'])
    cfg = dict(CFG, devices=[gpu,gpu])
    # Replace only the dispatcher's row assignment. Both inference engines remain frozen.
    def subset(rows,rank):
        out = [s for s in rows if s['id'] in wanted]
        check_ids(item['ids'],[s['id'] for s in out])
        return out
    run.shard=subset
    run.worker(cfg,Path(item['path']).parent,ds,phase,rank)


def merge(folder,ds,phase,rows):
    parts = json.loads((folder/'shards.json').read_bytes())
    for fft in (True,False):
        by_id = {}
        for item in parts:
            if item['fourier']!=fft:
                continue
            block = dict(scan(Path(item['path']),item['prefix']))
            check_ids(item['ids'],list(block))
            assert not by_id.keys() & block.keys()
            by_id.update(block)
        for i in ([0] if fft else [1,2,3]):
            with (folder/f'{i}.jsonl').open('xb') as out:
                for s in run.shard(rows,i):
                    out.write(by_id.pop(s['id']))
        assert not by_id
    run.verify(CFG,folder,ds,phase,rows)


def evaluate(ds,phase):
    folder=ROOT/ds/phase
    if (folder/'accepted.json').exists():
        run.accepted(ROOT,ds,phase)
        return
    if phase=='test':
        run.accepted(ROOT,ds,'cal')
    run.guard(CFG)
    folder.mkdir(parents=True)
    groups=cohort(ds)
    assert run.roles(ds,groups)==CFG['datasets'][ds]['roles']
    rows=groups[phase]
    parts,info=schedule(ds,phase,rows,folder)
    jobs=[]
    start=time.time()
    try:
        for item in parts:
            if item['prefix']:
                continue
            gpu=item['gpu']
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=info[gpu][0])
            cmd=[sys.executable,'-u','parallel.py',ds,phase,str(gpu)]
            with (folder/f'{gpu}.log').open('x') as log:
                print(cmd,env['CUDA_VISIBLE_DEVICES'],file=log,flush=True)
                jobs.append(subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env))
        print(time.ctime(),ds,phase,[(x['gpu'],x['fourier'],len(x['ids'])) for x in parts],flush=True)
        while any(j.poll() is None for j in jobs):
            run.guard(CFG)
            if any(j.poll() not in (None,0) for j in jobs):
                raise RuntimeError(f'worker failed in {folder}')
            time.sleep(3)
        assert all(j.wait()==0 for j in jobs)
    finally:
        for j in jobs:
            if j.poll() is None:
                j.terminate()
        for j in jobs:
            try:
                j.wait(10)
            except subprocess.TimeoutExpired:
                j.kill()
                j.wait()
        dump(folder/'dispatch.json',dict(start=start,end=time.time(),gpus=info,
                                         exit_codes=[j.returncode for j in jobs]))
    merge(folder,ds,phase,rows)
    print(time.ctime(),ds,phase,'accepted',flush=True)


if __name__=='__main__':
    os.umask(0o077)
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                      OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',CUDA_DEVICE_ORDER='PCI_BUS_ID')
    assert __debug__ and p.hashfile('resolved.json')==p.hashfile(ROOT/'resolved.json')
    if len(sys.argv)==4:
        ds,phase,slot=sys.argv[1:]
        worker(ROOT/ds/phase,ds,phase,int(slot))
    else:
        if not PLAN.exists():
            dump(PLAN,dict(time=time.time(),host='gpu41',scope='all available RTX 3090',
                           config=p.hashfile('resolved.json'),dispatcher=p.hashfile(__file__)))
        assert json.loads(PLAN.read_bytes())['dispatcher']==p.hashfile(__file__)
        for ds in DATASETS:
            run.accepted(ROOT,ds,'smoke')
        for ds in DATASETS:
            for phase in ('cal','test'):
                evaluate(ds,phase)
