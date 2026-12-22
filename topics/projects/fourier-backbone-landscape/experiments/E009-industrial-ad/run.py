"""E009 controller. One isolated Fourier process and up to three unpatched workers."""
import argparse
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from inputs import (DATASETS, HERE, INFER_KEYS, METHODS, assets, check_ids, cohort,
                    dump, encode, p, records, roles)


def cutoff(values):
    assert values and all(map(math.isfinite, values))
    return sorted(values)[(95*len(values)-1)//100]


def guard(cfg):
    root = Path(cfg['root'])
    elapsed = time.time() - datetime.fromisoformat(cfg['start']).timestamp()
    if elapsed >= cfg['check_seconds'] and not (root/'progress-3h.txt').exists():
        with (root/'progress-3h.txt').open('w') as f:
            subprocess.run(['nvidia-smi'], stdout=f)
            subprocess.run(['du','-sh',root,HERE.parents[4]], stdout=f)
            for path in sorted(root.glob('*/*/*.jsonl')):
                print(path, sum(1 for _ in path.open('rb')), file=f)
    size = sum(int(x.split()[0]) for x in subprocess.check_output(
        ['du','-sb',root,HERE.parents[4]], text=True).splitlines())
    if elapsed >= cfg['hard_seconds']-20 or size > (cfg['disk_gib']-1)*2**30:
        raise TimeoutError((elapsed, size))


def device_info():
    cmd = ['nvidia-smi','--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv,noheader,nounits']
    return {int(r[0]):r[1:] for r in (line.split(', ') for line in subprocess.check_output(cmd,text=True).splitlines())}


def subset(groups, phase):
    return groups['cal'][:2] if phase == 'smoke' else groups[phase]


def selected(s):
    return {k:s[k] for k in INFER_KEYS}


def shard(rows, rank):
    if rank == 0:
        return rows
    counts = Counter(r['category'] for r in rows)
    loads = [0]*3
    owners = {}
    for cat,n in counts.most_common():
        idx = loads.index(min(loads))
        owners[cat] = idx+1
        loads[idx] += n
    return [s for s in rows if owners[s['category']] == rank]


def validate(method, v):
    assert math.isfinite(v['score']) and v['score'] == v['yes'] - v['no']
    assert v['tokens'] == (576 if method == 'Vanilla' else 256)
    assert v['text_tokens'] > 0 and v['first_length'] == v['tokens']+v['text_tokens']
    assert all(len(v[k]) == 64 for k in ('position_hash','pixel_hash','prompt_hash'))
    if method in METHODS[2:]:
        ids = v['selected']
        assert len(ids) == 256 and ids == sorted(set(ids)) and 0 <= min(ids) <= max(ids) < 576
    if method == 'Fourier':
        assert all(v[k] is None or 0 <= v[k] <= 1.000001 for k in ('energy','energy_ac'))
        assert len(v['residual']) == 576
        assert math.isclose(v['rms'], math.sqrt(sum(x*x for x in v['residual'])/576), rel_tol=1e-5)


def worker(cfg, folder, ds, phase, rank):
    t0 = time.time()
    import torch
    assert torch.cuda.device_count() == 1
    if rank == 0:
        from spectral import Engine
    else:
        from routing import Engine
    torch.manual_seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    engine = Engine(cfg)
    groups = cohort(ds)
    rows = shard(subset(groups, phase), rank)
    current = None
    banks = {}
    ready = time.time()
    with (folder/f'{rank}.jsonl').open('x') as f:
        for i,s in enumerate(rows):
            if rank and current != s['category']:
                current = s['category']
                bank = [selected(x) for x in groups['bank'] if x['category']==current]
                banks[current] = engine.bank(bank)
                print('bank',current,encode(banks[current])[:600], flush=True)
            try:
                result = engine.infer(selected(s), smoke=phase=='smoke')
                assert set(result) == ({'Fourier'} if rank==0 else set(METHODS)-{'Fourier'})
                for m,v in result.items():
                    validate(m,v)
                    v.update(original_tokens=576, retention=v['tokens']/576, failure=None,
                             answer_ids=cfg['answer_ids'])
                f.write(encode(dict(run_id=cfg['run_id'], dataset=ds, split=phase,
                                    id=s['id'], methods=result))+'\n')
                f.flush()
            except Exception:
                print('failed', s['id'], flush=True)
                raise
            if (i+1)%50 == 0 or i+1==len(rows):
                print(time.strftime('%FT%T'),i+1,len(rows),round(time.time()-ready,2),flush=True)
    torch.cuda.synchronize()
    dump(folder/f'{rank}.json',dict(start=t0, ready=ready, end=time.time(), rank=rank,
        gpu=cfg['devices'][rank], name=torch.cuda.get_device_name(), banks=banks, n=len(rows),
        allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved()))


def paired(cfg, folder, ds, phase, rows):
    # Verify exact per-shard order before reconstructing the immutable E005 sequence.
    routing = {}
    for rank in range(1,4):
        expected = [s['id'] for s in shard(rows,rank)]
        if not expected:
            continue
        actual = []
        for r in records(folder/f'{rank}.jsonl'):
            actual.append(r['id'])
            assert r['id'] not in routing
            routing[r['id']] = r
        check_ids(expected,actual)
    for s,f in zip(rows, records(folder/'0.jsonl'), strict=True):
        r = routing.pop(s['id'])
        for a in (r,f):
            assert (a['dataset'],a['split'],a['id'],a['run_id']) == (ds,phase,s['id'],cfg['run_id'])
        data = {**r['methods'],**f['methods']}
        assert set(data) == set(METHODS)
        for m,v in data.items():
            validate(m,v)
        for key in ('pixel_hash','prompt_hash','text_tokens'):
            assert len({v[key] for v in data.values()}) == 1, (key,s['id'])
        yield s,data
    assert not routing


def thresholds(values):
    out = {}
    for cat,by_method in values.items():
        assert set(by_method) == set(METHODS)
        out[cat] = {}
        for m,v in by_method.items():
            c = cutoff(v)
            out[cat][m] = dict(value=c,n=len(v),ties=v.count(c),fp=sum(x>c for x in v),
                               near=sum(abs(x-c)<=1e-6 for x in v))
    return out


def verify(cfg, folder, ds, phase, rows):
    values = defaultdict(lambda:defaultdict(list))
    for s,data in paired(cfg,folder,ds,phase,rows):
        for m,v in data.items():
            values[s['category']][m].append(v['score'])
    if phase == 'cal':
        dump(folder/'thresholds.json',thresholds(values))
    files = {x.name:p.hashfile(x) for x in folder.iterdir() if x.suffix in ('.json','.jsonl')}
    dump(folder/'accepted.json',dict(n=len(rows),scores=6*len(rows),files=files,time=time.time()))


def accepted(root, ds, phase):
    folder = root/ds/phase
    receipt = json.loads((folder/'accepted.json').read_bytes())
    for name,sha in receipt['files'].items():
        assert p.hashfile(folder/name) == sha
    return folder


def launch(cfg, ds, phase, config):
    root = Path(cfg['root'])
    folder = root/ds/phase
    if (folder/'accepted.json').exists():
        accepted(root,ds,phase)
        return
    if phase=='test':
        accepted(root,ds,'cal')
    groups = cohort(ds)
    assert roles(ds,groups) == cfg['datasets'][ds]['roles']
    rows = subset(groups,phase)
    if phase=='smoke':
        check_ids(cfg['datasets'][ds]['smoke'],[s['id'] for s in rows])
    folder.mkdir(parents=True)
    guard(cfg)
    devices = device_info()
    ranks = [i for i in range(4) if shard(rows,i)]
    for rank in ranks:
        uuid,name,used,util = devices[cfg['devices'][rank]]
        assert '3090' in name and int(used)<100 and int(util)<5, (name,used,util)
    jobs = []
    started = time.time()
    try:
        for rank in ranks:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[cfg['devices'][rank]][0])
            cmd = [sys.executable,'-u','run.py','--phase',phase,'--config',config,'--ds',ds,'--rank',str(rank)]
            with (folder/f'{rank}.log').open('x') as log:
                print(cmd,env['CUDA_VISIBLE_DEVICES'],file=log,flush=True)
                jobs.append(subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT))
        print(time.ctime(),ds,phase,len(rows),ranks,flush=True)
        while any(j.poll() is None for j in jobs):
            guard(cfg)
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
        dump(folder/'dispatch.json',dict(start=started,end=time.time(),gpus=devices,
                                         ranks=ranks,exit_codes=[j.returncode for j in jobs]))
    verify(cfg,folder,ds,phase,rows)
    print(time.ctime(),ds,phase,'accepted',flush=True)


def check(cfg):
    assert cutoff([0]*19+[1]) == 0 and not 0 > cutoff([0,0])
    for wrong in (['b','a'],['a','a'],['a']):
        try:
            check_ids(['a','b'],wrong)
        except AssertionError:
            continue
        raise AssertionError('ID drift not detected')
    for ds in DATASETS:
        assert roles(ds,cohort(ds)) == cfg['datasets'][ds]['roles']
    assets(cfg)
    os.environ["E009_FOURIER_SOURCE"] = cfg["upstream"]
    subprocess.run([sys.executable,'-m','unittest','-v','test_routing','test_spectral'],check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase',required=True,choices=['check','smoke','evaluate','cal','test','score'])
    ap.add_argument('--config',default='resolved.json')
    ap.add_argument('--ds',choices=DATASETS)
    ap.add_argument('--rank',type=int)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_bytes())
    root = Path(cfg['root'])
    assert __debug__ and cfg['host']==socket.gethostname().split('.')[0]
    assert cfg['methods']==METHODS and cfg['keep']==256 and len(set(cfg['devices']))==4
    assert p.hashfile(a.config)==p.hashfile(root/'resolved.json')
    if a.rank is not None:
        worker(cfg, root/a.ds/a.phase, a.ds,a.phase,a.rank)
        return
    if a.phase=='check':
        check(cfg)
        dump(root/'checked.json',dict(time=time.time(),config=p.hashfile(a.config)))
    elif a.phase=='smoke':
        assert (root/'checked.json').exists()
        for ds in DATASETS:
            launch(cfg,ds,'smoke',a.config)
    elif a.phase=='evaluate':
        for ds in DATASETS:
            accepted(root,ds,'smoke')
        for ds in DATASETS:
            for phase in ('cal','test'):
                launch(cfg,ds,phase,a.config)
    elif a.phase=='score':
        from evidence import score
        score(cfg)
    else:
        ap.error('cal and test are internal worker phases')


if __name__=='__main__':
    os.umask(0o077)
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                      OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',CUDA_DEVICE_ORDER='PCI_BUS_ID')
    main()
