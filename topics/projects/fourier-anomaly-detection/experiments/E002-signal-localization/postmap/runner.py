"""Seal all anonymous E001 development packets before opening any development GT."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import fcntl
import hashlib
import math
import os
import subprocess
import sys

import numpy as np
import torch
from fad.geometry import geometry,restore
from signalops.audit import replay_packet
from signalops.dispatch import active,task_dir
from signalops.pixels import sealed_predictions,positives
from signalops.provenance import ROOT,HERE,ARMS,sha,digest,read,write,checked,t0,elapsed,new_id,stamp
from signalops.validate import threshold
from signalops.windows import AREAS
from expansion.score import join
from .prepare import STUDY,verify,snapshot,SPECS,POOL


def jobs():
    record = read(STUDY/'imported.json')
    assert record['protocol']==verify()
    checked(STUDY/'input-audit.json',record['provenance'])
    tasks = read(checked(STUDY/'quality-plan.json',record['plan']))
    assert len(tasks)==len({j['task'] for j in tasks})==28
    scope = read(checked(ROOT/'meta/pool.json',POOL))
    assert {(j['cat'],j['arm']) for j in tasks}=={(c,a) for c in scope for a in ARMS}
    for j in tasks:
        req = j['request']
        assert j['task']==digest(['postmap',req]) and req['protocol']==record['protocol']
        assert req['methods']==j['methods']==list(SPECS) and req['arm']==j['arm']
        for role,column in [('support','cal'),('queries','queries')]:
            assert [r['uid'] for r in req[role]]==scope[j['cat']][column]
    return tasks


def submitted(j):
    folder = task_dir(j)
    record = read(folder/'sealed.json')
    assert record['task']==j['task'] and record['protocol']==j['request']['protocol']
    d = folder/record['attempt']
    checked(d/'seal.json',record['seal'])
    assert read(d/'request.json')==j['request']
    return d


def collect(j):
    folder = task_dir(j)
    if not (folder/'sealed.json').exists():
        d = folder/new_id()
        write(d/'request.json',j['request'])
        # exec launches a fresh interpreter importing only the anonymous CPU frontend.
        entry = 'from pathlib import Path; from postmap.blind import quality; import sys; quality(Path(sys.argv[1]))'
        with (d/'blind.log').open('xb') as log:
            subprocess.run([sys.executable,'-B','-u','-c',entry,str(d)],check=True,cwd=HERE,
                           env={**os.environ,'CUDA_VISIBLE_DEVICES':''},stdout=log,stderr=subprocess.STDOUT)
        write(folder/'sealed.json',dict(task=j['task'],protocol=j['request']['protocol'],attempt=d.name,
                                        seal=sha(d/'seal.json'),at=stamp()))
    d = submitted(j)
    req,rows = sealed_predictions(d)
    nq,nc = len(req['queries']),len(req['support'])
    assert nc>=19 and req==j['request']
    assert all(not r['meta']['diagnostics']['dense_rank'] for r in rows)
    for row in rows[nc:]:
        assert set(row['methods'])==set(SPECS)
        for method,r in row['methods'].items():
            assert [(v[0],v[1]) for v in r['windows']]==list(AREAS)
            assert 0<=r['score']<=2 and len(r['map_sha256'])==64
    cuts = {m:threshold([r['scores'][m] for r in rows[:nc]]) for m in SPECS}
    assert all(math.isfinite(x) and 0<=x<=2 for x in cuts.values())
    replay = replay_packet(d)
    assert replay['window_pairs']==len(SPECS)*len(AREAS)*nq
    print('sealed',j['cat'],j['arm'],d.name,replay['window_pairs'],flush=True)
    return sha(folder/'sealed.json'),cuts,replay


def quality(tasks,workers):
    start = t0()
    source = snapshot(new_id())
    assert not (STUDY/'quality-sealed.json').exists()
    cuts,receipts,counts = {},{},Counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for j,(fingerprint,cal,check) in zip(tasks,executor.map(collect,tasks)):
            cuts.setdefault(j['cat'],{})[j['arm']] = cal
            receipts[j['task']] = fingerprint
            counts.update(check)
    assert counts['packets']==28 and counts['window_pairs']==348*4*len(SPECS)*len(AREAS)
    write(STUDY/'thresholds.json',cuts)
    write(STUDY/'quality-sealed.json',dict(protocol=verify(),tasks=receipts,counts=dict(counts),
          thresholds=sha(STUDY/'thresholds.json'),plan=sha(STUDY/'quality-plan.json'),
          execution=elapsed(start),source=source,cmd=sys.argv))
    print('all sealed',counts,elapsed(start))


def exact_ap(scores,positives_at):
    """Destructively sort a FP32 buffer. Count all >= thresholds at positive ties."""
    assert scores.ndim==positives_at.ndim==1 and scores.dtype==np.float32
    assert len(positives_at)>0 and np.isfinite(scores).all()
    assert positives_at[0]>=0 and positives_at[-1]<len(scores) and np.all(np.diff(positives_at)>0)
    levels,counts = np.unique(scores[positives_at],return_counts=True)
    scores.sort(kind='quicksort')
    tp = np.cumsum(counts[::-1],dtype=np.int64)
    predicted = scores.size-np.searchsorted(scores,levels[::-1],side='left')
    assert np.all(predicted>=tp) and tp[-1]==len(positives_at)
    result = float(((tp.astype(np.float64)/predicted)*counts[::-1]).sum()/tp[-1])
    assert 0<=result<=1
    return result


def raw_hash(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast('B')).hexdigest()


def score_pixels(j):
    start = t0()
    d = submitted(j)
    req,rows = sealed_predictions(d)
    preds = rows[len(req['support']):]
    uids = tuple(r['uid'] for r in preds)
    folder = task_dir(j)
    if not (folder/'accepted.json').exists():
        torch.set_num_threads(1)
        pos,n,gt = positives(uids)
        w,h = req['native']
        meta = geometry(w,h,req['arm'])
        valid = meta.valid_fractions(14)>0
        assert n==len(uids)*w*h
        scores = np.empty(n,dtype=np.float32)
        ap = {}
        for m in req['methods']:
            for dst,r in zip(scores.reshape(-1,h,w),preds):
                with np.load(d/(r['uid']+'.npz'),allow_pickle=False) as f:
                    assert set(f.files)==set(SPECS)
                    grid = f[m]
                assert grid.shape==valid.shape and grid.dtype==np.float32 and np.isfinite(grid).all()
                assert raw_hash(grid)==r['methods'][m]['map_sha256']
                assert not grid[~valid].any()
                if m=='Raw':
                    src = ROOT/'grids'/req['arm']/(r['uid']+'.npy')
                    np.testing.assert_array_equal(np.load(checked(src,r['effective']),allow_pickle=False)[valid],grid[valid])
                np.clip(restore(grid,meta),0,2,out=dst)
                assert raw_hash(dst)==r['meta']['native_hashes'][m]
            ap[m] = exact_ap(scores,pos)
        write(d/'pixel.json',dict(seal=sha(d/'seal.json'),n=len(uids),gt=gt,pixels=n,positive=len(pos),
              ap=ap,device='cpu',backend='float32 group ties at all positive thresholds',time=elapsed(start)))
        write(folder/'accepted.json',dict(task=j['task'],attempt=d.name,protocol=req['protocol'],
              seal=sha(d/'seal.json'),pixel=sha(d/'pixel.json'),at=stamp()))
    accepted = read(folder/'accepted.json')
    assert active(j)==d and accepted['task']==j['task'] and accepted['protocol']==req['protocol']
    data = read(checked(d/'pixel.json',accepted['pixel']))
    assert data['seal']==accepted['seal']==sha(d/'seal.json')
    assert data['n']==len(uids) and set(data['ap'])==set(SPECS) and all(0<=p<=1 for p in data['ap'].values())
    print('pixels',j['cat'],j['arm'],data['pixels'],data['positive'],flush=True)
    return sha(folder/'accepted.json'),data['pixels']


def pixels(tasks,workers):
    start = t0()
    source = snapshot(new_id())
    assert not (STUDY/'quality-accepted.json').exists()
    cert = read(STUDY/'quality-sealed.json')
    assert cert['protocol']==verify() and cert['plan']==sha(STUDY/'quality-plan.json')
    assert cert['tasks']=={j['task']:sha(task_dir(j)/'sealed.json') for j in tasks}
    records,total = {},0
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for j,(fp,n) in zip(tasks,executor.map(score_pixels,tasks)):
            records[j['task']] = fp
            total += n
    record = dict(status='passed',protocol=verify(),tasks=records,thresholds=cert['thresholds'],
                  plan=cert['plan'],seal=sha(STUDY/'quality-sealed.json'),pixels_per_method=total,
                  execution=elapsed(start),source=source,cmd=sys.argv)
    write(STUDY/'quality-accepted.json',record)
    print('accepted',len(records),total,record['execution'])


def require():
    record = read(STUDY/'quality-accepted.json')
    assert record['protocol']==verify() and record['status']=='passed'
    assert record['plan']==sha(STUDY/'quality-plan.json') and record['seal']==sha(STUDY/'quality-sealed.json')
    return record


def score(tasks):
    start = t0()
    source = snapshot(new_id())
    cert = require()
    scope = read(checked(ROOT/'meta/pool.json',POOL))
    out = STUDY/'scored'
    assert not (out/'score.json').exists()
    result = join(scope,tasks,[],SPECS,out,cert,STUDY)
    write(out/'score.json',dict(**result,execution=elapsed(start),cmd=sys.argv,protocol=cert['protocol'],source=source))
    print({k:v for k,v in result.items() if k not in ('files','reproduced')},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=('quality','pixels','score'))
    parser.add_argument('--workers',type=int,default=10)
    args = parser.parse_args()
    assert 1<=args.workers<=28 and not os.environ.get('CUDA_VISIBLE_DEVICES')
    with (STUDY/'execution.lock').open('a') as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tasks = jobs()
        if args.phase=='score':
            score(tasks)
        else:
            dict(quality=quality,pixels=pixels)[args.phase](tasks,args.workers)
