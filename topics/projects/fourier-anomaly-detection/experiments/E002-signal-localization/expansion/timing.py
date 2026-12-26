"""Check each timed call against the independently sealed quality path and GPU audit."""
from __future__ import annotations
from collections import defaultdict
import json
import math
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from signalops.dispatch import active
from signalops.pixels import sealed_predictions
from signalops.provenance import ROOT, checked, sha, read, write, digest, elapsed, t0, new_id
from .runner import STUDY, plans, plan, snapshot, require, accept
from .verify import certify_job, exact_plan


@lru_cache(maxsize=8)
def monitor(session):
    folder = ROOT/'logs'/session
    assert read(folder/'finish.json')['status']=='passed'
    timeline = []
    for line in (folder/'gpu-processes.jsonl').read_text().splitlines():
        sample = json.loads(line)
        assert 'error' not in sample
        groups = defaultdict(set)
        for row in sample['pids'].splitlines():
            uuid,pid,_ = row.split(', ')
            groups[uuid].add(int(pid))
        timeline.append((sample['at'],groups))
    return timeline


def exclusive(path,proof):
    start = read(path/'launch.json')['time']['wall']
    end = start+proof['time']['seconds']
    samples = 0
    for at,groups in monitor(proof['session']):
        if start<at<end:
            assert groups[proof['uuid']]==set(proof['pids']), (path,at,groups,proof)
            samples += 1
    return samples


def validated_timing(jobs,quality,folder,receipt):
    reference = {}
    for j in quality:
        path = active(j)
        checked(path.parent/'accepted.json',receipt['tasks'][j['task']])
        req,rows = sealed_predictions(path)
        for q in rows[len(req['support']):]:
            for m,record in q['methods'].items():
                key = j['arm'],m,q['uid']
                assert key not in reference
                reference[key] = dict(score=record['score'],empty=record['empty'],
                                      windows=record['windows'][:1])
    panels,meta,tasks,devices = [],[],{},{}
    for j in jobs:
        path,cert,proof = certify_job(j)
        tasks[j['task']] = cert
        assert proof['gpu']==j['gpu']
        arm,family,c = j['arm'],j['op'],j['cat']
        assert devices.setdefault((arm,family),j['gpu'])==j['gpu']
        samples = exclusive(path,proof)
        req = j['request']
        result = read(path/'timer.json')
        assert result['request']==digest(req)
        measurements = checked(path/'measurements.jsonl',result['measurements'])
        assert not req['support'] and len(req['methods'])==len(set(req['methods']))
        timed = [v['uid'] for v in req['queries']]
        ids = [v['uid'] for v in req['reference']]
        trial = [json.loads(row) for row in measurements.read_bytes().splitlines()]
        iterator = iter(trial)
        with (ROOT/'logs'/proof['session']/f"gpu{proof['gpu']}.log").open() as log:
            firstline = next(line for line in log if line.startswith('ready timer '))
        ready = json.loads(firstline.split(' ',2)[2])
        assert ready['pid']==proof['pids'][0]
        def check(row,m,u):
            assert row['method']==m and row['uid']==u and math.isfinite(row['ms']) and row['ms']>0
            assert row['opened']==(row['score']>req['thresholds'][m])
            assert row['peak_bytes']==row['resident_bytes']+row['incremental_bytes']<=row['reserved']
            expected = reference[(arm,m,u)]
            assert all(row[k]==v for k,v in expected.items()),(arm,m,u,row,expected)
        for m in req['methods']:
            rec = result['metadata'][m]
            assert len(rec['warmup_ms'])==5 and all(v>0 and math.isfinite(v) for v in rec['warmup_ms'])
            check(rec['first'],m,timed[0])
            ref = rec['reference']
            assert ref['uids']==ids
            meta.append(dict(arm=arm,family=family,category=c,method=m,gpu=j['gpu'],
                             platform='hybrid' if m=='RegionNFA' else 'cuda',
                             k=len(ids),first_ms=rec['first']['ms'],precompute_ms=ref['ms'],
                             reference_peak=ref.get('precompute_peak',0),reference_model=ref['model_bytes'],
                             reference_host=ref['host_rgb'],reference_delta=ref['resident_delta'],
                             warmup_median=float(np.median(rec['warmup_ms'])),gpu_samples=samples,
                             spawn_to_ready_ms=ready['spawn_to_ready_ms'],startup_ms=ready['startup_ms'],
                             uid_digest=digest(timed),task=j['task']))
        for repeat in range(4):
            step = 1 if repeat%2==0 else -1
            for m in req['methods'][::step]:
                for u in timed[::step]:
                    row = next(iterator)
                    assert row['repeat']==repeat
                    check(row,m,u)
                    useful = {k:row[k] for k in ('uid','method','ms','repeat','peak_bytes','resident_bytes',
                                                   'incremental_bytes','reserved','opened')}
                    panels.append(dict(arm=arm,family=family,category=c,gpu=j['gpu'],
                                       platform='hybrid' if m=='RegionNFA' else 'cuda',**useful))
        assert next(iterator,None) is None
    table = pd.DataFrame(panels)
    overhead = pd.DataFrame(meta)
    keys = ['arm','family','method','platform','gpu']
    assert not table.duplicated([*keys,'uid','repeat']).any()
    assert table.groupby([*keys,'uid']).size().eq(4).all()
    def agg(groups):
        values = table.groupby(groups)
        stats = values.agg(samples=('uid','nunique'),calls=('uid','size'),p50_ms=('ms','median'),
                           peak_bytes=('peak_bytes','max'),resident_bytes=('resident_bytes','max'),
                           incremental_bytes=('incremental_bytes','max'),reserved=('reserved','max'))
        stats['p95_ms'] = values.ms.quantile(.95)
        extra = overhead.groupby(groups).agg(first_ms=('first_ms','median'),precompute_ms=('precompute_ms','median'),
                            reference_peak=('reference_peak','max'),reference_model=('reference_model','max'),
                            reference_host=('reference_host','max'),warmup_median=('warmup_median','median'))
        assert stats.index.equals(extra.index)
        return stats.join(extra).reset_index()
    by_class = agg(keys+['category'])
    overall = agg(keys)
    assert overall.samples.nunique()==1 and (overall.calls==overall.samples*4).all()
    for data,filename in [(overhead,'precompute.csv'),(by_class,'timing_class.csv'),(overall,'timing.csv')]:
        data.to_csv(folder/filename,index=False)
    table.to_pickle(folder/'timed.pkl')
    return dict(tasks=tasks,shards=len(tasks),records=len(table),arms=len(overall),sampled=int(overall.samples.iloc[0]),
                exact_calls=len(table)+len(overhead),exclusivity_checks=int(overhead.drop_duplicates('task').gpu_samples.sum()),
                files={f:sha(folder/f) for f in ('timed.pkl','timing.csv','timing_class.csv','precompute.csv')})


def main():
    start = t0()
    source = snapshot(new_id())
    receipt = require('quality')
    jobs = plan('timer')
    exact_plan('timer',jobs,STUDY)
    summary = validated_timing(jobs,plans('quality'),STUDY,receipt)
    assert summary['sampled']==97
    accept('timer',source=source,execution=elapsed(start),command=sys.argv,**summary)
    print({k:v for k,v in summary.items() if k not in ('tasks','files')})


if __name__=='__main__':
    main()
