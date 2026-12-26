"""Trusted quality and timing receipts. Evaluation can never mutate an RGB packet."""
from __future__ import annotations
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
import sys
import zlib

import numpy as np

from signalops.audit import replay_packet
from signalops.dispatch import active,completed,task_dir
from signalops.pixels import sealed_predictions
from signalops.provenance import ARMS, ROOT, checked, sha, write, read, new_id, elapsed, t0, digest
from signalops.validate import threshold
from signalops.windows import AREAS, side
from .prepare import BASE
from .runner import STUDY, accept, plan, plans, snapshot
from .catalog import CONTROLS, OUTPUTS


def certify_job(j):
    assert completed(j)
    path = active(j)
    proof = read(path/'done.json')
    cert = task_dir(j)/'accepted.json'
    assert proof == read(cert)
    assert proof['kind']==j['kind'] and proof['task']==j['task']
    assert j['request']==read(path/'request.json')
    assert digest([j['kind'],j['request']])==j['task']
    assert proof['gpu'] in range(1,8) and proof['uuid']==read(
        ROOT/'logs'/proof['session']/'start.json')['devices'][str(proof['gpu'])]
    assert read(ROOT/'logs'/proof['session']/'start.json')['protocol']==j['request']['protocol']
    roles = ('quality','pixel') if j['kind']=='quality' else ('timer',)
    assert len(roles)==len(proof['pids'])
    for role,pid in zip(roles,proof['pids']):
        worker = read(path/f'{role}-worker.json')
        assert worker['ok'] and worker['pid']==pid and worker['gpu']==proof['uuid']
        assert worker['tf32'] is False and worker['threads']==1 and worker['fft_cache']==128
        assert '3090' in worker['device'] and worker['torch']=='2.4.1+cu121'
    return path,sha(cert),proof


def quality_packet(j):
    path,receipt,proof = certify_job(j)
    req,pred = sealed_predictions(path)
    h = read(path/'seal.json')
    pixel = read(path/'pixel.json')
    ncal,nq = len(req['support']),len(req['queries'])
    assert h['support']==ncal>=19 and h['queries']==nq and h['methods']==j['methods']
    assert pixel['seal']==sha(path/'seal.json') and pixel['n']==nq
    assert set(pixel['ap'])==set(req['methods']) and all(0<=p<=1 for p in pixel['ap'].values())
    assert pixel['pixels']==nq*math.prod(req['native']) and 0<pixel['positive']<pixel['pixels']
    uids = [k['uid'] for k in req['reference']]
    assert h['reference']['uids']==uids
    holdouts = read(path/'heldout.json')
    if len(uids)>1:
        assert len(holdouts)==len(uids)
        for i,r in enumerate(holdouts):
            assert r['uid']==uids[i] and r['train']==uids[:i]+uids[i+1:]
    else:
        assert holdouts==[]
    assert ncal+nq+len(uids)==len({k['uid'] for field in ('support','queries','reference') for k in req[field]})
    names = req['methods']
    cuts = {m:threshold([r['scores'][m] for r in pred[:ncal]]) for m in names}
    assert all(math.isfinite(v) and v>=0 for v in cuts.values())
    w,hgt = req['native']
    assert all(set(p['scores'])==set(names) for p in pred[:ncal])
    records = 0
    for p in pred[ncal:]:
        assert set(p['methods'])==set(names)
        for m,v in p['methods'].items():
            assert len(v['map_sha256'])==64 and math.isfinite(v['score']) and v['score']>=0
            assert [(row[0],row[1]) for row in v['windows']]==list(AREAS)
            for area,_,x,y,xx,yy,s,v1,v2,t1,t2 in v['windows']:
                assert s==side(w,hgt,area)
                assert min(x,y,xx,yy)>=0 and max(x,xx)+s<=w and max(y,yy)+s<=hgt
                assert max(abs(x-xx),abs(y-yy))>=s and 0<=v1<=1 and 0<=v2<=1 and min(t1,t2)>=1
                records += 1
    if 'nearest' in pred[ncal]['meta']:
        with (path/'matches.z').open('rb') as f:
            for p in pred[ncal:]:
                info = p['meta']['nearest']
                offset,length = info['index']
                f.seek(offset)
                indices = np.frombuffer(zlib.decompress(f.read(length)),dtype='<i4')
                assert indices.size==math.prod(info['shape'])
                assert indices.min()>=0 and indices.max()<len(uids)*indices.size
    check = replay_packet(path)
    assert check['window_pairs']==records
    return dict(task=j['task'],receipt=receipt,category=j['cat'],arm=j['arm'],operator=j['op'],
                cuts=cuts,counts=dict(**check,calibration_scores=ncal*len(names),heldout=len(holdouts),
                queries=nq*len(names),panels=len(names)),gt=[pixel[k] for k in ('gt','pixels','positive','n')],
                session=proof['session'])


def quality_checks(jobs,folder,base_controls,workers=12):
    counters,tasks,cuts,gt = Counter(),{},{},{}
    for j in jobs:
        assert j['kind']=='quality'
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,r in enumerate(pool.map(quality_packet,jobs,chunksize=1),1):
            c,a = r['category'],r['arm']
            assert gt.setdefault(c,r['gt'])==r['gt']
            dest = cuts.setdefault(c,{}).setdefault(a,{})
            assert not set(dest).intersection(r['cuts'])
            dest.update(r['cuts'])
            tasks[r['task']] = r['receipt']
            counters.update(r['counts'])
            results.append(r)
            if i%100==0:
                print('verified',i,len(jobs),flush=True)
    assert len(tasks)==len(jobs) and all(set(v)==set(ARMS) for v in cuts.values())
    # The parent was fitted on precisely the same calibration images and backend.
    checked_controls = 0
    src = checked(BASE/'stages/P2b/scored/thresholds.csv','c0c6d04dab5133e66437fa389a8c5056da02c3b9faaede0844694980fde5c9e9')
    with src.open() as f:
        for r in csv.DictReader(f):
            if r['ref']=='main' and r['method'] in base_controls:
                v = cuts[r['category']][r['arm']][r['method']]
                assert v==float(r['threshold']), (r,v)
                checked_controls += 1
    assert checked_controls==len(cuts)*len(ARMS)*len(base_controls)
    print('independent grid replay',counters,'matched thresholds',checked_controls,flush=True)
    write(folder/'quality-checks.json',results)
    write(folder/'thresholds.json',cuts)
    return dict(tasks=tasks,counts=dict(counters),checked_controls=checked_controls,
                thresholds=sha(folder/'thresholds.json'),checks=sha(folder/'quality-checks.json'))


def exact_plan(kind,jobs,folder):
    expected = [{k:v for k,v in j.items() if k!='request'} for j in jobs]
    assert expected == read(folder/(kind+'-plan.json'))


def main():
    start,label = t0(),new_id()
    software = snapshot(label)
    jobs = plan('quality')
    exact_plan('quality',jobs,STUDY)
    assert len(jobs)==7*4*len(set(OUTPUTS.values()))
    result = quality_checks(jobs,STUDY,CONTROLS)
    counts = result['counts']
    assert counts['panels']==7*4*len(OUTPUTS) and counts['queries']==348*4*len(OUTPUTS)
    assert counts['calibration_scores']==234*4*len(OUTPUTS)
    assert counts['heldout']==7*4*(4+16)*10
    accept('quality',source=software,time=elapsed(start),command=sys.argv,**result)


if __name__=='__main__':
    main()
