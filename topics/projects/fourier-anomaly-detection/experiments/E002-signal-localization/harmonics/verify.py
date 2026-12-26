"""Audit held-out matches, repeated RGB predictions and the exact K16Near winners."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import math
import sys
import zlib

from redistribution import runner as base
from redistribution.verify import certify_job, quality_checks, timing_checks
from signalops.dispatch import active
from signalops.pixels import sealed_predictions
from signalops.provenance import checked, digest, elapsed, new_id, read, sha, t0, write
from .catalog import HELD, METHODS, PACKS
from .run import STUDY, parent_stage


def validate_folds(j,path):
    req = j['request']
    seal = read(path/'seal.json')
    assert seal['request']==digest(req) and seal['methods']==j['methods']
    check = checked(path/'heldout.json',seal['files']['heldout.json'])
    ids = [x['uid'] for x in req['reference']]
    assert seal['reference']['uids']==ids and len(set(ids))==16
    hashes = {}
    for i,(r,u) in enumerate(zip(read(check),ids,strict=True)):
        assert r['uid']==u and r['train']==ids[:i]+ids[i+1:]
        assert set(r['values'])==set(req['methods'])
        for v in r['values'].values():
            assert all(math.isfinite(v[key]) and v[key]>=0 for key in ('mean','top'))
        index = r['diagnostics']['nearest_sha256']
        assert len(index)==64
        hashes[u] = index
    return sha(check),hashes


def check_folds(jobs):
    folds = []
    matched = defaultdict(dict)
    for j in jobs:
        if j['op'] in HELD:
            key = j['cat'],j['arm']
            h,idx = validate_folds(j,active(j))
            assert j['op'] not in matched[key]
            matched[key][j['op']] = idx
            folds.append(([*key,j['op']],h))
    assert len(matched)==28 and len(folds)==56
    for probes in matched.values():
        assert tuple(sorted(probes))==tuple(sorted(HELD))
        assert probes[HELD[0]]==probes[HELD[1]]
    return dict(heldout=digest(sorted(folds)),loo=448,shared_winners=448)


def reference_indices(path,records):
    with (path/'matches.z').open('rb') as f:
        for r in records:
            meta = r['meta']['nearest']
            offset,length = meta['index']
            f.seek(offset)
            data = zlib.decompress(f.read(length))
            assert len(data)==4*math.prod(meta['shape'])
            yield r['uid'],sha256(data).hexdigest()


def aligned(jobs):
    """No new tie key or reference was introduced. Replays must match on the very same maps."""
    prior = parent_stage()
    cert = read(prior/'quality-accepted.json')
    def key(j):
        return j['cat'],j['arm'],j['op']
    historic = {key(j):j for j in read(checked(prior/'quality-plan.json',cert['plan']))}
    current = {key(j):j for j in jobs}
    controls,queries,calibration = 0,0,0
    maximum = 0.
    winners = defaultdict(dict)
    for identity,j in current.items():
        c,a,op = identity
        path = active(j)
        req,pred = sealed_predictions(path)
        n = len(req['support'])
        if op in HELD:
            winners[c,a][op] = {r['uid']:r['meta']['diagnostics']['nearest_sha256'] for r in pred}
        if op=='K16Near':
            winners[c,a][op] = dict(reference_indices(path,pred[n:]))
        if identity not in historic:
            continue
        old = historic[identity]
        root = prior.parents[1]/'tasks'/old['task']
        receipt = read(checked(root/'accepted.json',cert['tasks'][old['task']]))
        previous = root/receipt['attempt']
        assert receipt==read(previous/'done.json') and receipt['task']==old['task']
        for name in ('request.json','seal.json'):
            checked(previous/name,receipt['files'][name])
        req0,pred0 = sealed_predictions(previous)
        assert digest(['quality',req0])==old['task']
        assert req=={**req0,'protocol':req['protocol']}
        for r0,r in zip(pred0,pred,strict=True):
            # Match the full ordered variants and the heatmap byte digest. Runtime diagnostics differ.
            for name in ('uid','effective','methods','scores'):
                assert r.get(name)==r0.get(name),(identity,r['uid'],name)
        old_ap = read(checked(previous/'pixel.json',receipt['files']['pixel.json']))
        assert old_ap['seal']==receipt['files']['seal.json']
        new_ap = read(path/'pixel.json')
        assert all(new_ap[k]==old_ap[k] for k in ('pixels','gt','positive','n'))
        assert all(new_ap['ranking'][k]==old_ap['ranking'][k] for k in ('version','images','regions','methods'))
        for m in req['methods']:
            maximum = max(maximum,abs(new_ap['ap'][m]-old_ap['ap'][m]))
        controls += len(req['methods'])
        queries += len(req['queries'])*len(req['methods'])
        calibration += n*len(req['methods'])
    assert maximum<=1e-12
    winner_counts = Counter()
    for (c,a),group in winners.items():
        assert set(group)=={*HELD,'K16Near'}
        assert group[HELD[0]]==group[HELD[1]]
        req = current[c,a,'K16Near']['request']
        for k in ('queries','support'):
            for item in req[k]:
                u = item['uid']
                idx = group[HELD[0]][u]
                assert len(idx)==64
                if k=='queries':
                    assert group['K16Near'][u]==idx
                winner_counts[k] += 1
    return dict(control_cells=controls,identical_maps=queries,identical_calibration=calibration,ap_max=maximum,
                query_indices=winner_counts['queries'],paired_calibration_indices=winner_counts['support'])


def preflight(kind,jobs):
    start = t0()
    tasks = {}
    peak = cases = outputs = 0
    summary = {}
    for j in jobs:
        path,tasks[j['task']],_ = certify_job(j)
        req = j['request']
        if kind=='pilot':
            rec = read(path/'pilot.json')
            assert rec['op']==j['op'] and rec['protocol']==req['protocol']
            for case,(w,h,const) in zip(rec['cases'],req['cases'],strict=True):
                assert case['size']==[w,h] and case['constant']==const and case['ms']>0
                peak = max(peak,case['peak'])
                cases += 1
                outputs += len(j['methods'])
        elif kind=='probe':
            rec = read(path/'probe.json')
            assert rec['request']==digest(req)
            peak = max(peak,rec['peak'])
            for case,q in zip(rec['cases'],req['queries'],strict=True):
                assert case['uid']==q['uid'] and case['effective']==q['effective']
                assert set(case['values'])==set(req['methods'])
                for record in case['values'].values():
                    assert math.isfinite(record['score']) and len(record['windows'])==3
                cases += 1
                outputs += len(j['methods'])
        else:
            peak = max(peak,read(path/'seal.json')['peak'])
            if kind=='stress':
                peak = max(peak,read(path/'pixel.json')['peak'])
    assert 0<peak<11*2**30 and len(tasks)==len(jobs)
    if kind=='holdout':
        summary = check_folds(jobs)
    elif kind=='stress':
        base.store_plan(kind,jobs,STUDY)
        summary = aligned(jobs)
        assert summary['control_cells']==2 and summary['identical_maps']==summary['query_indices']==270
    else:
        repeats = {'pilot':5,'probe':24}[kind]
        assert (cases,outputs)==(repeats*len(PACKS),repeats*len(METHODS))
        summary.update(cases=cases,maps=outputs)
    base.accept(kind,source=base.snapshot(new_id()),time=elapsed(start),command=sys.argv,
                tasks=tasks,peak=peak,**summary)
    print('verified',kind,peak,summary,flush=True)


def validate(kind,jobs):
    start = t0()
    source = base.snapshot(new_id())
    assert all(j['kind']==kind for j in jobs)
    if kind=='quality':
        rec = quality_checks(jobs,STUDY)
        n = rec['counts']
        assert len(jobs)==28*len(PACKS) and n['panels']==28*len(METHODS)
        assert n['queries']==926*4*len(METHODS) and n['window_pairs']==3*n['queries']
        assert n['ranked_images']==388*4*len(METHODS) and n['ranked_regions']==784*4*len(METHODS)
        assert n['calibration_scores']==234*4*len(METHODS)
        assert n['heldout']==28*sum(METHODS[m]['k'] for m in PACKS)
        assert all(rec['tasks'][k]==v for k,v in base.require('stress')['tasks'].items())
        rec.update(check_folds(jobs))
        assert rec['heldout']==base.require('holdout')['heldout']
        rec['replay'] = rep = aligned(jobs)
        assert rep['control_cells']==28*24 and rep['identical_maps']==4*926*24
        assert rep['identical_calibration']==4*234*24
        assert rep['query_indices']==4*926 and rep['paired_calibration_indices']==4*234
        print('replicated',rep,flush=True)
    else:
        assert kind=='timer'
        rec = timing_checks(jobs,base.plans('quality'),STUDY,base.require('quality'),[])
        assert rec['sampled']==104 and rec['arms']==4*len(METHODS)
        assert rec['records']==104*4*4*len(METHODS)
        assert rec['exact_calls']==rec['records']+28*len(METHODS)
        print('timing', {k:v for k,v in rec.items() if k not in ('files','tasks')},flush=True)
    base.accept(kind,source=source,time=elapsed(start),command=sys.argv,**rec)
