"""Audit receipts on gpu39. Separate pixel and query workers, immutable task digests."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import math
import subprocess
import sys

from signalops.dispatch import completed, active, task_dir
from signalops.pixels import sealed_predictions
from signalops.provenance import (ARMS, ROOT, HERE, checked, digest, elapsed, new_id,
                                  read, sha, t0, write)
from signalops.validate import threshold
from .catalog import METHODS, PACKS, REPEATED
from .runner import (STUDY, accept, backend_jobs, plan, plans, require, snapshot,
                     store_plan, verify)


def certify_job(j):
    assert completed(j)
    path = active(j)
    cert = task_dir(j)/'accepted.json'
    proof = read(path/'done.json')
    req, kind = j['request'], j['kind']
    assert proof==read(cert) and proof['attempt']==path.name and proof['kind']==kind
    assert req==read(path/'request.json') and digest(req)==proof['request']
    assert digest([kind,req])==j['task']==proof['task']
    logdir = ROOT/'logs'/proof['session']
    start = read(logdir/'start.json')
    finish = read(logdir/'finish.json')
    checked(logdir/'start.json',finish['files']['start.json'])
    assert start['protocol']==req['protocol'] and start['kind']==kind
    assert not set(start['producers']).intersection(start['scorers'])
    assert {k:v for k,v in j.items() if k!='request'} in read(checked(logdir/'plan.json',start['plan']))
    roles = [(kind,proof['gpu'],proof['uuid'])]
    if kind=='quality':
        roles.append(('pixel',proof['pixel_gpu'],proof['pixel_uuid']))
        assert roles[0][1]!=roles[1][1] and roles[0][2]!=roles[1][2]
    if kind=='timer':
        assert proof['gpu']==j['gpu'] and finish['status']=='passed'
        for filename in ('gpu-processes.jsonl',f"gpu{proof['gpu']}.log"):
            checked(logdir/filename,finish['files'][filename])
    for (role,g,u),pid,service in zip(roles,proof['pids'],proof['services'],strict=True):
        assert g in range(10) and g in start['scorers' if role=='pixel' else 'producers']
        assert u==start['devices'][str(g)]==read(ROOT/'meta/hardware.json')['devices'][str(g)]
        account = read(checked(logdir/f'gpu{g}.json', finish['files'][f'gpu{g}.json']))
        assert (account['gpu'],account['uuid'],account['pid'],account['role'])==(g,u,pid,role)
        if kind=='timer':
            assert account['rc']==0
        assert account['cmd']==service['cmd'] and (service['gpu'],service['pid'],service['role'])==(u,pid,role)
        worker = read(path/f'{role}-worker.json')
        assert worker['ok'] and worker['pid']==pid and worker['gpu']==u
        assert worker['tf32'] is False and worker['threads']==1 and worker['fft_cache']==128
        assert '2080 Ti' in worker['device'] and worker['torch']=='2.4.1+cu121'
        p = worker['precision']
        assert p['arch']==[7,5] and p['autocast'] is False and p['tf32'] is False
        assert p['batch']==1 and p['default']=='torch.float32' and p['build']=='12.1'
    return path,sha(cert),proof


def preflight(kind,jobs):
    start = t0()
    fp = verify()
    summary = {}
    tasks = {}
    peak = cases = maps = 0
    for j in jobs:
        assert j['kind']==kind and j['request']['protocol']==fp
        path,tasks[j['task']],_ = certify_job(j)
        req = j['request']
        if kind=='pilot':
            data = read(path/'pilot.json')
            assert data['op']==j['op'] and data['protocol']==fp
            for row,(w,h,constant) in zip(data['cases'],req['cases'],strict=True):
                assert row['size']==[w,h] and row['constant']==constant and row['ms']>0
                assert 0<row['peak']<11*2**30
                peak = max(peak,row['peak'])
                cases += 1
                maps += len(j['methods'])
        elif kind=='probe':
            data = read(path/'probe.json')
            assert data['request']==digest(req) and 0<data['peak']<=data['reserved']<11*2**30
            peak = max(peak,data['peak'])
            for row,key in zip(data['cases'],req['queries'],strict=True):
                assert row['uid']==key['uid'] and row['effective']==key['effective']
                assert set(row['values'])==set(j['methods'])
                for r in row['values'].values():
                    assert len(r['map_sha256'])==64 and math.isfinite(r['score']) and r['score']>=0
                    assert len(r['windows'])==3
                cases += 1
                maps += len(j['methods'])
        else:
            assert kind=='holdout'
            peak = max(peak,read(path/'seal.json')['peak'])
    assert len(tasks)==len(jobs)
    if kind=='holdout':
        from .loo import holdout_summary
        summary = holdout_summary({(j['arm'],j['cat'],j['op']):active(j) for j in jobs}, STUDY/'holdout')
        summary['loo_source'] = summary.pop('source')
        assert summary.pop('protocol')==fp and summary['loo']==448 and summary['packets']==56
    else:
        assert (cases,maps)==((55,160) if kind=='pilot' else (264,768))
        summary.update(cases=cases,maps=maps)
    accept(kind,source=snapshot(new_id()),time=elapsed(start),command=sys.argv,
           tasks=tasks,peak=peak,**summary)
    print('verified',kind,len(tasks),'packets','peak',peak,summary,flush=True)


PUBLISHED = {
    'thresholds':'1e81cd6e4a372de37e53bea2d5360d1ce14c09a705b86bc05c7081fc853008d2',
    'pixel':'8ba46e7123a327f6437ff823e70cb1034023fbdfc1e7c8a450a84a4d485d6322',
}


def compare_controls(jobs, dest):
    """Check mask counts, report numeric drift separately from UID-dependent tied windows."""
    previous = {}
    for name,fp in PUBLISHED.items():
        path = checked(HERE/'results/binding/tables'/(name+'.csv.gz'),fp)
        with gzip.open(path,'rt') as stream:
            rows = [r for r in csv.DictReader(stream) if r['method'] in REPEATED]
        previous[name] = {(r['category'],r['arm'],r['method']):r for r in rows}
        assert len(previous[name])==len(rows)==len(REPEATED)*28
    rows = []
    for j in jobs:
        if not set(j['methods']).intersection(REPEATED):
            continue
        path = active(j)
        req,pred = sealed_predictions(path)
        cal = pred[:len(req['support'])]
        pixel = read(path/'pixel.json')
        for m in req['methods']:
            if m not in REPEATED:
                continue
            key = j['cat'],j['arm'],m
            old = previous['pixel'][key]
            spec = previous['thresholds'][key]
            k = len(req['reference'])
            assert k==METHODS[m]['k'] and k in (0,16)
            assert old['ref']==spec['ref']==('main' if k==0 else 'K16')
            assert int(spec['n'])==len(cal) and int(spec['order'])==(95*(len(cal)+1)+99)//100
            assert [int(old[k]) for k in ('pixels','positive','images')]==[pixel[k] for k in ('pixels','positive','n')]
            new_ap = pixel['ap'][m]
            new_cut = threshold([r['scores'][m] for r in cal])
            cut,ap = float(spec['threshold']),float(old['ap'])
            queries = [p['methods'][m]['score'] for p in pred[len(cal):]]
            changed = sum((s>new_cut)!=(s>cut) for s in queries)
            rows.append(dict(category=j['cat'],arm=j['arm'],method=m,cal=len(cal),n=len(queries),
                threshold_41=cut,threshold_39=new_cut,threshold_delta=new_cut-cut,
                ap_41=ap,ap_39=new_ap,ap_delta=new_ap-ap,switched_if_historical_cut=changed))
    assert len(rows)==len(set((r['category'],r['arm'],r['method']) for r in rows))
    with dest.open('w') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(sorted(rows,key=lambda r:(r['category'],r['arm'],r['method'])))
    summary = dict(table=sha(dest),source=PUBLISHED,matched=len(rows),
                   threshold_max_abs=max(abs(r['threshold_delta']) for r in rows),
                   threshold_outside=sum(abs(r['threshold_delta'])>1e-6+1e-5*abs(r['threshold_39']) for r in rows),
                   switched_if_historical_cut=sum(r['switched_if_historical_cut'] for r in rows),
                   ap_max_abs=max(abs(r['ap_delta']) for r in rows),
                   ap_review=sum(abs(r['ap_delta'])>1e-6+1e-5*abs(r['ap_39']) for r in rows),
                   ap_exact=sum(r['ap_delta']==0 for r in rows))
    print('cross-host',summary,flush=True)
    return summary


def review_history(history):
    # These cross-host checks flag material differences for review. The independent
    # exact AP gate uses the same score raster and a much tighter bound of 1e-12.
    assert not any(history[k] for k in ('threshold_outside','switched_if_historical_cut','ap_review')), history


def backend_gate():
    start = t0()
    fp = verify()
    jobs = backend_jobs(plan('quality'))
    store_plan('backend',jobs)
    tasks = {j['task']:certify_job(j)[1] for j in jobs}
    assert len(tasks)==26
    target = ROOT/'audits/backend'
    old = set(target.glob('*/report.json'))
    full = STUDY/'quality-plan.json'
    source = snapshot(new_id())
    subprocess.run([sys.executable,'-B','-u','-m','redistribution.backend','--plan',str(full),'--workers','10'],
                   check=True,cwd=HERE)
    path, = set(target.glob('*/report.json'))-old
    check = read(path)
    assert check['protocol']==fp and check['status']=='passed' and check['plan']==sha(full)
    assert check['code']==sha(HERE/'redistribution/backend.py')
    evidence = read(checked(path.with_name('details.json'),check['details']))
    assert {k:v['accepted'] for k,v in evidence['tasks'].items()}==tasks
    assert check['fabric_ap']['status']=='passed' and check['fabric_ap']['cpu']['pixels']==782106624
    history = compare_controls(jobs, STUDY/'anchor-controls.csv')
    assert history['matched']==91
    review_history(history)
    accept('backend',report=str(path),report_sha=sha(path),tasks=tasks,history=history,
           source=source,command=sys.argv,time=elapsed(start))


def quality_packet(j):
    # The old verifier checks every window and nearest index. Only the host proof differs.
    from expansion import verify as old
    old.certify_job = certify_job
    result = old.quality_packet(j)
    path = active(j)
    from .score import check_ranking
    ranking = read(path/'pixel.json')['ranking']
    template = ranking['methods'][j['methods'][0]]
    layout = [(r['uid'],r['component'],r['pixels'],r['background']) for r in template]
    assert len(layout)==len({(u,k) for u,k,_,_ in layout}) and layout
    check_ranking(ranking,j['methods'],layout)
    result['counts'].update(ranked_images=ranking['images']*len(j['methods']),
                            ranked_regions=ranking['regions']*len(j['methods']))
    from .loo import PACKS as crossing, audit_packet
    if j['op'] in crossing:
        audit_packet(path)
        result['heldout_sha256'] = sha(path/'heldout.json')
    return result


def quality_checks(jobs,folder):
    counters,tasks,cuts,gt = Counter(),{},{},{}
    results = []
    with ProcessPoolExecutor(max_workers=12) as pool:
        for i,r in enumerate(pool.map(quality_packet,jobs,chunksize=1),1):
            c,a = r['category'],r['arm']
            assert gt.setdefault(c,r['gt'])==r['gt']
            dest = cuts.setdefault(c,{}).setdefault(a,{})
            assert not set(dest).intersection(r['cuts'])
            dest.update(r['cuts'])
            tasks[r['task']] = r['receipt']
            counters.update(r['counts'])
            results.append(r)
            if i%25==0:
                print('verified',i,len(jobs),flush=True)
    assert len(tasks)==len(jobs)
    assert len(cuts)==7 and all(set(v)==set(ARMS) for v in cuts.values())
    print('independent grid replay',counters,flush=True)
    write(folder/'quality-checks.json',results)
    write(folder/'thresholds.json',cuts)
    return dict(tasks=tasks,counts=dict(counters),thresholds=sha(folder/'thresholds.json'),
                checks=sha(folder/'quality-checks.json'))


def timing_checks(jobs,quality,folder,receipt,hybrid):
    import pandas as pd
    from expansion import timing
    original = timing.certify_job
    try:
        timing.certify_job = certify_job
        result = timing.validated_timing(jobs,quality,folder,receipt)
    finally:
        timing.certify_job = original
    for filename in result['files']:
        path = folder/filename
        data = pd.read_pickle(path) if path.suffix=='.pkl' else pd.read_csv(path,float_precision='round_trip')
        if filename=='precompute.csv':
            assert data.gpu_samples.min()>0
        if hybrid:
            assert set(hybrid)<=set(data.method)
            data.loc[data.method.isin(hybrid),'platform']='hybrid'
            if path.suffix=='.pkl':
                data.to_pickle(path)
            else:
                data.to_csv(path,index=False)
            result['files'][filename] = sha(path)
    return result


def validate(kind,jobs):
    start = t0()
    source = snapshot(new_id())
    assert all(j['kind']==kind for j in jobs)
    if kind=='quality':
        backend = require('backend')
        checked(backend['report'],backend['report_sha'])
        result = quality_checks(jobs,STUDY)
        counts = result['counts']
        assert len(jobs)==28*len(PACKS) and counts['panels']==28*len(METHODS)
        assert counts['queries']==926*4*len(METHODS) and counts['window_pairs']==3*counts['queries']
        assert counts['calibration_scores']==234*4*len(METHODS)
        assert counts['heldout']==28*sum(METHODS[m]['k'] for m in PACKS)
        assert counts['ranked_images']==388*4*len(METHODS)
        assert counts['ranked_regions']==784*4*len(METHODS)
        rows = read(checked(STUDY/'quality-checks.json',result['checks']))
        held = [((r['arm'],r['category'],r['operator']),r['heldout_sha256'])
                for r in rows if 'heldout_sha256' in r]
        assert len(held)==56 and digest(sorted(held))==require('holdout')['heldout']
        assert all(result['tasks'][k]==v for k,v in backend['tasks'].items())
        result['history'] = compare_controls(jobs, STUDY/'all-controls.csv')
        assert result['history']['matched']==28*len(REPEATED)
        review_history(result['history'])
    else:
        assert kind=='timer'
        result = timing_checks(jobs,plans('quality'),STUDY,require('quality'),
                               [m for m in METHODS if m.startswith('K16x')])
        assert result['sampled']==104 and result['arms']==4*len(METHODS)
        assert result['records']==104*4*4*len(METHODS)
        assert result['exact_calls']==result['records']+28*len(METHODS)
        print('timing', {k:v for k,v in result.items() if k not in ('files','tasks')},flush=True)
    accept(kind,source=source,time=elapsed(start),command=sys.argv,**result)
