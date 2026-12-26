"""Verify the full task chain and match each pilot to its independent quality call."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from redistribution.space import guard
from redistribution.verify import certify_job
from signalops.pixels import sealed_predictions
from signalops.provenance import HERE, ROOT, checked, digest, elapsed, new_id, read, sha, t0, write
from . import stage


def pilots(name):
    jobs=stage.get_jobs(name,'pilot')
    receipt=read(stage.ST/name/'pilot-accepted.json')
    assert receipt['protocol']==stage.validate(name)
    assert stage.verify_jobs(jobs,'pilot')==receipt['receipts']
    maps={}
    for j in jobs:
        folder,fp,_=certify_job(j)
        assert receipt['receipts'][j['task']]==fp
        pilot=read(folder/'pilot.json')
        assert pilot['request']==digest(j['request'])
        for case in pilot['cases']:
            for method,r in case['values'].items():
                key=j['arm'],case['uid'],method
                assert key not in maps
                maps[key]=r
    return maps


def packet(j):
    guard()
    sample=j.pop('_pilot')
    folder,fp,proof=certify_job(j)
    seal,pixel=(read(folder/f) for f in ('seal.json','pixel.json'))
    req,values=sealed_predictions(folder)
    count=Counter()
    seen=[]
    for p in values[len(req['support']):]:
        for method,record in p['methods'].items():
            count['maps']+=1
            count['empty']+=int(record['empty'])
            count['pairs']+=len(record['windows'])
            assert len(record['windows'])==3
            k=req['arm'],p['uid'],method
            if k in sample:
                expected={k:v for k,v in record.items() if k!='integrals'}
                assert expected==sample[k],('pilot and quality differ',j['cat'],k)
                seen.append(k)
    count['calibration']=len(req['methods'])*len(req['support'])
    count['ranked_domains']=len(req['methods'])*pixel['regions']
    count['ranked_images']=len(req['methods'])*pixel['tiny']
    replay=None
    if j['audit']:
        audit=read(folder/'cpu.json')
        assert audit['code']==sha(HERE/'transfer/replay.py')
        assert audit['ap_code']==sha(HERE/'redistribution/backend_ap.py')
        assert audit['pixel']==sha(folder/'pixel.json') and audit['seal']==pixel['seal']==sha(folder/'seal.json')
        assert audit['arm']=='N' and j['cat']==audit['db']+'/'+audit['category']
        assert audit['method']==j['op'] and audit['cpu']['gt']==pixel['gt']
        assert audit['gpu']==pixel['ap'][j['op']]
        assert audit['abs_error']==abs(audit['cpu']['ap']-audit['gpu'])<=audit['atol']==1.e-12
        replay={k:audit[k] for k in ['db','category','method','arm','abs_error']}
        replay.update({k:audit['cpu'][k] for k in ['n','pixels','positive','ap']})
    return dict(task=j['task'],fp=fp,seen=seen,replay=replay,total=count,
                quality_peak=seal['peak'],quality_reserved=seal['reserved'],pixel_peak=pixel['peak'],
                session=proof['session'],gpu=proof['gpu'],pixel_gpu=proof['pixel_gpu'])


def verify(name):
    start=t0()
    path=stage.ST/name
    assert not (path/'certified.json').exists() and (path/'score-accepted.json').exists()
    sample=pilots(name)
    jobs=stage.get_jobs(name,'quality')
    plan=read(path/'quality-accepted.json')
    assert plan['protocol']==stage.validate(name) and len(jobs)==len(plan['receipts'])
    with ThreadPoolExecutor(6) as pool:
        results=list(pool.map(packet,[dict(j,_pilot=sample) for j in jobs]))
    assert {row['task']:row['fp'] for row in results}==plan['receipts']
    assert sorted(k for r in results for k in r['seen'])==sorted(sample)
    count=sum([r['total'] for r in results],start=Counter())
    score=read(path/'score-accepted.json')
    assert count['maps']==score['rows']['images'] and count['ranked_domains']==score['rows']['regions']
    proof=[r['replay'] for r in results if r['replay']]
    assert sorted(r['db'] for r in proof)==sorted(set(j['cat'].split('/')[0] for j in jobs))
    source=stage.snapshot(new_id())
    record=dict(stage=name,protocol=plan['protocol'],code=sha(__file__),source=source['id'],
                pilot=sha(path/'pilot-accepted.json'),quality=sha(path/'quality-accepted.json'),
                score=sha(path/'score-accepted.json'),counts=count,pilot_maps=len(sample),
                pilot_packets=len(stage.get_jobs(name,'pilot')),quality_packets=len(jobs),
                cpu=proof,peak={k:max(r[k] for r in results) for k in ['quality_peak','quality_reserved','pixel_peak']},
                time=elapsed(start))
    stage.once(path/'certified.json',record)
    print('verified',name,digest(record),count,record['peak'],len(sample),'pilot maps matched',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=stage.STAGES)
    verify(parser.parse_args().stage)
