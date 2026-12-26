"""Audited launch/verification for the full-development frequency study."""
from __future__ import annotations
import argparse
import fcntl
import math
from pathlib import Path
import shutil
import sys

from signalops.provenance import (ROOT,HERE,ARMS,PLAN_SHA,checked,sha,digest,read,write,t0,
                                  elapsed,new_id,stamp)
from signalops.dispatch import completed,active,META,STAGES,POOL
from expansion import runner as coordinator
from expansion.verify import quality_checks,exact_plan
from expansion.timing import validated_timing
from expansion import score as join
from .catalog import METHODS,PACKS,PAIRS,PRIMARY,TIMERS,CONTROLS
from .prepare import BASE,PREV

STUDY = STAGES/'frequency'
LOCK = STUDY/'lock.json'
OBS = STAGES/'observations'
EXPECTED = dict(scope='9fe444434003a56dec742947eaad7e8c126599ff29c89354fe03054839eb0c0d',
                decoded='fb6c0b1179b22e68a385593b7d13d9b7c8f4747402aea20f972a7de83e875336',
                inputs='70ae677fc66edd7daac5cee8641c372194026df80048cd31cd22d4d3a9ad6887')


def snapshot(label):
    record = coordinator.snapshot(label)
    target = ROOT/'source'/label
    for src in sorted((HERE/'explore').rglob('*')):
        if src.suffix in ('.md','.py','.cu','.sh'):
            name = src.relative_to(HERE)
            (target/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,target/name)
            record['files'][str(name)] = sha(target/name)
    record['source'] = digest(record['files'])
    write(target/'fingerprints.json',record['files'])
    return record


def inputs():
    prep = read(META/'prepared.json')
    for k,f in [('scope','pool'),('decoded','pixels'),('inputs','inputs')]:
        assert prep[k]==EXPECTED[k]==digest(read(META/(f+'.json')))
    assert prep['parent']==BASE.name and prep['bank_run']==PREV.name
    assert sha(HERE/'explore/prepare.py')==prep['version']
    scope = read(META/'pool.json')
    pixels = read(META/'pixels.json')
    assert len(scope)==7 and len(pixels)==1272
    assert {u for s in scope.values() for u in s['queries']+s['cal']+s['bank']}==set(pixels)
    return scope,pixels


def protocol():
    inputs()
    checked(HERE/'PLAN.md',PLAN_SHA)
    checked(META/'anonymous.key',read(META/'inputs.json')['key_sha256'])
    checked(META/'pip.freeze','f6e5a21449900e55e4971ad066c62942b42a287b263d1635120c2080822f4038')
    anchor = read(OBS/'parents.json')
    assert anchor['source']==sha(HERE/'explore/starting_points.py') and anchor['verified_identities']==168
    for f,h in anchor['outputs'].items():
        checked(OBS/f,h)
    parent = read(PREV/'stages/extension/lock.json')
    assert parent['hash']==digest(parent['protocol'])=='c2defc29138a07b39db8d41e8670d7fc4f3007b357482fc643446e45ebae373d'
    for name,fp in parent['protocol']['implementation'].items():
        checked(HERE/'expansion'/name,fp)
    for name,fp in parent['protocol']['code'].items():
        checked(HERE/name,fp)
    for name,fp in parent['protocol']['builds'].items():
        checked(ROOT/'build'/name,fp)
    paths = ['__init__.py','catalog.py','context.py','bands.py','placement.py','prepare.py',
             'runner.py','worker.py','starting_points.py','PLAN.md','CONTEXT.md','BANDS.md']
    return dict(stage='frequency',plan=PLAN_SHA,inputs=EXPECTED,historical=anchor,
          methods=METHODS,packets=PACKS,timing=TIMERS,contrasts=PAIRS,primary=PRIMARY,
          shared=parent['hash'],backend='FP32 sm86 TF32 off cuFFT128 threads=1 batch=1',
          source={name:sha(HERE/'explore'/name) for name in paths},
          runtime={name:sha(HERE/name) for name in ('expansion/runner.py','expansion/score.py',
              'expansion/timing.py','expansion/verify.py','expansion/tables.py','run.sh','reserve.sh')},
          split='P2b dev only',arms=ARMS,threshold='k=ceil(.95*(n+1)), strict >, own cal',
          bootstrap=2000,seed=42,areas=[10,5,20],hot=0.01,alarm=0.001,
          cold='first',warmup=5,rounds=[1,-1,1,-1],no_p3=True,no_new_ranking=True)


def lock(tests):
    assert not LOCK.exists()
    assert ' passed' in tests.read_text() and 'failed' not in tests.read_text()
    value = protocol()
    record = dict(hash=digest(value),protocol=value,source=snapshot(new_id()),tests=str(tests),
                  test_sha=sha(tests),at=stamp())
    write(LOCK,record)
    print('locked',record['hash'],len(METHODS),'methods',len(PAIRS),'pairs',len(PRIMARY),'focal')


def verify():
    value = read(LOCK)
    checked(value['tests'],value['test_sha'])
    assert value['hash']==digest(value['protocol'])==digest(protocol())
    return value['hash']


def plans(kind):
    return read(STUDY/(kind+'-plan.json'))


def accept(kind,**extra):
    write(STUDY/(kind+'-accepted.json'),dict(status='passed',kind=kind,protocol=verify(),
          at=stamp(),plan=sha(STUDY/(kind+'-plan.json')),**extra))


def require(kind):
    record = read(STUDY/(kind+'-accepted.json'))
    assert record['status']=='passed' and record['protocol']==verify()
    assert record['plan']==sha(STUDY/(kind+'-plan.json'))
    return record


def estimates():
    require('pilot')
    cost = {}
    for job in plans('pilot'):
        assert coordinator.completed_metadata(job)
        p = read(active(job)/'pilot.json')
        assert p['op']==job['op']
        value = max(case['ms'] for case in p['cases'][-2:])
        for m in job['methods']:
            cost[m] = value/len(job['methods'])
    assert set(cost)==set(METHODS)
    return cost


def plan(kind):
    fp = verify()
    jobs = []
    if kind=='pilot':
        for op,names in PACKS.items():
            cases = [[213,159,True],[371,504,False],[728,609,False],[4224,1056,False],[2448,2048,False]]
            req = dict(protocol=fp,op=op,methods=names,cases=cases)
            jobs.append(dict(kind=kind,smoke=True,cat='synthetic',arm='-',ref='-',op=op,
                             methods=names,cost=len(names)*(1+METHODS[op]['k']),request=req))
    else:
        scope,pixels = inputs()
        ms = estimates()
        timer = kind=='timer'
        if timer:
            passed = require('quality')
            gates = read(checked(STUDY/'thresholds.json',passed['thresholds']))
        for c,s in scope.items():
            for arm in ARMS:
                groups = TIMERS if timer else PACKS
                for op,names in groups.items():
                    k = METHODS[names[0]]['k']
                    assert all(METHODS[m]['k']==k for m in names)
                    uids = s['timed'] if timer else s['queries']
                    cal = [] if timer else s['cal']
                    refs = s['bank'][:k]
                    all_u = [*uids,*cal,*refs]
                    assert len(set(all_u))==len(all_u)
                    def item(u):
                        v = pixels[u]
                        return dict(uid=u,rgb=v['rgb'],effective=v['shapes'][arm]['rgb'])
                    size, = {(pixels[u]['shapes'][arm]['width'],pixels[u]['shapes'][arm]['height']) for u in all_u}
                    req = dict(protocol=fp,op=op,arm=arm,size=list(size),native=[s['width'],s['height']],
                               methods=names,reference=list(map(item,refs)),queries=list(map(item,uids)),
                               support=list(map(item,cal)))
                    if timer:
                        req['thresholds'] = {m:gates[c][arm][m] for m in names}
                    mp = math.prod(size)/1e6
                    native = s['width']*s['height']/1e6
                    weight = (sum(ms[m] for m in names)*max(mp/5,0.12)+len(names)*(native*2+mp*(.25 if timer else 6))+1)
                    weight *= (4*len(uids)+6) if timer else len(uids)+len(cal)+k
                    jobs.append(dict(kind=kind,smoke=False,cat=c,arm=arm,ref=str(k),op=op,methods=names,
                                     request=req,cost=weight))
    if kind=='timer':
        weights = {(a,g):sum(j['cost'] for j in jobs if j['arm']==a and j['op']==g)
                   for a in ARMS for g in TIMERS}
        load = {g:0 for g in POOL}
        mapping = {}
        for key,total in sorted(weights.items(),key=lambda item:-item[1]):
            gpu = min(load,key=load.get)
            mapping[key] = gpu
            load[gpu] += total
        for j in jobs:
            j['gpu'] = mapping[j['arm'],j['op']]
    for j in jobs:
        j['task'] = digest([kind,j['request']])
    assert len({j['task'] for j in jobs})==len(jobs)
    return sorted(jobs,key=lambda j:-j['cost'])


def run(kind,check=False):
    jobs = plan(kind)
    print(kind,len(jobs),'tasks',sum(len(j['methods']) for j in jobs),'cells',flush=True)
    if check:
        return
    coordinator.launch(kind,jobs,study=STUDY,record_source=snapshot,validate=verify,module='explore.worker')
    if kind=='pilot':
        for j in jobs:
            assert completed(j)
            receipt = read(active(j)/'pilot.json')
            assert receipt['protocol']==verify() and receipt['op']==j['op']
            assert len(receipt['cases'])==len(j['request']['cases'])
        accept(kind,tasks=len(jobs),cases=sum(len(j['request']['cases']) for j in jobs))


def validate(kind):
    start = t0()
    source = snapshot(new_id())
    jobs = plan(kind)
    exact_plan(kind,jobs,STUDY)
    if kind=='quality':
        result = quality_checks(jobs,STUDY,CONTROLS)
        counts = result['counts']
        assert counts['panels']==7*4*len(METHODS)
        assert counts['queries']==926*4*len(METHODS)
        assert counts['calibration_scores']==234*4*len(METHODS)
        assert counts['heldout']==7*4*sum(METHODS[m]['k'] for m in PACKS)
    else:
        result = validated_timing(jobs,plans('quality'),STUDY,require('quality'))
        assert result['sampled']==sum(len(s['timed']) for s in inputs()[0].values())
    accept(kind,source=source,execution=elapsed(start),cmd=sys.argv,**result)
    print(kind,'accepted',elapsed(start),flush=True)


def score():
    start = t0()
    source = snapshot(new_id())
    cert = require('quality')
    scope = inputs()[0]
    out = STUDY/'scored'
    result = join.join(scope,plans('quality'),CONTROLS,METHODS,out,cert,STUDY)
    write(out/'score.json',dict(**result,execution=elapsed(start),cmd=sys.argv,
                                protocol=cert['protocol'],source=source))
    print('development restore',result['n'],result['tiny'],result['groups'],flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['lock','pilot','quality','timer','verify-quality','verify-timer','score'])
    parser.add_argument('--tests',type=Path)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    with (ROOT/('score.lock' if args.mode=='score' else 'dispatch.lock')).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=='lock':
            lock(args.tests)
        elif args.mode=='score':
            score()
        elif args.mode.startswith('verify-'):
            validate(args.mode[7:])
        else:
            run(args.mode,args.check)


if __name__=='__main__':
    main()
