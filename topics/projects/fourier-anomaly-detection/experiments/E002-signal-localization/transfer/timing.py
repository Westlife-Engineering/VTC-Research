"""Matched wall-clock measurements on already decided transfer stages."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import fcntl
from io import StringIO
import json
import math

import numpy as np
import pandas as pd

from expansion.timing import exclusive
from redistribution.dispatch import launch
from redistribution.hardware import idle
from redistribution.space import guard
from redistribution.verify import certify_job
from signalops.dispatch import active, completed
from signalops.pixels import sealed_predictions
from signalops.provenance import ARMS, ROOT, checked, digest, read, sha
from signalops.validate import threshold
from . import stage

DIRECTIONS = [1,-1,1,-1]
TIMER_CODE = ['timing.py','tests/test_timing.py','TIMING.md']


def rounds(name):
    decision = read(stage.ST/name/'decision.json')
    assert decision['stage']==name and decision['status']=='passed'
    done = [s for s in ('A0','A1','A2') if (stage.ST/s/'quality-accepted.json').exists()] if name=='A' else [name]
    assert done==decision['rounds'] and done and (name!='A' or done[0]=='A0')
    return done


def select(members):
    """First UID per group in the frozen query ordering. No size or score filtering."""
    seen = set()
    counts = Counter()
    ids = []
    for uid,row in sorted(members.items()):
        if row['role']!='query' or row['group'] in seen:
            continue
        label = row['positive']
        if counts[label]<8:
            seen.add(row['group'])
            counts[label] += 1
            ids.append(uid)
    assert counts[True] and counts[False] and len(seen)==len(ids)
    return ids


def reference(req, predictions, selected):
    """Reconstruct the original strict gate and retain the entire primary window record."""
    n = len(req['support'])
    assert 19<=n<=32 and len(predictions)==n+len(req['queries'])
    assert [x['uid'] for x in predictions]==[x['uid'] for x in req['support']+req['queries']]
    cal,queries = predictions[:n],predictions[n:]
    assert [x['uid'] for x in queries if x['uid'] in selected]==selected
    assert all(set(x['scores'])==set(req['methods']) for x in cal)
    assert all(set(x['methods'])==set(req['methods']) for x in queries)
    cuts,expected = {},{}
    for method in req['methods']:
        scores = [x['scores'][method] for x in cal]
        assert all(math.isfinite(x) and x>=0 for x in scores)
        cut = cuts[method] = threshold(scores)
        assert cut==sorted(scores)[math.ceil(.95*(n+1))-1]
        if n==32:
            assert cut==max(scores)
        for row in queries:
            uid = row['uid']
            if uid not in selected:
                continue
            value = row['methods'][method]
            window, = [w for w in value['windows'] if w[:2]==[10,10]]
            score = value['score']
            assert math.isfinite(score) and score>=0 and len(window)==11
            expected[method,uid] = dict(score=score,windows=[window],empty=value['empty'],opened=score>cut)
    assert len(expected)==len(cuts)*len(selected)
    return cuts,expected


def sources(name):
    rounds_used = rounds(name)
    folder = stage.ST/name
    decision = read(folder/'decision.json')
    assert read(folder/decision['attempt']/'verified.json')==decision
    files = stage.source_files(TIMER_CODE+list(decision['code']))
    for file,fp in decision['code'].items():
        checked(stage.HERE/'transfer'/file,fp)
    parents = {}
    for rnd in rounds_used:
        parent = stage.ST/rnd
        fp = stage.validate(rnd)
        lock = read(parent/'lock.json')
        for path,h in lock['files'].items():
            assert files.setdefault(path,h)==h
        for path,h in read(parent/'frozen.json').items():
            checked(parent/path,h)
        qa = parent/'quality-accepted.json'
        assert read(qa)['protocol']==fp
        score = read(parent/'score-accepted.json')
        assert score['protocol']==fp and score['receipt']==sha(qa)
        parents[rnd] = dict(protocol=fp,quality=sha(qa),frozen=sha(parent/'frozen.json'),
                            score=sha(parent/'score-accepted.json'))
    assert decision['parents']=={r:s['score'] for r,s in parents.items()}
    return dict(stage=name,rounds=rounds_used,parents=parents,files=files,
                decision=sha(stage.ST/name/'decision.json'),arms=ARMS,
                directions=DIRECTIONS,warmup=5,groups_per_label=8,area=10,hot_per_mille=10)


def quality(name,parents):
    roster,frames = stage.data()
    classes = stage.classes(roster,name)
    panels = {}
    for cat,members in classes.items():
        ids = select(members)
        for arm in ARMS:
            panels[cat,arm] = dict(queries=[stage.key(frames[u],arm) for u in ids],
                normal=sum(not members[u]['positive'] for u in ids),cuts={},expected={})
    methods = []
    for rnd,source in parents.items():
        base = stage.ST/rnd
        lock = read(base/'lock.json')
        methods.extend(sum(lock['packs'],[]))
        jobs = stage.get_jobs(rnd,'quality')
        assert jobs==stage.plan(lock,roster,frames,'quality')
        receipt = read(checked(base/'quality-accepted.json',source['quality']))
        assert stage.verify_jobs(jobs,'quality')==receipt['receipts']
        score = read(checked(base/'score-accepted.json',source['score']))
        cls = pd.read_pickle(checked(base/score['attempt']/'classes.pkl',score['files']['classes']))
        levels = {(r.db+'/'+r.category,r.arm,r.method):r.threshold for r in cls.itertuples()}
        assert len(levels)==len(cls)
        for j in jobs:
            req, rows = sealed_predictions(active(j))
            assert req==j['request'] and req['protocol']==source['protocol']
            panel = panels[j['cat'],j['arm']]
            selected = [q['uid'] for q in panel['queries']]
            cuts,expected = reference(req,rows,selected)
            for m,cut in cuts.items():
                assert levels.pop((j['cat'],j['arm'],m))==cut
            assert not set(panel['cuts']).intersection(cuts)
            panel['cuts'].update(cuts)
            panel['expected'].update(expected)
        assert not levels
    assert methods and len(set(methods))==len(methods)
    assert methods==read(stage.ST/name/'decision.json')['methods']
    assert all(set(v['cuts'])==set(methods) for v in panels.values())
    return methods,panels


def assign(eligible):
    """Prefer four boards. With fewer idle boards, each arm still stays on one board."""
    cards = sorted(eligible)[:4]
    assert cards, 'no audited idle timers'
    return {arm:cards[i%len(cards)] for i,arm in enumerate('NHML')}


def plan(lock,panels):
    jobs = []
    for (cat,arm),panel in sorted(panels.items()):
        job = stage.packet(lock,'timer',cat,arm,lock['methods'],[],panel['queries'],cuts=panel['cuts'])
        jobs.append(dict(job,gpu=lock['cards'][arm]))
    assert len({j['task'] for j in jobs})==len(jobs)==len(panels)
    return jobs


def audit(path,req,panel):
    """Check all first and measured outputs. The worker records only durations for warmups."""
    timer = read(path/'timer.json')
    assert timer['request']==digest(req) and req['cuts']==panel['cuts']
    assert req['queries']==panel['queries'] and not req['support']
    ids = [q['uid'] for q in req['queries']]
    methods = req['methods']
    assert set(methods)==set(timer['metadata'])==set(req['cuts'])
    shapes = {}
    for k in req['queries']:
        shapes.setdefault((k['width'],k['height'],*k['size']),k['uid'])
    result = {m:dict(first=[],warm=[],steady=[],first_peak=0,peak=0) for m in methods}

    def check(record,method,uid,first=False):
        assert (record['method'],record['uid'])==(method,uid)
        assert math.isfinite(record['ms']) and record['ms']>0
        assert 0<record['peak']<=11*2**30
        expected = panel['expected'][method,uid]
        assert all(record[k]==v for k,v in expected.items()), (method,uid,'quality differs from timing')
        assert record['opened'] is (record['score']>req['cuts'][method])
        entry = result[method]
        entry['first' if first else 'steady'].append(record['ms'])
        key = 'first_peak' if first else 'peak'
        entry[key] = max(entry[key],record['peak'])

    for method in methods:
        for item,(size,uid) in zip(timer['metadata'][method],shapes.items(),strict=True):
            assert item['geometry']==list(size)
            check(item['first'],method,uid,True)
            warm = item['warm']
            assert len(warm)==5 and all(math.isfinite(x) and x>0 for x in warm)
            result[method]['warm'].extend(warm)
    with checked(path/'measurements.jsonl',timer['measurements']).open('rb') as f:
        for i,step in enumerate(DIRECTIONS):
            for method in methods[::step]:
                for uid in ids[::step]:
                    row = json.loads(f.readline())
                    assert row['repeat']==i
                    check(row,method,uid)
        assert not f.read(1)
    return result


def summary(jobs,panels,measured):
    groups = defaultdict(list)
    for j in jobs:
        cat,a = j['cat'],j['arm']
        panel = panels[cat,a]
        for m in j['methods']:
            groups[cat.split('/')[0],a,m].append((j['gpu'],panel,measured[j['task']][m]))
    rows = []
    for (db,a,m),blocks in sorted(groups.items()):
        gpu, = set(g for g,_,_ in blocks)
        normal = sum(p['normal'] for _,p,_ in blocks)
        count = sum(len(p['queries']) for _,p,_ in blocks)
        def times(group):
            return [v for _,_,rec in blocks for v in rec[group]]
        stable,first,warm = times('steady'),times('first'),times('warm')
        assert len(stable)==4*count and len(warm)==5*len(first)
        p50,p90,p95 = np.percentile(stable,[50,90,95]).tolist()
        rows.append(dict(db=db,arm=a,method=m,gpu=gpu,classes=len(blocks),groups=count,
            normal_groups=normal,abnormal_groups=count-normal,repeats=4,calls=len(stable),
            first_calls=len(first),warmup_calls=len(warm),first_ms=float(np.median(first)),
            warmup_ms=float(np.median(warm)),p50_ms=p50,p90_ms=p90,p95_ms=p95,
            peak_bytes=max(r['peak'] for _,_,r in blocks),
            first_peak_bytes=max(r['first_peak'] for _,_,r in blocks)))
    return rows


def account(base,session,lock,jobs):
    """Index the private logs. Keep all attempts even when a retry was necessary."""
    runs = {}
    for start_path in sorted((ROOT/'logs').glob('*-gpu39-*/start.json')):
        folder = start_path.parent
        start = read(start_path)
        if start['kind']!='timer' or start['stage']!=base.name:
            continue
        if not (folder/'finish.json').exists():
            runs[folder.name] = dict(status='incomplete',start=sha(start_path),gpu_hours=None)
            continue
        finish = read(folder/'finish.json')
        for k,h in finish['files'].items():
            checked(folder/k,h)
        devices = {f.stem:read(f) for f in sorted(folder.glob('gpu[0-9]*.json'))}
        hours = sum(v['seconds'] for v in devices.values())/3600
        assert abs(hours-finish['gpu_hours'])<1.e-9
        if folder.name==session:
            assert start['protocol']==digest(lock) and start['module']=='transfer.worker'
            assert start['producers']==sorted(set(lock['cards'].values())) and not start['scorers']
            assert all(start['source']['files'][k]==h for k,h in lock['files'].items())
            assert finish['status']=='passed' and finish['attempted']==finish['accepted']==len(jobs)
            assert read(folder/'plan.json')==[{k:v for k,v in j.items() if k!='request'} for j in jobs]
            assert {d['gpu'] for d in devices.values()}==set(start['producers'])
            for k,d in devices.items():
                with (folder/(k+'.log')).open() as stream:
                    ready = next(json.loads(x.split(' ',2)[2]) for x in stream if x.startswith('ready timer '))
                assert (ready['gpu'],ready['pid'])==(d['uuid'],d['pid'])
                assert d['rc']==0 and d['role']=='timer'
                d['spawn_to_ready_ms'] = ready['spawn_to_ready_ms']
        runs[folder.name] = dict(status=finish['status'],finish=sha(folder/'finish.json'),
            start=sha(start_path),gpu_hours=hours,devices=devices)
    assert runs[session]['status']=='passed'
    return dict(session=session,sessions=runs,accepted_gpu_hours=runs[session]['gpu_hours'],
                recorded_gpu_hours=sum(x['gpu_hours'] or 0 for x in runs.values()),
                missing_sessions=sum(x['gpu_hours'] is None for x in runs.values()))


def run(name):
    assert __debug__ and name in ('A','B','C')
    guard()
    base = stage.ST/name
    before = sources(name)
    methods,panels = quality(name,before['parents'])
    lock_path = base/'timing-lock.json'
    if lock_path.exists():
        cards = read(lock_path)['cards']
    else:
        known = read(stage.META/'hardware.json')['devices']
        cards = assign([g for g,u in idle().items() if known.get(str(g))==u])
    assert set(cards)==set(ARMS) and len(set(cards.values()))<=4
    lock = dict(**before,methods=methods,cards=cards)
    lock_hash = stage.once(lock_path,lock)
    jobs = plan(lock,panels)
    jobs_path = base/'timing-plan.json'
    job_hash = stage.once(jobs_path,jobs)

    def verify():
        checked(lock_path,lock_hash)
        checked(jobs_path,job_hash)
        assert sources(name)==before
        return digest(lock)

    protocol = verify()
    done = [completed(j) for j in jobs]
    assert all(done) or not any(done), 'cannot mix different timer sessions'
    label = launch('timer',jobs,base,stage.snapshot,verify,module='transfer.worker',limit=4)
    guard()
    measured,receipts,samples = {},{},{}
    sessions = set()
    for j in jobs:
        folder,cert,proof = certify_job(j)
        sessions.add(proof['session'])
        task = j['task']
        samples[task] = exclusive(folder,proof)
        assert samples[task]>0 and proof['gpu']==cards[j['arm']]
        measured[task] = audit(folder,j['request'],panels[j['cat'],j['arm']])
        receipts[task] = cert
    session, = sessions
    assert label in (session,None) and len(receipts)==len(jobs)
    gpu = account(base,session,lock,jobs)
    gpu_hash = stage.once(base/'timing-gpus.json',gpu)
    rows = summary(jobs,panels,measured)
    assert len(rows)==len({c.split('/')[0] for c,_ in panels})*len(ARMS)*len(methods)
    table = StringIO()
    writer = csv.DictWriter(table,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    path = base/'timing.csv'
    data = table.getvalue().encode()
    if not path.exists():
        tmp = path.with_suffix('.tmp')
        tmp.write_bytes(data)
        tmp.replace(path)
    assert path.read_bytes()==data
    assert verify()==protocol
    calls = sum(r['calls'] for r in rows)
    first = sum(r['first_calls'] for r in rows)
    receipt = dict(stage=name,status='passed',protocol=protocol,session=session,lock=lock_hash,
        plan=job_hash,receipts=receipts,samples=samples,groups=sum(len(p['queries'])
        for (_,a),p in panels.items() if a=='M'),rows=len(rows),tasks=len(jobs),records=calls,
        first=first,exact_calls=calls+first,warmups=first*5,gpu_hours=gpu['accepted_gpu_hours'],
        files={'timing.csv':sha(path),'timing-gpus.json':gpu_hash})
    stage.once(base/'timing-accepted.json',receipt)
    print(name,'timing accepted',session,'rows',len(rows),'calls',calls,'GPU-h',receipt['gpu_hours'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('A','B','C'))
    args = parser.parse_args()
    with (stage.META/'transfer.lck').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.stage)


if __name__=='__main__':
    main()
