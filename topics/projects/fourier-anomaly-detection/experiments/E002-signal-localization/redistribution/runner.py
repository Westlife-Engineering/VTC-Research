"""Stage gates for E002 D. No retired gpu41 locks or P3 commands are accepted here."""
from __future__ import annotations

import argparse
import fcntl
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from signalops.dispatch import completed, active
from signalops.provenance import (ROOT, HERE, ARMS, PLAN_SHA, checked, digest, elapsed, new_id,
                                  read, sha, stamp, t0, write)
from .catalog import METHODS, PACKS, PAIRS, PRIMARY, TIMERS, CONTROLS, NORMAL
from .crossing import PACKS as CROSSING
from .hardware import idle
from .space import guard

STUDY = ROOT/'stages/redistribution'
LOCK = STUDY/'lock.json'
META = ROOT/'meta'
STEPS = ('pilot','holdout','probe','quality','timer')
CORE = ['__init__.py','catalog.py','crossing.py','local.py','worker.py','pixel.py',
        'loo.py','service.py','hardware.py','backend.py','backend_ap.py','prepare.py','sources.py',
        'history.py','run.sh','PLAN.md','LOCAL.md','CROSSING.md','PIXEL.md']


def fingerprint():
    paths = {HERE/'PLAN.md', *[HERE/'redistribution'/f for f in CORE]}
    for folder in ('signalops','expansion','explore'):
        paths.update(p for p in (HERE/folder).iterdir() if p.suffix in ('.cu','.py'))
    return {str(p.relative_to(HERE)):sha(p) for p in sorted(paths)}


def snapshot(label):
    target = ROOT/'source'/label
    target.mkdir(exist_ok=False,parents=True)
    files = {HERE/'PLAN.md',HERE/'HANDOFF.md',HERE/'MIGRATION.md'}
    for folder in ('signalops','expansion','explore','redistribution','tests','additional'):
        files.update(p for p in (HERE/folder).rglob('*') if p.suffix in {'.py','.md','.cu','.sh'})
    table = {}
    for f in sorted(files):
        name = f.relative_to(HERE)
        (target/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,target/name)
        table[str(name)] = sha(target/name)
    for name,args in [('git.diff',['diff','--binary']),('git.state',['status','-sb','-uall']),
                      ('git.head',['rev-parse','HEAD'])]:
        (target/name).write_bytes(subprocess.check_output(['git',*args],cwd=HERE))
    write(target/'fingerprints.json',table)
    return dict(id=label,source=digest(table),files=table)


def inputs():
    prep = read(META/'prepared.json')
    scope, pixels, cfg = (read(META/f'{name}.json') for name in ('pool','pixels','inputs'))
    assert [digest(x) for x in (scope,pixels,cfg)]==[prep[k] for k in ('scope','decoded','inputs')]
    assert len(scope)==7 and len(pixels)==1272 and prep['tiny_regions']==784 and prep['matched_inputs']==28
    assert set(pixels)=={u for v in scope.values() for key in ('queries','cal','bank') for u in v[key]}
    checked(META/'anonymous.key',cfg['key_sha256'])
    checked(META/'fingerprints.json',cfg['verification'])
    checked(ROOT/'private/roster.json',prep['roster'])
    checked(HERE/'redistribution/prepare.py',prep['version'])
    checked(HERE/'redistribution/sources.py',prep['source'])
    for name,h in cfg['code'].items():
        checked(HERE.parent/'E001-resolution-sensitivity/fad'/name,h)
    root = ROOT/'parent'
    checked(root/'audit/sources.json',cfg['source_inventory'])
    checked(root/'matrix.json',cfg['parent_scientific_matrix'])
    checked(root/'exclusions.jsonl',cfg['exclusions'])
    checked(root/'history/manifest.jsonl',cfg['historical_manifest'])
    receipt = read(root/'history/receipt.json')
    assert receipt['sha256']['manifest']==cfg['historical_manifest'] and receipt['roles_sha256']==cfg['roles_sha']
    for path,h in receipt['sources'].items():
        checked(HERE.parents[2]/path,h)
    return scope,pixels


def protocol():
    assert __debug__ and os.uname().nodename=='gpu39' and '-gpu39-' in ROOT.name
    assert not (ROOT/'stages/P3').exists() and not os.environ['CUDA_VISIBLE_DEVICES']
    hw = read(META/'hardware.json')
    assert hw['status']=='passed' and hw['results'] and all(not r['rc'] for r in hw['results'])
    checked(META/'pip.freeze',hw['env'])
    for f,h in hw['builds'].items():
        checked(ROOT/'build'/f,h)
    assert set(hw['builds'])=={'integrals.so','nearest.so'}
    checked(HERE/'PLAN.md',PLAN_SHA)
    inputs()
    return dict(study='redistribution',parent_plan=PLAN_SHA,run=ROOT.name,code=fingerprint(),
        split='P2b dev',confirm=False,selection=False,model=None,prepared=sha(META/'prepared.json'),
        history=sha(ROOT/'parent/history/receipt.json'),hardware=sha(META/'hardware.json'),
        env=hw['env'],builds=hw['builds'],data=read(META/'inputs.json')['historical_manifest'],
        controls=CONTROLS,normal=NORMAL,methods=METHODS,packets=PACKS,contrasts=PAIRS,primary=PRIMARY,
        timing=TIMERS,arms=ARMS,bootstrap=2000,seed=42,areas=[10,5,20],hot=.01,score=.001,
        batch=1,calibration='ceil(.95*(n+1)), strict >',repeats=[1,-1,1,-1],warmup=5,
        precision='sm_75 FP32 complex64. FP64 match and AP reductions. TF32 and AMP disabled.',
        holdout='training reference only, 16 leave-one-out trials per category per arm per packet')


def lock(tests):
    assert not LOCK.exists()
    checks = tests.read_text()
    assert ' passed' in checks and 'failed' not in checks and 'ERROR' not in checks
    assert tests.with_suffix('.exit').read_text().strip()=='0'
    value = protocol()
    write(LOCK,dict(protocol=value,hash=digest(value),source=snapshot(new_id()),test_sha=sha(tests),
                    tests=str(tests),at=stamp()))
    print('locked',verify(),len(METHODS),'methods',len(PAIRS),'pairs/arm')


def verify():
    obj = read(LOCK)
    checked(obj['tests'],obj['test_sha'])
    assert obj['hash']==digest(obj['protocol'])==digest(protocol())
    return obj['hash']


def plans(kind):
    return read(STUDY/(kind+'-plan.json'))


def accept(kind,**details):
    path = STUDY/(kind+'-accepted.json')
    assert not path.exists()
    write(path,dict(status='passed',kind=kind,protocol=verify(),at=stamp(),
                    plan=sha(STUDY/(kind+'-plan.json')),**details))


def require(kind):
    rec = read(STUDY/(kind+'-accepted.json'))
    assert rec['status']=='passed' and rec['kind']==kind and rec['protocol']==verify()
    checked(STUDY/(kind+'-plan.json'),rec['plan'])
    return rec


def request(scope,pixels,fp,category,arm,op,names,kind,thresholds=None,probes=None,methods=METHODS):
    s = scope[category]
    k = methods[names[0]]['k']
    assert all(methods[m]['k']==k for m in names) and k in (0,16)
    cal = s['cal'] if kind=='quality' else []
    queries = ([] if kind=='holdout' else probes if kind=='probe' else
               s['timed'] if kind=='timer' else s['queries'])
    refs = s['bank'][:k]
    all_ids = [*refs,*cal,*queries]
    assert len(set(all_ids))==len(all_ids)
    size, = {(pixels[u]['shapes'][arm]['width'],pixels[u]['shapes'][arm]['height']) for u in all_ids}
    def item(u):
        return dict(uid=u,rgb=pixels[u]['rgb'],effective=pixels[u]['shapes'][arm]['rgb'])
    req = dict(protocol=fp,op=op,arm=arm,native=[s['width'],s['height']],size=list(size),methods=names,
               reference=list(map(item,refs)),queries=list(map(item,queries)),support=list(map(item,cal)))
    if kind=='timer':
        req['thresholds'] = {m:thresholds[category][arm][m] for m in names}
    return req


def job(kind,c,a,op,req,weight):
    return dict(kind=kind,cat=c,arm=a,ref=str(len(req.get('reference',[]))),op=op,methods=req['methods'],
                smoke=kind in ('pilot','probe'),request=req,cost=weight,task=digest([kind,req]))


def timer_map(jobs,study,limit=10):
    path = study/'timer-map.json'
    if not path.exists():
        cards = idle()
        load = {g:0 for g in sorted(cards)[:limit]}
        mapping = {}
        keys = {(j['arm'],j['op']) for j in jobs}
        weights = {(a,o):sum(j['cost'] for j in jobs if (j['arm'],j['op'])==(a,o)) for a,o in keys}
        for (a,o),total in sorted(weights.items(),key=lambda v:(-v[1],v[0])):
            g = min(load,key=lambda i:(load[i],i))
            mapping[f'{a}/{o}'] = dict(gpu=g,uuid=cards[g])
            load[g] += total
        write(path,mapping)
    mapping = read(path)
    for j in jobs:
        card = mapping[j['arm']+'/'+j['op']]
        j['gpu']=card['gpu']
        assert card['uuid']==read(META/'hardware.json')['devices'][str(j['gpu'])]


def plan(kind,limit=10):
    fp = verify()
    jobs = []
    scope,pixels = inputs()
    if kind=='pilot':
        for name,names in PACKS.items():
            tests = [[213,159,True],[371,504,False],[728,609,False],[4224,1056,False],[2448,2048,False]]
            req = dict(protocol=fp,op=name,methods=names,cases=tests)
            jobs.append(job(kind,'synthetic','-',name,req,len(names)*(1+METHODS[name]['k'])))
    else:
        require('pilot')
        gates = None
        if kind=='timer':
            accepted = require('quality')
            gates = read(checked(STUDY/'thresholds.json',accepted['thresholds']))
        if kind in ('quality','probe'):
            require('holdout')
        if kind=='quality':
            require('probe')
        if kind=='probe':
            from .prepare import identities
            rows = identities()
        ms = {}
        for j in plan('pilot'):
            assert completed(j)
            times = read(active(j)/'pilot.json')['cases'][-2:]
            for name in j['methods']:
                ms[name] = max(t['ms'] for t in times)/len(j['methods'])
        for c,s in scope.items():
            queries = None
            if kind=='probe':
                if c not in ('fabric','sheet_metal','bottle_cap'):
                    continue
                queries = [next(u for u in s['queries'] if not rows[u]['label']),
                           next(u for u in s['queries'] if rows[u]['tiny'])]
            for a in ARMS:
                packs = TIMERS if kind=='timer' else CROSSING if kind=='holdout' else PACKS
                for name,names in packs.items():
                    req = request(scope,pixels,fp,c,a,name,names,kind,gates,queries)
                    mp = math.prod(req['size'])/1e6
                    native = math.prod(req['native'])/1e6
                    ct = len(req['queries'])*(4 if kind=='timer' else 1)+len(req['support'])+len(req['reference'])
                    cost = (sum(ms[m] for m in names)*max(mp/5,.08)+len(names)*native*3+1)*ct
                    jobs.append(job(kind,c,a,name,req,cost))
        if kind=='timer':
            timer_map(jobs,STUDY,limit)
    assert len(jobs)==len({j['task'] for j in jobs})
    return sorted(jobs,key=lambda j:-j['cost'])


def store_plan(kind,jobs,folder=STUDY):
    public = [{k:v for k,v in j.items() if k!='request'} for j in jobs]
    path = folder/(kind+'-plan.json')
    if path.exists():
        assert read(path)==public, f'{kind} plan changed'
    else:
        write(path,public)


def backend_jobs(jobs):
    return [j for j in jobs if j['op'] in ('Q01','Q11') and
            (j['arm']=='M' or j['cat'] in ('fabric','sheet_metal'))]


def ap_check(j,target,scratch):
    if (j['cat'],j['arm'],j['op'])==('fabric','N','Q01'):
        cmd = [sys.executable,'-B','-u','-m','redistribution.backend','--ap',str(target),str(scratch)]
        with (target/'backend-ap.log').open('x') as log:
            subprocess.run(cmd,check=True,cwd=HERE,stdout=log,stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('lock','pilot','holdout','probe','heavy','anchors','backend',
                                         'quality','timer','verify-quality','verify-timer'))
    parser.add_argument('--tests',type=Path)
    parser.add_argument('--limit',type=int,default=10,choices=range(1,11))
    parser.add_argument('--consumers',type=int,default=3,choices=range(1,10))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    mode = args.mode
    from . import dispatch
    with (ROOT/'dispatch.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        if mode=='lock':
            return lock(args.tests.resolve())
        if mode=='backend':
            from .verify import backend_gate
            return backend_gate()
        kind = 'quality' if mode in ('heavy','anchors') else mode.removeprefix('verify-')
        jobs = plan(kind,args.limit)
        store_plan(kind,jobs)
        if mode.startswith('verify-'):
            from .verify import validate
            return validate(kind,jobs)
        if mode=='heavy':
            jobs = [j for j in jobs if j['arm']=='N' and j['cat']=='fabric' and j['op']=='Q01']
            assert len(jobs)==1
        elif mode=='anchors':
            jobs = backend_jobs(jobs)
            assert len(jobs)==26 and all(completed(j) for j in jobs if j['cat']=='fabric' and j['arm']=='N' and j['op']=='Q01')
        elif mode=='quality':
            require('backend')
        print(mode,len(jobs),'packets',sum(len(j['methods']) for j in jobs),'cells',flush=True)
        if args.check:
            return
        dispatch.launch(kind,jobs,STUDY,snapshot,verify,limit=args.limit,consumers=args.consumers,
                        on_pixel=ap_check if mode=='heavy' else None)
        if kind in ('pilot','holdout','probe'):
            from .verify import preflight
            preflight(kind,jobs)


if __name__=='__main__':
    main()
