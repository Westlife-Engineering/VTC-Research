"""Dispersion of the whitened map as an independent scalar. All input scales are fixed separately."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path
import shutil

from expansion import runner as coordinator
from explore import runner as engine
from explore.runner import inputs,PREV,BASE,EXPECTED
from signalops.dispatch import active,completed
from signalops.provenance import ROOT,HERE,ARMS,PLAN_SHA,digest,checked,read,sha,write,new_id
from .catalog import METHODS,PACKS,TIMERS,PAIRS,PRIMARY,CONTROLS

STUDY = ROOT/'stages/dispersion'
LOCK = STUDY/'lock.json'
CAPTURE = engine.snapshot
PRECEDENT = PREV/'stages/extension'
OBS = ROOT/'stages/readout'


def snapshot(label):
    record = CAPTURE(label)
    target = ROOT/'source'/label
    for src in sorted((HERE/'dispersion').rglob('*')):
        if src.suffix in ('.md','.py'):
            name = src.relative_to(HERE)
            (target/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,target/name)
            record['files'][str(name)] = sha(target/name)
    record['source'] = digest(record['files'])
    write(target/'fingerprints.json',record['files'])
    return record


def protocol():
    assert ROOT not in (BASE,PREV) and not any((ROOT/'stages'/s).exists() for s in
           ('extension','frequency','mechanism','sifting','postmap','P3'))
    inputs()
    checked(HERE/'PLAN.md',PLAN_SHA)
    checked(ROOT/'meta/anonymous.key',read(ROOT/'meta/inputs.json')['key_sha256'])
    env = 'f6e5a21449900e55e4971ad066c62942b42a287b263d1635120c2080822f4038'
    checked(ROOT/'meta/pip.freeze',env)
    parent = read(PRECEDENT/'lock.json')
    assert digest(parent['protocol'])==parent['hash']=='c2defc29138a07b39db8d41e8670d7fc4f3007b357482fc643446e45ebae373d'
    for path,fp in parent['protocol']['code'].items():
        checked(HERE/path,fp)
    for path,fp in parent['protocol']['implementation'].items():
        checked(HERE/'expansion'/path,fp)
    for path,fp in parent['protocol']['builds'].items():
        checked(ROOT/'build'/path,fp)
    obs = read(OBS/'receipt.json')
    assert obs['parent']==BASE.name and obs['source']==sha(HERE/'dispersion/observations.py')
    assert obs['calculation']==sha(HERE/'dispersion/rank.py')
    for file,fp in obs['files'].items():
        checked(OBS/file,fp)
    paths = [p for p in sorted((HERE/'dispersion').glob('*')) if p.suffix in ('.md','.py')]
    paths += [HERE/f for f in ('run.sh','reserve.sh','expansion/runner.py','expansion/verify.py',
                  'expansion/timing.py','expansion/score.py','expansion/tables.py','expansion/interpret.py')]
    paths += [p for p in sorted((HERE/'explore').glob('*.py')) if p.name not in ('analysis.py','diagnostics.py')]
    return dict(stage='dispersion',plan=PLAN_SHA,inputs=EXPECTED,base=BASE.name,development=PREV.name,
           shared=parent['hash'],initial=sha(OBS/'receipt.json'),code={str(p.relative_to(HERE)):sha(p) for p in paths},
           methods=METHODS,packets=PACKS,timing=TIMERS,contrasts=PAIRS,primary=PRIMARY,
           env=env,backend='sm86 FP32 TF32 off cuFFT128 threads=1',seed=42,bootstrap=2000,warmup=5,
           order=[1,-1,1,-1],arms=ARMS,split='P2b-dev',confirmation=False,selection=False,
           areas=[10,5,20],hot=.01,outcome='gated_coverage',threshold='ceil(.95*(n+1)),strict >')


@contextmanager
def configured():
    settings = dict(STUDY=STUDY,LOCK=LOCK,protocol=protocol,snapshot=snapshot,CONTROLS=CONTROLS,
                    METHODS=METHODS,PACKS=PACKS,PAIRS=PAIRS,PRIMARY=PRIMARY,TIMERS=TIMERS)
    before = {k:getattr(engine,k) for k in settings}
    try:
        for k,v in settings.items():
            setattr(engine,k,v)
        yield engine
    finally:
        for k,v in before.items():
            setattr(engine,k,v)


def launch(kind,check):
    jobs = engine.plan(kind)
    assert not any(j['request'].get('reference') for j in jobs)
    print(kind,len(jobs),'jobs',sum(len(j['methods']) for j in jobs),'cells',flush=True)
    if check:
        return
    coordinator.launch(kind,jobs,study=STUDY,record_source=snapshot,validate=engine.verify,module='dispersion.worker')
    if kind=='pilot':
        for j in jobs:
            assert completed(j)
            receipt = read(active(j)/'pilot.json')
            assert receipt['protocol']==engine.verify() and receipt['op']==j['op']
            assert len(receipt['cases'])==len(j['request']['cases'])
        engine.accept(kind,tasks=len(jobs),cases=sum(len(j['request']['cases']) for j in jobs))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['lock','pilot','quality','timer','verify-quality','verify-timer','score'])
    parser.add_argument('--tests',type=Path)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    with (ROOT/('score.lock' if args.mode=='score' else 'dispatch.lock')).open('a') as f,configured():
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=='lock':
            engine.lock(args.tests)
        elif args.mode=='score':
            engine.score()
        elif args.mode.startswith('verify-'):
            engine.validate(args.mode[7:])
        else:
            launch(args.mode,args.check)
