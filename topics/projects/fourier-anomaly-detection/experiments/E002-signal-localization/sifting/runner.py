"""BEMD development-only mechanism follow-up. All input scales are fixed separately."""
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
from .catalog import METHODS,PACKS,TIMERS,PAIRS,PRIMARY,QUESTIONS,CONTROLS

STUDY = ROOT/'stages/sifting'
LOCK = STUDY/'lock.json'
CAPTURE = engine.snapshot
SOURCE = {
    'quality-accepted.json':'a9a6d83fb78d20333310d612490d783f26f9a15a71b65149a691938a8fd511da',
    'interpretation/receipt.json':'aaa9a29afa74b97bd9cd7211b73a0cf85e81eb9868a5967b02c3d9a5a9c44a94',
    'tables/metrics.json':'a2da178a7ce8429e71c996a9040f0bf64e9ad80e1cc143aa8875050fee351699',
    'scored/score.json':'a4133df4f910c4c95790211d7ba5950f644cd1bb75876bf03881361814fe6522',
    'scored/roster.csv':'3b06b3461c248d675c3cc2828faafbd364e42a4502339494af3c9227ab2361ef',
}
PRECEDENT = PREV/'stages/extension'


def snapshot(label):
    record = CAPTURE(label)
    target = ROOT/'source'/label
    for src in sorted((HERE/'sifting').rglob('*')):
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
           ('extension','frequency','mechanism','postmap','P3'))
    inputs()
    checked(HERE/'PLAN.md',PLAN_SHA)
    checked(ROOT/'meta/anonymous.key',read(ROOT/'meta/inputs.json')['key_sha256'])
    env = 'f6e5a21449900e55e4971ad066c62942b42a287b263d1635120c2080822f4038'
    checked(ROOT/'meta/pip.freeze',env)
    parent = read(PRECEDENT/'lock.json')
    assert digest(parent['protocol'])==parent['hash']=='c2defc29138a07b39db8d41e8670d7fc4f3007b357482fc643446e45ebae373d'
    for file,fp in SOURCE.items():
        checked(PRECEDENT/file,fp)
    for path,fp in parent['protocol']['code'].items():
        checked(HERE/path,fp)
    for path,fp in parent['protocol']['implementation'].items():
        checked(HERE/'expansion'/path,fp)
    for path,fp in parent['protocol']['builds'].items():
        checked(ROOT/'build'/path,fp)
    paths = [HERE/'sifting'/s for s in ('__init__.py','operators.py','worker.py','catalog.py','runner.py',
                                       'PLAN.md','OPERATORS.md','analysis.py')]
    paths += [HERE/f for f in ('run.sh','reserve.sh','expansion/runner.py','expansion/verify.py',
                  'expansion/timing.py','expansion/score.py','expansion/tables.py','expansion/interpret.py')]
    paths += [p for p in sorted((HERE/'explore').glob('*.py')) if p.name not in ('analysis.py','diagnostics.py')]
    return dict(stage='sifting',plan=PLAN_SHA,inputs=EXPECTED,base=BASE.name,development=PREV.name,
           parent=parent['hash'],motivating_evidence=SOURCE,code={str(p.relative_to(HERE)):sha(p) for p in paths},
           methods=METHODS,packets=PACKS,timing=TIMERS,contrasts=PAIRS,primary=PRIMARY,questions=QUESTIONS,
           env=env,backend='sm86 FP32 TF32 off cuFFT128 threads=1',seed=42,bootstrap=2000,warmup=5,
           order=[1,-1,1,-1],arms=ARMS,split='P2b-dev',confirmation=False,selection=False,
           report_remaining='all P2b groups absent from §2.6 348 images',remaining_groups=163,
           areas=[10,5,20],hot=.01,gate=.001,threshold='ceil(.95*(n+1)),strict >')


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
    coordinator.launch(kind,jobs,study=STUDY,record_source=snapshot,validate=engine.verify,module='sifting.worker')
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
