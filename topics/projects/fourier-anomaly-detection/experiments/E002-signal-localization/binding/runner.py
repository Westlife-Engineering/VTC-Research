"""Separate development-only experiment. Same single-card timing and independent GPU scorer."""
from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
import argparse
import fcntl
import shutil

from explore import runner as runtime
from explore.runner import inputs,EXPECTED,PREV,BASE
from expansion import runner as coordinator
from signalops.dispatch import completed,active
from signalops.provenance import ROOT,HERE,ARMS,PLAN_SHA,digest,read,write,checked,sha,new_id,stamp
from .catalog import METHODS,PACKS,PAIRS,PRIMARY,TIMERS,CONTROLS

STUDY = ROOT/'stages/binding'
LOCK = STUDY/'lock.json'
PREVIOUS_SNAPSHOT = runtime.snapshot
PRIOR = PREV.parent/'20261226T020417Z-gpu41-c4ece5b41ab94652a6b32da78921b055'/'stages/frequency'
EVIDENCE = {
    'lock.json':'695d31f820a03b144a9aaa2d2be6056343875b1842e226076cddd0484937d7fd',
    'quality-accepted.json':'b19384e88339060e2d898ac32558eb0dafb09aecd2dfaa58d5ae25a1f42696ea',
    'quality-plan.json':'5f50ec09068379ddd100810abc79d756c051570caea4e55483c628eaf95b941c',
    'scored/score.json':'c5614dfd30cac36334bd00f8c3e55f5fb770858218e96a3b131bb8539684d3e6',
    'tables/metrics.json':'ff68bdecdd2001e961d733bd48e5f410d92805121ec0c09fd2fa468305247c30',
}
FUSION = 'a6a74ab2f199206a2542a8e8208a163a1bf9195bc3fce400643e0f1d6751273c'


def snapshot(label):
    record = PREVIOUS_SNAPSHOT(label)
    target = ROOT/'source'/label
    for src in sorted((HERE/'binding').rglob('*')):
        if src.suffix in ('.md','.py','.cu','.sh'):
            name = src.relative_to(HERE)
            (target/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,target/name)
            record['files'][str(name)] = sha(target/name)
    record['source'] = digest(record['files'])
    write(target/'fingerprints.json',record['files'])
    return record


def protocol():
    assert ROOT not in (BASE,PREV) and not any((ROOT/'stages'/s).exists() for s in ('P3','extension','frequency','postmap','mechanism','sifting'))
    inputs()
    checked(HERE/'PLAN.md',PLAN_SHA)
    checked(ROOT/'meta/anonymous.key',read(ROOT/'meta/inputs.json')['key_sha256'])
    environment = 'f6e5a21449900e55e4971ad066c62942b42a287b263d1635120c2080822f4038'
    checked(ROOT/'meta/pip.freeze',environment)
    shared = read(PREV/'stages/extension/lock.json')
    assert shared['hash']==digest(shared['protocol'])=='c2defc29138a07b39db8d41e8670d7fc4f3007b357482fc643446e45ebae373d'
    for path,fp in shared['protocol']['code'].items():
        checked(HERE/path,fp)
    for path,fp in shared['protocol']['implementation'].items():
        checked(HERE/'expansion'/path,fp)
    for path,fp in shared['protocol']['builds'].items():
        checked(ROOT/'build'/path,fp)
    for name,h in EVIDENCE.items():
        checked(PRIOR/name,h)
    old = read(PRIOR/'lock.json')
    assert old['hash']==digest(old['protocol'])==read(PRIOR/'quality-accepted.json')['protocol']
    assert read(PRIOR/'quality-accepted.json')['status']=='passed'
    assert read(PRIOR/'tables/metrics.json')['input']==EVIDENCE['scored/score.json']
    path = HERE/'results/fusion-check'
    result = read(checked(path/'evidence.json',FUSION))
    assert result['protocol']==old['hash'] and result['input']==EVIDENCE['scored/score.json']
    for name,h in result['published'].items():
        checked(path/name,h)
    paths = [HERE/'binding'/f for f in ['__init__.py','catalog.py','worker.py','runner.py',
              'permutation.py','spectralring.py','interference.py','analysis.py','bankcheck.py','effects.py',
              'PLAN.md','PERMUTATION.md','SPECTRALRING.md','INTERFERENCE.md']]
    paths += [HERE/f for f in ['run.sh','reserve.sh','expansion/runner.py','expansion/verify.py',
             'expansion/score.py','expansion/timing.py','expansion/tables.py','expansion/interpret.py']]
    paths += sorted((HERE/'explore').glob('*.py'))
    return dict(stage='binding',prior=PRIOR.parent.parent.name,evidence=EVIDENCE,fusion=FUSION,plan=PLAN_SHA,roster=EXPECTED,parent=BASE.name,reference_run=PREV.name,
                shared=shared['hash'],code={str(p.relative_to(HERE)):sha(p) for p in paths},env=environment,
                shifts='all 1..K-1, average endpoints per image, omit identity in LOO',
                methods=METHODS,packets=PACKS,contrasts=PAIRS,primary=PRIMARY,timing=TIMERS,
                arms=ARMS,split='P2b-dev',confirm=False,selection=False,areas=[10,5,20],hot=.01,
                gate=.001,cal='ceil(.95*(n+1)), strict >',backend='sm86 FP32 TF32 off cuFFT128 threads=1',
                seed=42,bootstrap=2000,warmup=5,order=[1,-1,1,-1],diagnostic_training='leave one out')


@contextmanager
def configured():
    """Bind only study settings, then restore all settings even on an interrupted CPU task."""
    settings = dict(STUDY=STUDY,LOCK=LOCK,protocol=protocol,snapshot=snapshot,CONTROLS=CONTROLS,
                    METHODS=METHODS,PACKS=PACKS,PAIRS=PAIRS,PRIMARY=PRIMARY,TIMERS=TIMERS)
    before = {k:getattr(runtime,k) for k in settings}
    try:
        for k,v in settings.items():
            setattr(runtime,k,v)
        yield runtime
    finally:
        for k,v in before.items():
            setattr(runtime,k,v)


def run(kind,check):
    jobs = runtime.plan(kind)
    print(kind,len(jobs),'jobs',sum(len(j['methods']) for j in jobs),'cells',flush=True)
    if check:
        return
    coordinator.launch(kind,jobs,study=STUDY,record_source=snapshot,validate=runtime.verify,module='binding.worker')
    if kind=='pilot':
        for j in jobs:
            assert completed(j)
            rec = read(active(j)/'pilot.json')
            assert rec['protocol']==runtime.verify() and rec['op']==j['op']
            assert len(rec['cases'])==len(j['request']['cases'])
        runtime.accept(kind,tasks=len(jobs),cases=sum(len(j['request']['cases']) for j in jobs))


def main():
    flags = argparse.ArgumentParser()
    flags.add_argument('mode',choices=['lock','pilot','quality','timer','verify-quality','verify-timer','score'])
    flags.add_argument('--tests',type=Path)
    flags.add_argument('--check',action='store_true')
    args = flags.parse_args()
    with (ROOT/('score.lock' if args.mode=='score' else 'dispatch.lock')).open('a') as f,configured() as engine:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=='lock':
            engine.lock(args.tests)
        elif args.mode=='score':
            engine.score()
        elif args.mode.startswith('verify-'):
            engine.validate(args.mode[7:])
        else:
            run(args.mode,args.check)


if __name__=='__main__':
    main()
