"""Follow-up stage controller. Reuse the accepted gpu39 data and isolate all new attempts."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
from functools import partial
from pathlib import Path
import shutil
import sys

from redistribution import dispatch, runner as base
from redistribution.space import guard
from signalops.dispatch import completed
from signalops.provenance import (HERE, ROOT, checked, digest, elapsed, new_id,
                                  read, sha, stamp, t0, write)
from . import catalog as catalog

STUDY = ROOT/'stages/harmonics'
PREVIOUS = ROOT/'meta/predecessor.json'
PARENT_ID = '20261226T063244Z-gpu39-a762e02d4e2441e7be846ec3750d4b73'
PARENT_PROTOCOL = '14fdfc111d440542b1668ca20b8db08f46706b2b085daa2c0df0fb8337d446c6'
PARENT_RECEIPTS = ['lock.json','backend-accepted.json','quality-accepted.json','quality-plan.json',
                   'scored/score.json','timer-accepted.json','timer-plan.json','tables/metrics.json',
                   'readout-blind/receipt.json','readout-score/receipt.json']
SHARED_DIRS = ('rgb','parent','private','build')
SHARED_META = ('anonymous.key','pip.freeze','prepared.json','inputs.json','fingerprints.json',
               'pixels.json','pool.json','hardware.json','git-head')
_base_protocol = base.protocol
_snapshot = base.snapshot
_request = base.request


def crosscheck(src,accepted):
    """Bind the entire parent score chain before sharing its prepared inputs."""
    def receipt(name):
        return read(checked(src/name,accepted[name]))
    quality = receipt('quality-accepted.json')
    timer = receipt('timer-accepted.json')
    assert quality['plan']==accepted['quality-plan.json'] and timer['plan']==accepted['timer-plan.json']
    score = receipt('scored/score.json')
    metrics = receipt('tables/metrics.json')
    blind = receipt('readout-blind/receipt.json')
    extra = receipt('readout-score/receipt.json')
    assert accepted['quality-accepted.json']==score['quality']==metrics['quality']==blind['quality']==extra['quality']
    assert accepted['scored/score.json']==metrics['input']==extra['scored']
    assert accepted['timer-accepted.json']==metrics['timer']
    assert accepted['readout-blind/receipt.json']==extra['blind']


def prepare(parent):
    """Link only immutable, verified local inputs. A new Run never copies an identity key externally."""
    start = t0()
    root = ROOT.resolve()
    old = parent.resolve(strict=True)
    assert root.parent==old.parent and root!=old and old.name==PARENT_ID and '-gpu39-' in root.name
    assert not PREVIOUS.exists() and not STUDY.exists() and not list((root/'tasks').iterdir())
    from .trigger import material,DEST
    assert DEST.read_text(encoding="utf8")==material()
    assert not (old/'stages/P3').exists()
    src = old/'stages/redistribution'
    lock = read(src/'lock.json')
    assert lock['hash']==digest(lock['protocol'])==PARENT_PROTOCOL and lock['protocol']['run']==old.name
    assert lock['protocol']['code']==base.fingerprint()
    accepted = {name:sha(src/name) for name in PARENT_RECEIPTS}
    registered = read(HERE/'results/runs'/(PARENT_ID+'.json'))
    published = read(checked(HERE/'results/redistribution/evidence.json',
                             registered['acceptance']['evidence_sha256']))
    assert registered['run_id']==published['run']==PARENT_ID
    assert registered['config_hash']==published['protocol']==PARENT_PROTOCOL
    assert published['development_only'] and published['status']=='passed'
    for receipt in ('lock.json','backend-accepted.json','quality-accepted.json','timer-accepted.json',
                    'scored/score.json','tables/metrics.json'):
        assert published['receipts'][receipt]==accepted[receipt]
    assert published['readout']['receipt']==accepted['readout-score/receipt.json']
    for name in PARENT_RECEIPTS:
        if name.endswith('-plan.json') or name=='lock.json':
            continue
        receipt = read(src/name)
        assert receipt['protocol']==lock['hash']
        if name.endswith('-accepted.json'):
            assert receipt['status']=='passed'
    crosscheck(src,accepted)
    assert sha(old/'meta/prepared.json')==lock['protocol']['prepared']
    assert digest(read(old/'meta/inputs.json'))==read(old/'meta/prepared.json')['inputs']
    assert sha(old/'meta/hardware.json')==lock['protocol']['hardware']
    assert not any((root/'meta'/k).exists() for k in SHARED_META)
    for key in SHARED_DIRS:
        dst = root/key
        if dst.exists():
            assert dst.is_dir() and not dst.is_symlink() and not list(dst.iterdir())
            dst.rmdir()
        dst.symlink_to((old/key).resolve(strict=True),target_is_directory=True)
    for key in SHARED_META:
        (root/'meta'/key).symlink_to((old/'meta'/key).resolve(strict=True))
    base.inputs()
    write(PREVIOUS,dict(parent=str(old),protocol=lock['hash'],receipts=accepted,
          metadata={k:sha(root/'meta'/k) for k in SHARED_META},execution=elapsed(start),cmd=sys.argv))
    print('same 1,272 RGB inputs and local tie key',old.name,sha(PREVIOUS))


def parent_stage():
    certificate = read(PREVIOUS)
    old = Path(certificate['parent'])
    assert old.parent==ROOT.resolve().parent and old!=ROOT
    assert old.name==PARENT_ID and certificate['protocol']==PARENT_PROTOCOL
    assert set(certificate['receipts'])==set(PARENT_RECEIPTS)
    for name in SHARED_DIRS:
        assert (ROOT/name).resolve(strict=True)==old/name
    for name,fp in certificate['metadata'].items():
        assert (ROOT/'meta'/name).resolve(strict=True)==old/'meta'/name
        checked(old/'meta'/name,fp)
    folder = old/'stages/redistribution'
    for filename,fp in certificate['receipts'].items():
        checked(folder/filename,fp)
    return folder


def files():
    result = {HERE/'redistribution'/f for f in ('runner.py','score.py','analysis.py','dispatch.py','verify.py','space.py')}
    result.update((HERE/'additional/resample.py',HERE/'additional/export.py',HERE/'redistribution/export.py',
                   HERE/'redistribution/recheck.py'))
    result.update(p for p in (HERE/'harmonics').rglob('*') if p.suffix in ('.py','.md','.sh'))
    return sorted(result)


def protocol():
    record = _base_protocol()
    parent_stage()
    record.update(study='harmonics',parent=sha(PREVIOUS),parent_id=Path(read(PREVIOUS)['parent']).name,parent_protocol=read(PREVIOUS)['protocol'],
                  controls=catalog.CONTROLS,normal=catalog.NORMAL,methods=catalog.METHODS,
                  packets=catalog.PACKS,contrasts=catalog.PAIRS,primary=catalog.PRIMARY,timing=catalog.TIMERS,
                  holdout=list(catalog.HELD),precision='sm_75 FP32/complex64, exact K16Near FP32 matches, '
                  'FP64 AP reductions, TF32/AMP disabled.')
    record['code'].update({p.relative_to(HERE).as_posix():sha(p) for p in files()})
    return record


def snapshot(label):
    rec = _snapshot(label)
    root = ROOT/'source'/label
    for path in files():
        rel = path.relative_to(HERE)
        dest = root/rel
        if not dest.is_file():
            dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(path,dest)
        assert sha(dest)==sha(path)
        rec['files'][rel.as_posix()] = sha(dest)
    rec['source'] = digest(rec['files'])
    write(root/'fingerprints.json',rec['files'])
    return rec


@contextmanager
def configured():
    """Restrict the shared planner and join to these packets inside this single CLI process."""
    from redistribution import analysis, score
    replacements = {
        base: dict(protocol=protocol,snapshot=snapshot,STUDY=STUDY,LOCK=STUDY/'lock.json',PACKS=catalog.PACKS,
                   request=partial(_request,methods=catalog.METHODS),METHODS=catalog.METHODS,TIMERS=catalog.TIMERS,
                   PAIRS=catalog.PAIRS,CROSSING={k:catalog.PACKS[k] for k in catalog.HELD}),
        score: dict(METHODS=catalog.METHODS,PACKS=catalog.PACKS),
        analysis: dict(METHODS=catalog.METHODS,BASE=catalog.BASE,CONTROLS=catalog.CONTROLS,
                       NORMAL=catalog.NORMAL,PAIRS=catalog.PAIRS,PRIMARY=catalog.PRIMARY,
                       FAMILY={m:('K16' if s['k'] else 'Q') for m,s in catalog.METHODS.items()})}
    saved = [(mod,key,getattr(mod,key)) for mod,fields in replacements.items() for key in fields]
    try:
        for mod,fields in replacements.items():
            for key,value in fields.items():
                setattr(mod,key,value)
        yield
    finally:
        for mod,key,value in saved:
            setattr(mod,key,value)


def main():
    assert __debug__ and not (ROOT/'stages/P3').exists() and not (ROOT/'stages/redistribution').exists()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','lock','pilot','holdout','probe','stress','quality',
        'verify-quality','score','timer','verify-timer','analysis'])
    parser.add_argument('--parent',type=Path)
    parser.add_argument('--tests',type=Path)
    parser.add_argument('--limit',type=int,default=10,choices=range(1,11))
    parser.add_argument('--consumers',type=int,default=3,choices=range(1,10))
    args = parser.parse_args()
    mode = args.mode
    guard()
    if mode=='prepare':
        return prepare(args.parent)
    with configured():
        if mode=='score':
            from redistribution.score import main as score
            return score()
        if mode=='analysis':
            from .analysis import analyze
            return analyze()
        with (ROOT/'dispatch.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if mode=='lock':
                return base.lock(args.tests.resolve())
            from .verify import validate,preflight
            kind = 'quality' if mode=='stress' else mode.removeprefix('verify-')
            jobs = base.plan(kind,args.limit)
            base.store_plan(kind,jobs,STUDY)
            if mode.startswith('verify-'):
                return validate(kind,jobs)
            if kind=='quality':
                sample = [j for j in jobs if j['arm']=='N' and j['cat'] in ('fabric','sheet_metal') and
                          j['op'] in (*catalog.HELD,'Harmonic','HarmonicWeight','K16Near','LogGabor')]
                assert len(sample)==12
                if mode=='stress':
                    jobs = sample
                else:
                    assert all(completed(j) for j in sample)
                    base.require('stress')
            print(mode,len(jobs),'packets',sum(len(j['methods']) for j in jobs),'cells',flush=True)
            dispatch.launch(kind,jobs,STUDY,snapshot,base.verify,module='harmonics.service',
                            limit=args.limit,consumers=args.consumers)
            if mode in ('pilot','probe','holdout','stress'):
                preflight(mode,jobs)


if __name__=='__main__':
    main()
