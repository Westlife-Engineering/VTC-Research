"""CPU-only post-seal analyses. A new PID, receipt and directory for each stage."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .space import guard
from .recheck import BASELINE, REPO, rows
from signalops.provenance import HERE, ROOT, checked, digest, elapsed, new_id, read, sha, stamp, t0, write


def snapshot(version):
    label = new_id()
    folder = ROOT/'source'/label
    folder.mkdir(parents=True,exist_ok=False)
    for k,v in version['code'].items():
        dest = folder/k
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(checked(REPO/k,v),dest)
        checked(dest,v)
    write(folder/'fingerprints.json',version['code'])
    for name,cmd in [('git.diff',['diff','--binary']),('git.state',['status','-sb','-uall']),('git.head',['rev-parse','HEAD'])]:
        (folder/name).write_bytes(subprocess.check_output(['git',*cmd],cwd=HERE))
    return dict(id=label,source=digest(version['code']))


def verify(lock,protocol):
    obj = read(lock)
    checked(obj['tests'],obj['test_sha'])
    assert obj['hash']==digest(obj['protocol'])==digest(protocol())
    return obj['hash']


def accepted(stage,label,fp):
    rec = read(stage/label/'receipt.json')
    assert rec['protocol']==fp and rec['stage']==label and rec['status']=='passed'
    for name,h in rec['files'].items():
        checked(stage/label/name,h)
    return rec


def export(study,fp,stage,public,description):
    from additional.export import human,compress
    from redistribution.resources import disk
    items = {k:accepted(stage,k,fp) for k in ('blind','scored','tables')}
    assert items['scored']['blind']==sha(stage/'blind/receipt.json')
    assert items['tables']['score']==sha(stage/'scored/receipt.json')
    assert (ROOT/'meta/monitor.done').is_file()
    assert (ROOT/'logs/monitor-1.exit').read_text().strip()=='0'
    with TemporaryDirectory(dir=public.parent) as tmp:
        out = Path(tmp)/study
        out.mkdir()
        for k in items['tables']['files']:
            f = stage/'tables'/k
            if k in ('classes.csv','paired.csv'):
                compress(f,out/'tables')
            else:
                human(f,out/k)
        write(out/'sources.json',read(stage/'lock.json')['protocol']['code'])
        published = {f.relative_to(out).as_posix():sha(f) for f in sorted(out.rglob('*')) if f.is_file()}
        write(out/'evidence.json',dict(run=ROOT.name,protocol=fp,study=study,status='passed',
            kind='score-only',development_only=True,split='P2b dev',gpu_hours=0,disk=disk(),**description,
            receipts={k:sha(stage/k/'receipt.json') for k in items},
            stages={k:{x:v for x,v in item.items() if x not in ('files','command')} for k,item in items.items()},
            published=published))
        assert not public.exists()
        out.rename(public)
    print('published',public,sha(public/'evidence.json'))


def archive(study,fp,stage,public,parents,metrics):
    from redistribution.archive import evidence_manifest
    pub = read(public/'evidence.json')
    assert pub['protocol']==fp and pub['run']==ROOT.name
    for k,h in pub['published'].items():
        checked(public/k,h)
    for k,h in pub['receipts'].items():
        checked(stage/k/'receipt.json',h)
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==BASELINE
    parent_ids = [read(src/'evidence.json')['run'] for src in parents]
    assert len(set(parent_ids))==len(parents) and ROOT.name not in parent_ids
    parent = read(HERE/'results/runs'/(parent_ids[0]+'.json'))
    for src,pid in zip(parents,parent_ids,strict=True):
        info = read(HERE/'results/runs'/(pid+'.json'))
        checked(src/'evidence.json',info['acceptance']['evidence_sha256'])
        assert info['status']=='passed' and info['dataset_revision']==parent['dataset_revision']
    lock = read(stage/'lock.json')
    snap = lock['snapshot']
    folder = ROOT/'source'/snap['id']
    manifest = read(folder/'fingerprints.json')
    assert manifest==lock['protocol']['code'] and digest(manifest)==snap['source']
    for k,h in manifest.items():
        checked(folder/k,h)
    start = datetime.strptime(ROOT.name[:16],'%Y%m%dT%H%M%SZ').replace(tzinfo=timezone.utc)
    cmds = {}
    for cmd in sorted((ROOT/'logs').glob('*.command')):
        if not cmd.name.startswith('archive-run-'):
            assert cmd.with_suffix('.log').is_file()
            cmds[cmd.stem] = int(cmd.with_suffix('.exit').read_text())
    folder2 = ROOT/'archive'/new_id()
    folder2.mkdir(parents=True)
    evidence = evidence_manifest(folder2/'files.json')
    sources = {p.relative_to(REPO).as_posix():sha(p) for p in [HERE/study/'PLAN.md',
        *(src/'evidence.json' for src in parents), public/'evidence.json',
        public/'decision.csv',public/'contrasts.csv',public/'main.csv']}
    values = metrics(rows(public/'main.csv'))
    assert values
    stats = [dict(name=k,task=study,split='P2b-dev',arm=arm,unit='fraction',value=float(v),
                  source=(public/'main.csv').relative_to(REPO).as_posix()) for arm,k,v in values]
    obj = dict(experiment_id='E002',run_id=ROOT.name,kind='score-only',parent_run_ids=parent_ids,
        study=study,git_commit=BASELINE,status='passed',config_hash=fp,working_tree_hash=snap['source'],
        snapshot_uri=str(folder),artifact_uri=str(ROOT),gpu_hours=0,hardware=dict(host='gpu39',cpu=parent['hardware']['cpu']),
        dataset_revision=parent['dataset_revision'],model_revision='Frozen integer 1% hotspot grids of registered parents',
        command=dict(entry='redistribution/run.sh python -m '+study,attempts=cmds,
                     exact_arguments='logs/<attempt>.command',directory=str(HERE),log_root=str(ROOT/'logs')),
        environment=dict(python='3.10.18',freeze=sha(ROOT/'meta/pip.freeze'),device='cpu'),
        evaluator_revision=sha(public/'sources.json'),source_records=sorted(sources),authored_source_sha256=sources,
        evidence=[evidence],failed_commands={k:v for k,v in cmds.items() if v},
        acceptance=dict(p3_used=False,evidence_sha256=sha(public/'evidence.json'),**pub['stages']['tables']),
        start_utc=start.isoformat(),elapsed_s=(datetime.now(timezone.utc)-start).total_seconds(),metrics=stats)
    write(folder2/'run.json',obj)
    print(folder2/'run.json')


def execute(study,protocol,calculate,describe,parents,metrics):
    assert __debug__
    base = ROOT/'stages'/study
    sealed = base/'lock.json'
    public = HERE/'results'/study
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('lock','blind','scored','tables','export','archive'))
    parser.add_argument('--tests',type=Path)
    parser.add_argument('--workers',default=8,type=int,choices=range(1,13))
    args = parser.parse_args()
    guard()
    start = t0()
    stage = args.stage
    with (ROOT/(study+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if stage=='lock':
            assert not sealed.exists()
            tests = args.tests.resolve()
            assert tests.is_relative_to(ROOT/'logs') and tests.with_suffix('.exit').read_text().strip()=='0'
            assert ' passed' in tests.read_text() and 'failed' not in tests.read_text()
            v = protocol()
            assert v['study']==study and not v['confirm'] and v['kind']=='score-only'
            assert v['code'][Path(__file__).relative_to(REPO).as_posix()]==sha(__file__)
            write(sealed,dict(at=stamp(),protocol=v,hash=digest(v),snapshot=snapshot(v),tests=str(tests),
                              test_sha=sha(tests)))
            print('locked',verify(sealed,protocol))
            return
        fp = verify(sealed,protocol)
        if stage=='export':
            return export(study,fp,base,public,describe())
        if stage=='archive':
            return archive(study,fp,base,public,parents,metrics)
        if stage!='blind':
            accepted(base,'blind',fp)
        if stage=='tables':
            accepted(base,'scored',fp)
        target = base/stage
        assert not target.exists()
        with TemporaryDirectory(dir=base) as tmp:
            out = Path(tmp)/stage
            out.mkdir()
            metadata,workers = calculate(stage,out,args.workers)
            assert verify(sealed,protocol)==fp
            assert set(metadata['files'])=={p.name for p in out.iterdir()}
            for k,h in metadata['files'].items():
                checked(out/k,h)
            write(out/'receipt.json',dict(**metadata,protocol=fp,stage=stage,status='passed',
                at=stamp(),execution=elapsed(start),workers=workers,command=sys.argv))
            out.rename(target)
        print('verified',stage,{k:v for k,v in metadata.items() if k!='files'})
