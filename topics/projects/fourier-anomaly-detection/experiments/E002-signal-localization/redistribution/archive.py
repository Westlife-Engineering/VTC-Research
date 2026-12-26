"""Seal a completed Run into a private index, then build the lightweight registration input."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import subprocess

from expansion.interpret import read_csv
from signalops.provenance import ROOT, HERE, checked, digest, new_id, read, sha, write
from . import runner as base
from .space import guard

REPO = HERE.parents[4]
ARCHIVE = ROOT/'archive'
BASELINE = '970d749d34b866815169cec7f4c70072fa2914c6'


def evidence_manifest(path):
    """Exclude ephemeral caches, private key bytes, and the command creating this index."""
    index = {}
    for folder in ('tasks','source','stages','private','rgb','meta','build','parent','logs','audits'):
        for item in sorted((ROOT/folder).rglob('*')):
            if not item.is_file() or item.name=='anonymous.key':
                continue
            if folder=='logs' and item.name.startswith('archive-run-'):
                continue
            index[item.relative_to(ROOT).as_posix()] = [sha(item),item.stat().st_size]
    assert all(any(name.startswith(folder+'/') for name in index) for folder in ('source','stages','logs','meta'))
    write(path,index)
    return dict(sha256=sha(path),size_bytes=path.stat().st_size,entries=len(index),
                indexed_bytes=sum(v[1] for v in index.values()),retention='key',state='persisted',
                uri=str(path),persistent_uri=str(path),verified_at=datetime.now(timezone.utc).isoformat())


def metrics(study,out):
    data = read_csv(out/'main.csv')
    focal = read_csv(out/'focal.csv')
    table = data.merge(focal[['arm','method']],on=['arm','method'],validate='one_to_one')
    assert len(table)==len(focal)
    rows = []
    for _,r in table.iterrows():
        for k in ('coverage','miss','gated_coverage','false_open','ap'):
            rows.append(dict(name=k,task=study,split='P2b-dev',arm=r['arm']+'/'+r['method'],
                             unit='fraction',value=float(r[k]),source=str((out/'main.csv').relative_to(REPO))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',choices=['redistribution','harmonics'])
    args = parser.parse_args()
    guard()
    study = args.study
    here = HERE/'results'
    out = here/study
    record = read(out/'evidence.json')
    stage = ROOT/'stages'/study
    for k,v in record['published'].items():
        checked(out/k,v)
    for k,v in record['receipts'].items():
        checked(stage/k,v)
    lock = read(stage/'lock.json')
    assert lock['hash']==digest(lock['protocol'])==record['protocol'] and record['run']==ROOT.name
    assert (ROOT/'meta/git-head').read_text().strip()==BASELINE
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==BASELINE
    assert record['status']=='passed' and record['development_only']
    checked(ROOT/'meta/released.json',record['released'])
    assert (ROOT/'meta/monitor.done').exists()
    for name,v in lock['protocol']['code'].items():
        checked(HERE/name,v)
    cmds = {}
    for command in sorted((ROOT/'logs').glob('*.command')):
        if command.name.startswith('archive-run-'):
            continue
        f = command.with_suffix('.exit')
        assert f.is_file() and command.with_suffix('.log').is_file(), command
        cmds[command.stem] = int(f.read_text())
    assert cmds['monitor-1']==0
    for file in sorted((ROOT/'source').glob('*/fingerprints.json')):
        for key,fp in read(file).items():
            checked(file.parent/key,fp)
    if study=='redistribution':
        snap = base.snapshot(new_id())
        parents = [read(here/p/'evidence.json')['run'] for p in ('','extension','binding')]
        parents.insert(0,'20261225T124457Z-gpu41-b014a9188a9f4e37a4d852e8c20ff879')
    else:
        from harmonics.run import snapshot
        snap = snapshot(new_id())
        parents = [record['parent_id']]
    hardware = read(ROOT/'meta/hardware.json')
    assert hardware['env']==sha(ROOT/'meta/pip.freeze')
    start = datetime.strptime(ROOT.name[:16],'%Y%m%dT%H%M%SZ').replace(tzinfo=timezone.utc)
    src = [out/'evidence.json',out/'main.csv',out/'focal.csv',out/'contrasts.csv',
           out/'strongest.csv',out/'decision.csv',out/'timing.csv',out/'memory.csv',out/'ranking_macro.csv',
           HERE/study/'PLAN.md',HERE/'redistribution/requirements-gpu39.txt',
           HERE/'redistribution/real-release.tsv']
    source = {f.relative_to(REPO).as_posix():sha(f) for f in src}
    failed = [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'tasks').glob('*/*/failed.json'))]
    archive = ARCHIVE/new_id()
    archive.mkdir(parents=True,exist_ok=False)
    evidence = evidence_manifest(archive/'files.json')
    meta = read(ROOT/'meta/inputs.json')
    data = dict(manifest=meta['historical_manifest'],matrix=meta['parent_scientific_matrix'],
                inventory=meta['source_inventory'],dev_inputs=meta['dev'],geometry=meta['geometry'],
                real_revision='6713deac4c5fb286c2139b2d674258a25af5ddde',
                datasets=['MVTec AD 2','Real-IAD 1024 C1'],split='P2b dev',
                queries=926,calibration=234,bank=112,tiny=388,domains=784,groups=471,tiny_groups=212)
    report = dict(experiment_id='E002',study=study,run_id=ROOT.name,kind='evaluation',status='passed',
        parent_run_ids=parents,git_commit=BASELINE,config_hash=record['protocol'],artifact_uri=str(ROOT),
        start_utc=start.isoformat(),elapsed_s=(datetime.now(timezone.utc)-start).total_seconds(),
        working_tree_hash=snap['source'],snapshot_uri=str(ROOT/'source'/snap['id']),
        command=dict(directory=str(HERE),log_root=str(ROOT/'logs'),attempts=cmds,
                     entry='redistribution/run.sh',exact_arguments='logs/<attempt>.command'),
        source_records=sorted(source),authored_source_sha256=source,
        hardware=dict(cards='NVIDIA GeForce RTX 2080 Ti, 11264 MiB',host='gpu39',
                      gpu_uuid=hardware['devices'],driver='525.105.17',arch='sm_75',
                      cpu='2 x Intel Xeon Gold 6136, 48 logical CPUs'),
        gpu_hours=record['hardware']['gpu_hours'],
        gpu_accounting='Physical GPU service lifetime including startup, waits and teardown. '
                       'The initial study includes hardware probes. No reserved devices.',
        model_revision='RGB only, no checkpoint',dataset_revision=data,
        environment=dict(python='3.10.18',torch='2.4.1+cu121',nvcc='11.8.89',
                         freeze=hardware['env'],libraries=hardware['builds'],precision=lock['protocol']['precision']),
        evaluator_revision={k:snap['files'][k] for k in
            ['signalops/integrals.cu','signalops/windows.py','signalops/pixels.py','signalops/statistics.py',
             'redistribution/pixel.py','redistribution/score.py','redistribution/analysis.py',
             'expansion/tables.py','expansion/interpret.py','additional/resample.py',
             *( ['harmonics/analysis.py'] if study=='harmonics' else ['redistribution/readout.py'])]},
        acceptance=dict(outcome='passed',scope='P2b development only',p3_used=False,paired_groups=212,
                        protocol=record['protocol'],cells=record['responses']['panels'],
                        contrasts=record['diagnostic_pairs'],timed_calls=record['timing']['records'],
                        evidence_sha256=sha(out/'evidence.json')),
        failed_commands={k:v for k,v in cmds.items() if v},failed_task_receipts=failed,
        evidence=[evidence,dict(retention='temporary',state='cleaned',uri=f'/dev/shm/fad-e002-{ROOT.name}')],
        metrics=metrics(study,out))
    write(archive/'run.json',report)
    print(archive/'run.json')


if __name__=='__main__':
    main()
