"""Seal local Run evidence and prepare (never commit) the lightweight transfer record."""
from __future__ import annotations

from datetime import datetime,timezone
from pathlib import Path
import shutil
import subprocess

from redistribution.space import guard
from signalops.provenance import ROOT, HERE, checked, digest, new_id, read, sha, write

REPO=HERE.parents[4]
META=ROOT/'meta'
BASELINE='970d749d34b866815169cec7f4c70072fa2914c6'


def snapshot(groups,files=()):
    dest=ROOT/'source'/new_id()
    dest.mkdir(parents=True,exist_ok=False)
    paths=set(files)
    for group in groups:
        paths.update(x for x in (HERE/group).rglob('*') if x.suffix in ('.py','.md','.txt','.cu','.sh'))
    sources={str(x.resolve().relative_to(REPO)):sha(x) for x in sorted(paths)}
    for rel,fp in sources.items():
        target=dest/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(REPO/rel,target)
        checked(target,fp)
    for name,cmd in [('git-head',['rev-parse','HEAD']),('git.state',['status','-sb','-uall']),
                     ('full.diff',['diff','--binary','HEAD'])]:
        (dest/name).write_bytes(subprocess.check_output(['git',*cmd],cwd=REPO))
    assert (dest/'git-head').read_text().strip()==(META/'git-head').read_text().strip()==BASELINE
    write(dest/'fingerprints.json',sources)
    return dict(git_commit=BASELINE,working_tree_hash=digest(sources),snapshot_uri=str(dest))


def inventory(path):
    """Raw paths remain local. Exclude the HMAC secret, scratch, and this ongoing archive log."""
    index={}
    for f in sorted(ROOT.rglob('*')):
        key=f.relative_to(ROOT)
        if key.parts[0] in ('archive','tmp') or f.name=='anonymous.key' or str(key).startswith('logs/archive-run-'):
            continue
        if f.is_file():
            assert f.resolve().is_relative_to(ROOT)
            index[str(key)]=[sha(f),f.stat().st_size]
    assert all(any(k.startswith(d+'/') for k in index) for d in ('source','logs','meta'))
    write(path,index)
    return dict(sha256=sha(path),size_bytes=path.stat().st_size,entries=len(index),
                indexed_bytes=sum(v[1] for v in index.values()),retention='key',state='persisted',
                uri=str(path),persistent_uri=str(path),verified_at=datetime.now(timezone.utc).isoformat())


def commands():
    events={}
    for name in ('logs','overlap','real','screen_real'):
        for c in sorted((ROOT/name).glob('*.command')):
            if name=='logs' and c.name.startswith('archive-run-'):
                continue
            assert c.with_suffix('.log').is_file() and c.with_suffix('.exit').is_file(),c
            events[str(c.relative_to(ROOT).with_suffix(''))]=int(c.with_suffix('.exit').read_text())
    for c in sorted((ROOT/'orientation').rglob('command.sh')):
        assert (c.parent/'run.log').exists()
        events[str(c.parent.relative_to(ROOT))]=int((c.parent/'exit').read_text())
    assert events['logs/monitor-1']==0 and (META/'monitor.done').is_file()
    return events


def finalize(record,sources):
    guard()
    summary={str(p.relative_to(REPO)):sha(p) for p in sorted(set(sources))}
    log=ROOT/'logs/space.tsv'
    events=commands()
    disks=[int(r.split('\t')[1]) for r in log.read_text().splitlines()]
    assert min(disks)>=30*2**30
    dest=ROOT/'archive'/new_id()
    dest.mkdir(exist_ok=False,parents=True)
    item=inventory(dest/'files.json')
    start=datetime.strptime(ROOT.name[:16],'%Y%m%dT%H%M%SZ').replace(tzinfo=timezone.utc)
    result=dict(**record,experiment_id='E002',run_id=ROOT.name,status='passed',artifact_uri=str(ROOT),
            start_utc=start.isoformat(),elapsed_s=(datetime.now(timezone.utc)-start).total_seconds(),
            command=dict(directory=str(HERE),log_root=str(ROOT),attempts=events,entry='redistribution/run.sh',
                exact_arguments='<attempt>.command or orientation/**/command.sh'),
            source_records=sorted(summary),authored_source_sha256=summary,
            failed_commands={k:v for k,v in events.items() if v},
            storage=dict(log='logs/space.tsv',samples=len(disks),minimum_available_bytes=min(disks),
                         check_interval_s=10,stop_gib=36,reserve_gib=30),evidence=[item])
    write(dest/'run.json',result)
    print(dest/'run.json')


def check_seal():
    """Read back the registered transfer or value inventory without scoring any input."""
    assert __debug__ and ROOT.is_absolute() and ROOT.resolve()==ROOT
    reg=read(HERE/'results/runs'/(ROOT.name+'.json'))
    assert reg['status']=='passed' and reg['run_id']==ROOT.name and reg['artifact_uri']==str(ROOT)
    assert reg['study'] in ('transfer','value') and reg['git_commit']==BASELINE
    pub=HERE/'results'/reg['study']/'evidence.json'
    info=read(checked(pub,reg['acceptance']['evidence_sha256']))
    assert info['run']==ROOT.name and info['protocol']==reg['config_hash']
    assert set(reg['source_records'])==set(reg['authored_source_sha256'])
    for name,fp in reg['authored_source_sha256'].items():
        path=REPO/name
        assert path.resolve().is_relative_to(REPO)
        checked(path,fp)
    item,=reg['evidence']
    manifest=Path(item['uri'])
    assert manifest.resolve().is_relative_to(ROOT/'archive') and manifest.name=='files.json'
    assert item['state']=='persisted' and manifest.stat().st_size==item['size_bytes']
    assert read(manifest.with_name('run.json'))==reg
    files=read(checked(manifest,item['sha256']))
    assert len(files)==item['entries'] and sum(v[1] for v in files.values())==item['indexed_bytes']
    for name,(fp,size) in files.items():
        path=ROOT/name
        assert path.resolve().is_relative_to(ROOT) and path.name!='anonymous.key'
        assert path.stat().st_size==size
        checked(path,fp)
    snap=Path(reg['snapshot_uri'])/'fingerprints.json'
    assert str(snap.relative_to(ROOT)) in files and digest(read(snap))==reg['working_tree_hash']
    assert commands()==reg['command']['attempts']
    disks=[int(r.split('\t')[1]) for r in (ROOT/'logs/space.tsv').read_text().splitlines()]
    assert len(disks)==reg['storage']['samples']
    assert min(disks)==reg['storage']['minimum_available_bytes']>=30*2**30
    assert not list((Path('/dev/shm')/('fad-e002-'+ROOT.name)).glob('*'))
    print('Verified',reg['study'],ROOT.name,len(files),'files',item['indexed_bytes'],'bytes',
          len(disks),'samples',round(min(disks)/2**30,3),'GiB min free')


def main():
    from . import recheck,stage,export
    export.run(True)  # Recheck each task, score, timer and decision before indexing bytes.
    meta,decision,t=recheck.validate()
    assert meta['run']==ROOT.name
    for k,h in meta['receipts'].items():
        checked(ROOT/k,h)
    for name in meta['stages']:
        assert stage.validate(name)==meta['stages'][name]['protocol']
    for name in ('A','B','C'):
        timer=read(ROOT/'stages'/name/'timing-accepted.json')
        for key,fp in timer['receipts'].items():
            assert checked(ROOT/'tasks'/key/'accepted.json',fp)
    assert not list((Path('/dev/shm')/('fad-e002-'+ROOT.name)).glob('*'))
    hw=read(META/'hardware.json')
    assert hw['env']==sha(META/'pip.freeze')
    out=HERE/'results/transfer'
    summaries=['inventory.json','decisions.json','evidence.json','primary.csv','means.csv','timing.csv',
               'products.csv','support.csv','sessions.csv']
    metrics=[]
    for r in t['primary']:
        for metric in ['delta','simultaneous_low','simultaneous_high','worst_omission']:
            if r[metric]:
                metrics.append(dict(name='coverage_'+metric,task='transfer',split='C-Real-VisA',
                          arm=f"M/{r['method']}-{r['control']}",unit='fraction',value=float(r[metric]),
                          source=str((out/'primary.csv').relative_to(REPO))))
    parents=[read(HERE/'results'/x/'evidence.json')['run'] for x in
             ['redistribution','harmonics','aggregation','ties','illumination']]
    assert parents[0]==read(META/'past.json')['parent']
    cohort=read(META/'cohort.json')
    snap=snapshot(['transfer','signalops','aggregation','redistribution','harmonics','expansion','ties',
                  '../E001-resolution-sensitivity/fad'],[HERE/'PLAN.md',HERE/'redistribution/real-release.tsv'])
    report=dict(**snap,kind='evaluation',study='transfer',parent_run_ids=parents,config_hash=meta['protocol'],
        gpu_hours=meta['hardware']['gpu_hours'],
        gpu_accounting='GPU service lifetimes (including waits and teardown) plus hardware checks. No reservation.',
        hardware=dict(host='gpu39',cards='NVIDIA GeForce RTX 2080 Ti 11264 MiB',arch='sm_75',driver='525.105.17',
                      gpu_uuid=hw['devices'],cpu='2 x Intel Xeon Gold 6136, 48 logical CPUs'),
        model_revision='RGB only, no checkpoint',
        dataset_revision=dict(assets=['Real-IAD 1024 C1','VisA 1cls','MVTec AD','KSDD2'],
                   real_revision='6713deac4c5fb286c2139b2d674258a25af5ddde',
                   scope='local extracted files with per-file hashes; AD 2 only for duplicate check',
                   cohort=sha(META/'cohort.json'),inventory=sha(out/'inventory.json'),roster=cohort['roster'],
                   frames=cohort['frames'],support=cohort['support'],inputs=cohort['inputs']),
        evaluator_revision=meta['versions'],environment=dict(freeze=hw['env'],libraries=hw['builds'],python='3.10.18',
                   torch='2.4.1+cu121',nvcc='11.8.89',precision='FP32/complex64, original FP64 & integer paths, TF32 off'),
        acceptance=dict(outcome='passed',scope='A development, B screening, C one frozen validation',
                      stages={k:v['protocol'] for k,v in meta['stages'].items()},counts=meta['counts'],
                      family=4,formal=len(t['primary']),passed_primary=sum(x['passes'] for x in decision['C']['confirm']),
                      timing=sum(int(r['calls']) for r in t['timing']),evidence_sha256=sha(out/'evidence.json')),
        failed_task_receipts=[str(p.relative_to(ROOT)) for p in sorted((ROOT/'tasks').glob('*/*/failed.json'))],
        metrics=metrics)
    finalize(report,[out/k for k in summaries]+[HERE/'transfer'/k for k in
             ['DESIGN.md','CHALLENGER.md','PRODUCTS.md','TIMING.md','SCREEN_REAL.md','ORIENTATION.md']])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true',help='read back this registered Run, no writes')
    if parser.parse_args().check:
        check_seal()
    else:
        main()
