"""Check final provenance and create a Run record outside Git, for tools/register_run.py."""
from __future__ import annotations
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import subprocess
import sys

import pandas as pd

from .provenance import ROOT, HERE, sha, digest, read, checked, new_id, capture, stamp, write
from .catalog import invariants
from .dispatch import gate, verify_lock, active, completed
from .validate import plans
from .publish import STAGES, cross_source

RESULTS = HERE/'results'
PREFIX = 'topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization'


def hardware_log():
    """Sum disjoint per-card worker wall times, never double-charge a reused packet."""
    batches=[]
    for start in sorted((ROOT/'logs').glob('20*/start.json')):
        path=start.parent
        config=read(start)
        end=read(path/'finish.json')
        assert sha(path/'plan.json')==config['plan']
        shas=read(ROOT/'source'/path.name/'fingerprints.json')
        assert digest(shas)==config['source']['source']
        devices={}
        time={}
        for f in sorted(path.glob('gpu*.json')):
            record=read(f)
            g=record['gpu']
            assert 1<=g<=7 and config['devices'][str(g)]==record['uuid']
            devices[g]=record['uuid']
            time[g]=record['seconds']
        if end['status']=='passed':
            assert sorted(time)==list(range(1,8)) and not end['failures']
        batches.append(dict(stage=config['stage'],kind=config['kind'],id=path.name,
                            start=end['start'],end=end['end'],status=end['status'],
                            source=config['source']['source'],plan=config['plan'],jobs=len(read(path/'plan.json')),
                            worker_seconds=round(sum(time.values()),6),per_device_seconds={g:round(t,6) for g,t in time.items()},
                            failure_count=len(end['failures']),raw_logs=str(path)))
    assert all(any(x['stage']==stage and x['kind']==kind and x['status']=='passed' for x in batches)
               for stage in ['P1',*STAGES] for kind in (['quality'] if stage=='P1' else ['quality','timer']))
    return batches


def stage_records():
    lock=verify_lock()
    assert lock['m']==8 and lock['group_overlap']==0
    p0=read(ROOT/'stages/P0/accepted.json')
    assert p0['protocol']==digest(invariants())
    assert sha(ROOT/'meta/inputs.json')==p0['inputs']
    checks=read(RESULTS/'evidence.json')
    assert checks['protocol']==p0['protocol'] and checks['run']==ROOT.name
    for name,fp in checks['published_sha256'].items():
        checked(RESULTS/name,fp)
    summaries={}
    parent={}
    counts=Counter()
    for stage in ('P0','P1',*STAGES):
        folder=ROOT/'stages'/stage
        rec=read(folder/'accepted.json')
        assert rec['status']=='passed' and rec['protocol']==p0['protocol']
        report=summaries[stage]=dict(status=rec['status'],receipt=sha(folder/'accepted.json'))
        if stage=='P0':
            continue
        report.update(rec['counts'])
        if stage=='P1':
            receipts=rec['tasks']
        else:
            gate(stage)
            receipts=read(checked(folder/'quality-verified.json',rec['quality']))['tasks']
            score=read(checked(folder/'scored/score.json',rec['metrics']['score']))
            for name,fp in score['files'].items():
                checked(folder/'scored'/name,fp)
            for name,fp in rec['metrics']['tables'].items():
                checked(folder/'tables'/name,fp)
            for job in plans(stage,'timer'):
                checked(active(job)/'done.json',rec['timing']['jobs'][job['task']])
            report.update({k:rec['metrics'][k] for k in ['queries','groups','tiny_images','tiny_groups','tiny_regions','timing_repeats']})
            item=next(x for x in checks['stages'] if x['stage']==stage)
            audit=read(checked(Path(item['audit_uri']),item['audit']))
            assert audit['source']==sha(HERE/'signalops/audit.py') and audit['checks']['window_pairs']==rec['counts']['window_pairs']
            report.update(full_grid_replay=audit['checks']['window_pairs'],e001_join=item['cross_status'],
                          e001_join_at_stage_acceptance=rec['cross']['status'],e001_join_receipt=item['cross'])
            src,joined=cross_source(folder,rec)
            assert sha(src/'cross.json')==item['cross']
            if joined['status']=='passed':
                v=joined['parent']['versions']
                parent[stage]={k:v[k] for k in ('stage_receipt','replay_receipt','manifest','source_sha256','parent_run',
                                                'protocol_sha256','matrix_sha256','git_commit')}
                checked(Path(v['stage_receipt']['acceptance']),v['stage_receipt']['acceptance_sha256'])
                if v['replay_receipt']:
                    assert v['replay_receipt']==parent['P2a']['stage_receipt']
        assert {task:sha(ROOT/'tasks'/task/'accepted.json') for task in receipts}==receipts
        counts.update(receipts.keys())
    assert sum(n==2 for n in counts.values())==len(read(ROOT/'stages/P2a/quality-plan.json'))
    assert max(counts.values())==2
    return summaries, parent


def raw_index(target):
    # Check the shapes and raw anonymous rasters once more against both input manifests.
    expected={}
    for pool in ['dev','confirm']:
        data=read(ROOT/'meta'/f'{pool}-pixels.json')
        receipt=read(ROOT/'meta'/f'{pool}-verified.json')
        assert digest(data)==receipt['decoded']
        for uid,task in data.items():
            f=ROOT/'rgb'/(uid+'.npy')
            assert expected.setdefault(f,task['source'])==task['source']
    assert set((ROOT/'rgb').glob('*.npy'))==set(expected)
    for receipt in (ROOT/'tasks').glob('*/accepted.json'):
        done=read(receipt)
        directory=receipt.parent/done['attempt']
        assert done==read(directory/'done.json')
        for filename,checksum in done['files'].items():
            expected[directory/filename]=checksum
    for receipt in (ROOT/'source').glob('*/fingerprints.json'):
        for f,fp in read(receipt).items():
            expected[receipt.parent/f]=fp
    # Never add disposable compiler caches, detached terminal sockets or the key material to an export.
    file_roots=('meta','build','rgb','source','tasks','stages','audits','cross-cache','logs')
    files=sorted(p for sub in file_roots for p in (ROOT/sub).rglob('*')
                 if p.is_file() and p.name not in {'anonymous.key','register.json'} and not p.name.startswith('closeout-'))
    assert set(expected)<=set(files)
    assert sha(ROOT/'meta/anonymous.key')==read(ROOT/'meta/inputs.json')['key_sha256']
    size=0
    with target.open('x',encoding='utf8') as index:
        for f in files:
            assert not f.is_symlink()
            before=f.stat()
            checksum=sha(f)
            after=f.stat()
            assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
            if f in expected:
                assert checksum==expected[f],f
            size+=before.st_size
            index.write(f"{checksum}  {f.relative_to(ROOT).as_posix()}\n")
    return dict(files=len(files),size_bytes=size,index_sha256=sha(target),index_uri=str(target))


def contrasts():
    rows=[]
    for f in pd.read_csv(RESULTS/'P3/comparisons.csv').itertuples(index=False):
        for name in ('coverage_delta','coverage_simultaneous_low','coverage_simultaneous_high','miss_delta',
                     'gate_coverage_delta','gate_actual_area_delta','gate_false_open_delta'):
            delta=getattr(f,name)
            if not pd.isna(delta):
                rows.append(dict(name=name,value=round(100*delta,9),unit='pp',split='P3',
                                task='E002 tiny localization and conditional viewing',arm=f'{f.arm}/{f.candidate}-{f.opponent}',
                                source=PREFIX+'/results/P3/comparisons.csv'))
    return rows


def patch(directory):
    """Save untracked source changes as well as the tracked diff. Never stage anything."""
    with (directory/'implementation.patch').open('xb') as output:
        subprocess.run(['git','diff','--relative','--binary','HEAD','--','.'],cwd=HERE,stdout=output,check=True)
        names=subprocess.check_output(['git','ls-files','-o','--exclude-standard','-z','--','.'],cwd=HERE)
        for name in sorted(filter(None,names.decode().split('\0'))):
            if name.startswith('results/'):
                continue
            assert Path(name).suffix in {'.md','.py','.cu','.sh'}
            done=subprocess.run(['git','diff','--no-index','--binary','--','/dev/null',name],cwd=HERE,stdout=output)
            assert done.returncode in (0,1)


def register():
    active_sha=(ROOT/'meta/git-head').read_text().strip()
    assert active_sha==subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip()
    assert Path(subprocess.check_output(['git','rev-parse','--show-toplevel'],cwd=HERE,text=True).strip())/PREFIX==HERE
    from .verify_export import check
    check(RESULTS)
    snapshot=capture(new_id())
    code=ROOT/'source'/snapshot['id']
    patch(code)
    archive=ROOT/'archive'/snapshot['id']
    archive.mkdir(parents=True)
    stages,parent=stage_records()
    sessions=hardware_log()
    total=sum(x['worker_seconds'] for x in sessions)
    jobs=len(list((ROOT/'tasks').glob('*/accepted.json')))
    failed=sorted(str(x.relative_to(ROOT)) for x in (ROOT/'tasks').glob('*/*/failed.json'))
    checks=raw_index(archive/'SHA256SUMS')
    print('rechecked',checks,flush=True)
    config=read(ROOT/'meta/inputs.json')
    evidence=read(RESULTS/'evidence.json')
    gpu={str(g):u for g,u in read(Path(sessions[0]['raw_logs'])/'start.json')['devices'].items() if g!='0'}
    assert len(gpu)==7
    metrics=contrasts()
    runbook=PREFIX+'/RUNBOOK.md'
    source_records=[PREFIX+'/'+p for p in ('PLAN.md','RUNBOOK.md','REPORT.md','results/evidence.json','results/startup.csv','results/P2b/rankings.csv',
                                            'results/P3/lock-summary.json','results/P3/comparisons.csv')]
    commands=[str(p.relative_to(ROOT)) for p in sorted((ROOT/'logs').glob('*.command')) if not p.name.startswith('closeout-')]
    start=datetime.strptime(ROOT.name.split('-')[0],'%Y%m%dT%H%M%SZ').replace(tzinfo=timezone.utc)
    finish=datetime.now(timezone.utc)
    run=dict(experiment_id='E002',run_id=ROOT.name,status='passed',kind='evaluation',parent_run_ids=[],
             artifact_uri=str(ROOT),git_commit=active_sha,config_hash=stages_config(evidence),
             working_tree_hash=snapshot['source'],snapshot_uri=str(code),source_records=source_records,
             authored_source_sha256={k:sha(HERE/k[len(PREFIX)+1:]) for k in source_records},
             command={'cwd':str(HERE),'E002_RUN':str(ROOT),'E001_RUN':config['parent_uri'],
                      'initial':['./run.sh prepare dev --workers 12','./run.sh build','./run.sh test',
                                 './run.sh dispatch P0 check --tests "$E002_RUN/logs/preflight3.log"'],
                      'scripts':commands,'instructions':runbook,'aggregate':'./run.sh publish'},
             model_revision='E002 uses only decoded RGB. The optional E001 block 16 join is read-only.',
             external_dependencies={'E001_role':'immutable source, groups and post-seal model join',
                                    'E001_run':Path(config['parent_uri']).name,'E001_config':config['parent_cfg'],
                                    'accepted_joins':parent},
             dataset_revision=dict(manifest=config['manifest'],source_audit=config['dataset']['source_audit_sha256'],
                                   real='6713deac4c5fb286c2139b2d674258a25af5ddde',split='A2 public grouped scenes and Real-IAD 1024 C1 grouped objects',
                                   confirmation=config['dataset']['sha256']['confirmation.jsonl'],roster=str(ROOT/'meta/inputs.json')),
             evaluator_revision={k:snapshot['files'][f'signalops/{k}'] for k in
                                 ('integrals.cu','windows.py','pixels.py','score.py','statistics.py','stage.py','cross.py','audit.py')},
             hardware=dict(host='gpu41',cpu='AMD EPYC 7742 x2',cards='RTX 3090 24 GiB',gpu_uuid=gpu,driver='620.70.06'),
             environment=dict(python='3.10.18',torch='2.4.1+cu121',nvcc='11.1.74',pip_freeze=sha(ROOT/'meta/pip.freeze'),
                              pip_uri=str(ROOT/'meta/pip.freeze'),precision='FP32, TF32 off',batch=1,cpu_threads=1,cufft_cache=128),
             gpu_hours=round(total/3600,8),gpu_accounting='Per-card worker wall time including initialization and the separate synchronized cold process probe. Excludes reservations and E001. Reused tasks counted once.',
             start_utc=start.isoformat(),closed_utc=finish.isoformat(),elapsed_s=round((finish-start).total_seconds(),3),
             attempts=sessions,failed_task_receipts=failed,
             acceptance=dict(stages=stages,accepted_jobs=jobs,failed_attempts=len(failed),
                             run_index=checks,freeze=sha(ROOT/'stages/P2b/freeze.json'),
                             cold_start_processes=len(evidence['startup_receipts']),
                             curated_fingerprints=sha(RESULTS/'evidence.json')),
             metrics=metrics,evidence=[{'uri':str(archive/'SHA256SUMS'),'retention':'key','state':'available',
                                       'sha256':checks['index_sha256'],'size_bytes':(archive/'SHA256SUMS').stat().st_size},
                                      {'uri':str(ROOT/'tasks'),'retention':'key','state':'available'},
                                      {'uri':str(ROOT/'stages'),'retention':'key','state':'available'},
                                      {'uri':str(ROOT/'rgb'),'retention':'reproducible','state':'available'}])
    write(archive/'register.json',run)
    print('record',archive/'register.json',run['gpu_hours'],'GPU h',len(metrics),'metrics',flush=True)


def stages_config(evidence):
    result=digest(invariants())
    assert result==evidence['protocol']==read(ROOT/'stages/P0/accepted.json')['protocol']
    return result


if __name__=='__main__':
    register()
