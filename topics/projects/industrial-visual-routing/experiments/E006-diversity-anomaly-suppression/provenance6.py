"""Create and verify the private artifact inventories, small source records and replay receipts."""
from __future__ import annotations

from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from analysis6 import checked_csv, source_snapshot
from common6 import (ALL, DS, GUARD, HERE, HISTORY, H5, PLAN, R, REV, ROOT, SNAP, cohort, csv_rows,
                     digest, encode, hashfile, keyset, load, p, previous, put, require, run_dir, sha)
from contract6 import LOCK, check
from history6 import tag_for
from ledger6 import utc
from stage6 import stages, ready

OUT=HERE/'results'
CANCELED={'banks-superseded':R/'manifest/before-neighbor-trace',
          'banks-precheck':R/'manifest/before-calibration-alias'}
EVIDENCE=R/'evidence'
REGISTERED=OUT/'runs'
SCRIPTS=['*.py','*.cpp','*.sh','experts/*.py','experts/*.txt','experts/*.json']
HOST='gpu41'
TOPIC='industrial-visual-routing'
STD='source '+str(HERE/'runtime.sh')+' && '
PY=os.environ['PY']
TP=os.environ['TP']
GPU={s[0]:s for s in stages()}


def tags():
    return ['preflight','history','inputs','layouts','expert-smoke','expert-dev-KSDD2',
            *['expert-cal-'+ds for ds in DS],*CANCELED,
            *[t for t,_,phase,_,_ in stages() if phase!='test'],
            *['inputs-test-'+ds for ds in DS],*['expert-test-'+ds for ds in DS],
            *[t for t,_,phase,_,_ in stages() if phase=='test'],
            *['analysis-'+ds for ds in DS],'synthesis']


def directory(tag):
    if tag in CANCELED:
        return R/'runs'/load(CANCELED[tag]/'abandoned.json')['run']
    return run_dir(tag)


def uri(path):
    return 'ssh://gpu41'+str(path)


def sources(verify=False):
    names=sorted(str(f.relative_to(HERE)) for pat in SCRIPTS for f in HERE.glob(pat))
    return source_snapshot(names,verify)


def binary_patch(info):
    """Archive all local implementation files, including untracked files, without touching Git's index."""
    raw=bytearray()
    for n in sorted(info['files']):
        rel=str((HERE/n).relative_to(ROOT))
        proc=subprocess.run(['git','diff','--binary','--no-index','--','/dev/null',rel],
                            stdout=subprocess.PIPE,cwd=ROOT)
        require(proc.returncode==1 and proc.stdout.startswith(b'diff --git '),'missing source diff')
        raw.extend(proc.stdout)
    return bytes(raw)


def walk(roots):
    """Referenced symlinks are not followed recursively into E005 or shared caches."""
    seen=set()
    for root in roots:
        require(root.exists(),str(root))
        for path in sorted(root.rglob('*')) if root.is_dir() else [root]:
            if path.is_dir() or path in seen:
                continue
            require(path.is_file(),f'non-file evidence {path}')
            seen.add(path)
            yield path


def inputs_for(tag):
    folder=directory(tag)
    extra=[]
    if tag=='preflight':
        extra=[SNAP,R/'checks',R/'control/tests.json',R/'logs/prepare-01.log',
               R/'logs/all-cpu-01.log',R/'logs/checks-01.log',R/'logs/checks-02.log',
               R/'logs/checks-03.log',R/'logs/freeze-01.log',R/'logs/freeze-02.log',R/'logs/freeze-03.log']
    if tag=='history':
        extra=[R/'logs/history-01.log']
    if tag=='inputs':
        extra=[R/'logs/inputs-01.log']
    if tag=='layouts':
        extra=[R/'logs/ref-layout-01.log']
    if tag=='expert-smoke':
        extra=[R/'expert'/f for f in ('start-smoke.sh','isolated-freeze.txt','pip-freeze.txt',
                                     'wheels.log','acquire.log','wheels.exit','acquire.exit')]
    if tag in CANCELED:
        number=1+list(CANCELED).index(tag)
        extra=[CANCELED[tag],R/f'logs/pipeline-{number:02}.log',R/f'logs/pipeline-{number:02}.rc']
    if tag=='synthesis':
        extra=[LOCK,R/'manifest/analysis-before-dev.json',R/'fleet',R/'pipeline',R/'logs',R/'code',R/'expert/banks',R/'expert/weights',
               R/'monitor/logs/gpus.log',R/'monitor/control/watch.sh']
    return [folder,*extra]


def manifest(tag,verify=False):
    path=EVIDENCE/(directory(tag).name+'.json')
    if verify:
        inventory=load(path)
        require(inventory['run_id']==directory(tag).name and inventory['tag']==tag,'manifest identity')
        members=inventory['members']
        current={str(x.relative_to(R)) for x in walk(inputs_for(tag))}
        require(current==set(members),f'changed artifact inventory for {tag}')
        for relative,(size,h) in members.items():
            f=R/relative
            require(f.stat().st_size==size and hashfile(f)==h,f'bad evidence {f}')
    else:
        members={str(f.relative_to(R)):[f.stat().st_size,hashfile(f)] for f in walk(inputs_for(tag))}
        inventory=dict(run_id=directory(tag).name,tag=tag,members=members,host=HOST,root=str(R))
        if path.exists():
            require(load(path)==inventory,'unreviewed changes after evidence inventory')
        else:
            put(path,inventory)
    return dict(uri=uri(path),sha256=hashfile(path),size_bytes=path.stat().st_size,
                files=len(members),artifact_bytes=sum(size for size,h in members.values()))


def public_json(path,data,verify=False):
    raw=(json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)+'\n').encode()
    if not path.exists() and not verify:
        with path.open('xb') as fp:
            fp.write(raw)
    require(hashfile(path)==sha(raw),f'public receipt drift {path}')


def resource_map():
    return {r['tag']:r for r in csv_rows(OUT/'resources.csv')}


def evidence_ref(file):
    return dict(uri=uri(file),retention='key',state='available',sha256=hashfile(file),
                size_bytes=file.stat().st_size)


def data_revision(ds):
    x=load(p.LOCK)['data'][ds]
    return dict(manifest_sha256=x['sha256'],revision=x['revision'])


def coordinates(tag):
    """The execution command chain, sample scope and category for one logical run."""
    call=lambda script,args='':(STD+shlex.join([PY,'-B','-u',str(HERE/script)])+' '+args).strip()
    if tag=='preflight':
        return 'evaluation','environment',DS,'bash '+str(HERE/'prepare.sh')
    if tag=='history':
        return 'replay','E005-dev-cal-test',DS,call('history6.py')
    if tag=='inputs':
        return 'evaluation','bank-dev-cal',DS,call('inputs6.py')
    if tag=='layouts':
        return 'analysis','normal-reference',DS,call('layouts6.py')
    if tag.startswith('inputs-test-'):
        ds=tag[12:]
        return 'evaluation','test',(ds,),call('inputs6.py','--test '+ds)
    if tag=='expert-smoke':
        return 'inference','smoke',('KSDD2',),(directory(tag)/'attempt-001/command').read_text().strip()
    if tag.startswith('expert-'):
        _,phase,ds=tag.split('-')
        args='test --dataset '+ds+' --workers 8' if phase=='test' else 'pretest --workers 8'
        return 'inference',phase,(ds,),call('industrial6.py',args)
    if tag in GPU or tag in CANCELED:
        _,mode,phase,ds,_=GPU['banks' if tag in CANCELED else tag]
        return ('replay' if mode=='replay' else 'inference'),phase,ds,call('pipeline6.py','follow --arm')
    if tag.startswith('analysis-'):
        ds=tag.split('-')[1]
        return 'score-only','cal-test',(ds,),call('analysis6.py',ds)
    require(tag=='synthesis','unknown tag')
    return 'analysis','dev-cal-test',DS,call('close6.py','synthesize')


def run_info(tag):
    f=directory(tag)
    if tag=='preflight':
        log=(R/'logs/prepare-01.log').read_text().splitlines()
        a=dict(start=datetime.fromisoformat(log[0]).timestamp(),end=datetime.fromisoformat(log[-1]).timestamp(),
               code=load(SNAP/'preflight.json')['code'],old_evidence_sha256=hashfile(f/'previous.log'),
               design_sha256=hashfile(f/'design.sha256'),env_sha256=hashfile(SNAP/'pip-freeze.txt'))
        return dict(run=f.name,parents=[],plan=PLAN,scope=a),a,SNAP/'accepted.json'
    cfg=load(f/'config.json')
    seal=CANCELED[tag]/'abandoned.json' if tag in CANCELED else f/'accepted.json'
    a=load(seal)
    if tag=='expert-smoke':
        a.update({k:float((f/'attempt-001'/k).read_text()) for k in ('start','end')})
    if tag in CANCELED:
        a.update(start=cfg['created'],end=a['time'])
    require(cfg['run']==f.name and cfg['plan']==PLAN and a['start']<=a['end'],'bad run identity')
    return cfg,a,seal


def metrics(ds):
    out=[]
    for row in csv_rows(OUT/'quality.csv'):
        if row['dataset']==ds:
            for name in ('micro_tp','fp','tp','micro_recall','recall','fpr','auroc','ap'):
                count=name in ('micro_tp','fp','tp')
                out.append(dict(task=ds,split='test',arm=row['arm'],name=name,
                                value=int(row[name]) if count else float(row[name]),
                                unit='images' if count else 'proportion',source='results/quality.csv'))
    require(len(out)==8*64,'quality metrics')
    return out


def executed_sources(tag,cfg,result,spec,release):
    """Prefer execution-time hashes. Explicitly mark the extent of earlier captures."""
    folder=directory(tag)
    detail=dict(release_sha256=release['sha256'],release_uri=uri(release['path']))
    if tag=='preflight':
        loc=SNAP
        files={'sha256.txt':hashfile(loc/'sha256.txt')}
        detail.update(scope='SDPA and E005 preflight snapshot',revision=result['code'])
    elif tag in GPU or tag in CANCELED:
        submitted=load(folder/'submitted.json')
        loc=R/'code'/submitted['stamp']
        files=spec['spec']['files']
        runtime=submitted['runtime']
        require(submitted['stamp']==spec['stamp'] and
                all(hashfile(Path(runtime['path'])/k)==h for k,h in runtime['files'].items()),
                'operational snapshot changed')
        detail.update(scope='frozen scientific sources plus separately hashed dispatch files',
                      runtime_sha256=digest(runtime['files']),runtime_uri=uri(runtime['path']))
    elif tag.startswith('expert-'):
        pilot=directory('expert-smoke')
        a=load(pilot/'accepted.json')
        loc=pilot/a['attempt']/'source'
        files=a['hashes']
        detail.update(scope='CPU expert source snapshot',expert_protocol_sha256=a['protocol'])
        if tag!='expert-smoke':
            runner=cfg['scope']['runner']
            require(hashfile(Path(release['path'])/'industrial6.py')==runner,'expert coordinator differs')
            detail.update(runner_sha256=runner)
    elif tag.startswith('analysis-') or tag=='synthesis':
        snap=cfg['scope']['snapshot']
        loc=Path(snap['path'])
        files=snap['files']
        require(digest(files)==snap['sha256'],'analysis source metadata')
        detail.update(scope='analysis and audit sources' if tag!='synthesis' else 'complete release scripts')
    else:
        name=('inputs' if tag.startswith('inputs') else tag)+'6.py'
        loc=Path(release['path'])
        files={name:result['script']}
        detail.update(scope='entry script hash at execution, matching file archived at closeout',
                      script=name,entry_sha256=result['script'])
    require(all(hashfile(loc/k)==h for k,h in files.items()),f'{tag} captured source drift')
    return loc,digest(files),detail


def record(tag,artifacts,source):
    kind,split,datasets,command=coordinates(tag)
    folder=directory(tag)
    cfg,result,seal=run_info(tag)
    parent=cfg['parents']
    r=resource_map().get(tag)
    arm_filter=load(LOCK)['spec']['external']
    inventory=artifacts[tag]
    evidence=EVIDENCE/(folder.name+'.json')
    status='incomplete' if tag in CANCELED else 'passed'
    proof=dict(tag=tag,receipt_sha256=hashfile(seal),files=inventory['files'],
               artifact_bytes=inventory['artifact_bytes'],manifest_sha256=inventory['sha256'],
               start_utc=utc(result['start']),end_utc=utc(result['end']))
    for key in ('images','images_new','forwards','extra_forwards','rows','count','cuts_sha256',
                'scores_sha256','index_sha256','thresholds','peak_allocated','peak_reserved',
                'historical_cutoffs','reason','assigned','planned'):
        val=result.get(key)
        if isinstance(val,(int,float,str)):
            proof[key]=val
    if tag=='history':
        proof.update(rows=85150,unique_images=17030,calibration_checks=140,immutable=True)
    if tag=='preflight':
        test=load(R/'control/tests.json')
        proof.update(cpu_tests=test['units'],numerical_fields=test['old_fields'],prior_runs=15,
                     prior_files=1260,plan_sha=PLAN)
    if tag.startswith('analysis-'):
        proof.update(arms=64,bootstrap=2000,seed=42,screen_passes_VisA=result['visA_passes'])
    if tag=='expert-smoke':
        proof.update(teacher_checks=2,direct_scores=2,selector_orders=3,qwen_forwards=0)
    if r:
        proof.update(attempts=int(r['attempts']),failed_attempts=int(r['failed_attempts']),
                     recovered_images=int(r['recovered_images']),jobs=int(r['jobs']))
    old_lock=tag in CANCELED or tag=='layouts'
    origin='banks-precheck' if tag=='layouts' else tag
    spec=load(CANCELED[origin]/'science.json' if old_lock else LOCK)
    models=dict(qwen=REV,external_protocol=arm_filter,external_assets_sha256=hashfile(HERE/'experts/assets.json'))
    hardware=dict(host=HOST,cpu='AMD EPYC 7742',gpus=[int(x) for x in r['physical_cards'].split('|')] if r else [],
                  mode='one process per visible UUID' if r else 'CPU')
    if r:
        hardware['device']='RTX 3090 24 GiB'
    if tag.startswith('expert-'):
        hardware['threads_per_worker']=4
    env=dict(python='3.10.18',torch='2.4.1+cu121',transformers='4.49.0',backend='SDPA',
             engine_sha256=spec['spec']['engine'],freeze_sha256=hashfile(SNAP/'pip-freeze.txt'),
             expert_freeze_sha256=hashfile(R/'expert/isolated-freeze.txt'),
             script=uri(HERE/'runtime.sh'))
    snap,workhash,capture=executed_sources(tag,cfg,result,spec,source)
    extra=dict(execution_source=capture,
               config_uri=uri(folder/'config.json') if tag!='preflight' else uri(SNAP/'preflight.json'),
               receipt_uri=uri(seal),evidence_index_uri=uri(evidence))
    if tag in GPU or old_lock or tag.startswith('analysis-') or tag=='synthesis':
        extra.update(science_stamp=spec['stamp'],science_snapshot=uri(R/'code'/spec['stamp']))
    else:
        extra.update(associated_inference_stamp=spec['stamp'])
    if tag in GPU:
        extra.update(dispatch_command=STD+shlex.join([PY,'-B','-u',str(HERE/'fleet6.py'),'watch']),
                     gpu_task_manifest=uri(folder/'jobs.json'),attempts_csv=uri(run_dir('synthesis')/'attempts.csv'),
                     coordinator_log_uri=uri(R/'pipeline'/tag))
    if tag=='expert-smoke':
        extra['accept_command']=STD+shlex.join([PY,'-B','-u',str(HERE/'industrial6.py'),'smoke'])
    if tag=='preflight':
        extra['check_commands']=[STD+shlex.join([PY,'-B','-u',str(HERE/'checks6.py'),v]) for v in ('tests','freeze')]
    return dict(experiment_id='E006',run_id=folder.name,kind=kind,status=status,
        parent_run_ids=parent,git_commit=PLAN,working_tree_hash=workhash,snapshot_uri=uri(snap),
        config_hash=hashfile(folder/'config.json') if tag!='preflight' else digest(cfg),
        command=command,model_revision=models,dataset_revision={ds:data_revision(ds) for ds in datasets},
        split=split,evaluator_revision=digest([spec['spec']['files'][x] for x in
                                    ('statistics6.py','stats_bootstrap6.py','stats_tables6.py','stage6.py')]),
        hardware=hardware,environment=env,gpu_hours=float(r['gpu_hours']) if r else 0.,
        artifact_uri=uri(folder),acceptance=proof,evidence=[evidence_ref(evidence),evidence_ref(seal)],
        metrics=metrics(datasets[0]) if tag.startswith('analysis-') else [],**extra)


def register(records,verify=False):
    """Use repository registration. Never update an existing Run in place."""
    pending={r['run_id']:r for r in records}
    stored=set()
    while pending:
        batch=[(uid,entry) for uid,entry in pending.items() if not set(entry['parent_run_ids'])&pending.keys()]
        require(batch,'cyclic run dependencies')
        for uid,entry in batch:
            raw=EVIDENCE/'records'/(uid+'.json')
            if not raw.exists() and not verify:
                put(raw,entry,pretty=True)
            require(encode(load(raw))==encode(entry),'Run source changed')
            expected=REGISTERED/(uid+'.json')
            if not expected.exists() and not verify:
                subprocess.run([TP,'-B','tools/register_run.py','--topic',TOPIC,'--experiment','E006',
                                '--record',str(raw),'--host',HOST],cwd=ROOT,check=True)
            require(encode(load(expected))==encode(entry),'Run record not identical')
            stored.add(uid)
            pending.pop(uid)
    require(stored=={x.stem for x in REGISTERED.glob('*.json')},'incomplete registered set')


def inventories(verify=False):
    files={}
    for tag in tags():
        item=manifest(tag,verify)
        print('inventory',tag,item['files'],item['artifact_bytes'],flush=True)
        files[tag]=item
    return files


def export(verify=False,prechecked=None):
    version=sources(verify=True)
    files=inventories(verify) if prechecked is None else prechecked
    records=[record(tag,files,version) for tag in tags()]
    index=[]
    for row in records:
        tag=row['acceptance']['tag']
        index.append(dict(tag=tag,run_id=row['run_id'],kind=row['kind'],status=row['status'],
                          split=row['split'],parents='|'.join(row['parent_run_ids']),
                          gpu_hours=row['gpu_hours'],config_hash=row['config_hash'],
                          **{k:row['acceptance'][k] for k in ('start_utc','end_utc','receipt_sha256',
                                                            'manifest_sha256','files','artifact_bytes')}))
    checked_csv(OUT/'run_index.csv',index,verify)
    register(records,verify)
    return files

