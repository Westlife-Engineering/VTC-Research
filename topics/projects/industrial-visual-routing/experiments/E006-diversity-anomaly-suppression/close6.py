"""CPU closeout and read-only replay of the single E006 inference round on gpu41."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import analysis6
from common6 import (ALL, ANCHORS, DIRECT, DS, EXTERNAL, GUARD, HERE, HISTORY, H5, PLAN, R, REV, ROOT,
                     SELECTORS, SNAP, allocate, cohort, csv_rows, digest, encode, hashfile, keyset,
                     load, p, previous, put, require, run_dir, sha)
from contract6 import LOCK, QWEN_NEW, check, elected, gated
from fleet6 import CONTROL, SLOTS
from history6 import Archive, tag_for
import industrial6
import layouts6
import ledger6
import provenance6 as provenance
from stage6 import accept, load_scores, read_index, read_jobs, ready, stages
import summaries6

OUT=HERE/'results'
PY=os.environ['PY']
TP=os.environ['TP']


def history():
    old=Path((H5/'snap-path').read_text().strip())
    env=dict(os.environ,R=str(H5),SNAP=str(old),CUDA_VISIBLE_DEVICES='')
    raw=subprocess.check_output([PY,'-B',str(p.HERE/'verify_evidence.py')],cwd=ROOT,env=env)
    require(raw==(run_dir('preflight')/'previous.log').read_bytes(),'E005 raw evidence drift')
    print(raw.decode().splitlines()[-1],flush=True)
    require(subprocess.check_output([PY,'-B','-m','pip','freeze'],cwd=ROOT)==(SNAP/'pip-freeze.txt').read_bytes(),
            'current base environment differs')
    require(subprocess.check_output(['git','-C',os.environ['SRC'],'rev-parse','HEAD'])==
            (SNAP/'upstream.head').read_bytes() and
            subprocess.check_output(['git','-C',os.environ['SRC'],'diff','--binary','HEAD'])==
            (SNAP/'upstream.diff').read_bytes(),'upstream working tree changed')
    checked=Archive(validate=True)
    require(checked.audit['rows']==85150,'old arm rows')
    verified=load(R/'control/tests.json')
    require(verified['passed'] and verified['old_fields']==3759 and
            all(hashfile(Path(verified['directory'])/n)==v['sha'] for n,v in verified['logs'].items()),
            'preflight test files')
    return checked.audit


def calibration_boundaries(stamp):
    # Old precision audits use archived scores only. Every new test path needs its own calibration first.
    output=[]
    for ds in DS:
        cal=run_dir('cal-'+ds)
        a=load(cal/'accepted.json')
        h=industrial6.boundary(ds,'test')
        require(a['thresholds']==len(cohort(ds,'cal')[0])*len(ALL)
                and a['stamp']==stamp and a['dataset']==ds,'incomplete thresholds')
        starts={}
        for prefix in ('inputs-test-','expert-test-','replay-test-','test-'):
            f=run_dir(prefix+ds)
            s=load(f/'config.json')
            cutoff=s['scope'].get('cuts')
            if prefix=='expert-test-':
                require(cutoff==h and load(f/'accepted.json')['cuts']==h,'external test integrity')
            if prefix in ('replay-test-','test-'):
                gate=s['scope']['gates']
                require(gate[str(cal/'cuts.json')]==h and gate[str(cal/'accepted.json')]==hashfile(cal/'accepted.json'),
                        'Qwen test integrity')
            starts[prefix[:-1]]=s['created']
            require(cal.name in s['parents'] and a['accepted']<=s['created'],'test opened before calibration')
        output.append(dict(dataset=ds,cal_run=cal.name,cal_sha256=hashfile(cal/'accepted.json'),
             thresholds=a['thresholds'],cuts_sha256=h,content_sha256=a['calibration_sha256'],
             sealed_utc=ledger6.utc(a['accepted']),first_test_job_utc=ledger6.utc(min(starts.values())),
             seconds_before_first_test=min(starts.values())-a['accepted'],
             **{k+'_utc':ledger6.utc(v) for k,v in starts.items()}))
    return output


def population(stamp):
    audit=Archive(validate=True).audit
    rows=[]
    identities=set()
    groups=set()
    for ds,phase in [('KSDD2','dev')]+[(ds,phase) for phase in ('cal','test') for ds in DS]:
        tag=tag_for(ds,phase)
        query,x=load_scores(tag,stamp)
        ids={r['id'] for r in query}
        current={s['group_id'] for s in query}
        require(not (identities&ids or current&groups)
                and ids==set(read_index(tag,stamp)) and x.shape==(len(query),len(ALL)),
                'duplicate or missing sample groups')
        identities|=ids
        groups|=current
        old=audit['stages'][tag]
        expert=industrial6.index(ds,phase)
        require(old['inputs']==expert['keys']==keyset(query) and old['rows']==len(ids)*5
                and len(ids)==expert['count'] and ids==set(expert['records']),'unmatched arms')
        n=len(ids)
        rows.append(dict(dataset=ds,phase=phase,images=n,groups=len(current),historical=n*len(HISTORY),
             native_new=n*len(SELECTORS),expert_direct=n*len(DIRECT),expert_qwen=n*len(EXTERNAL),
             total_arms=len(ALL),total_rows=n*len(ALL),qwen_new=n*len(QWEN_NEW),query_keyset=keyset(query),
             e005_run=old['parent'],new_run=run_dir(tag).name,
             expert_run=run_dir(industrial6.tag(ds,phase)).name,smoke_queries_included=16 if phase=='dev' else 0,
             scores_sha256=hashfile(run_dir(tag)/'scores.npy')))
    expect=dict(images=17030,groups=17026,historical=85150,native_new=919620,expert_direct=34060,
                expert_qwen=51090,total_rows=1089920,qwen_new=970710)
    require(all(sum(r[k] for r in rows)==v for k,v in expect.items()),'population accounting')
    return rows


def calibration_info(stamp):
    table=[]
    for ds in DS:
        a=load(run_dir('cal-'+ds)/'accepted.json')
        t=load(run_dir('test-'+ds)/'accepted.json')
        require(t['stamp']==a['stamp']==stamp and t['start']>=a['accepted'],'premature evaluation')
        for phase in ('cal','test'):
            tag=f'replay-{phase}-{ds}'
            record=load(run_dir(tag)/'accepted.json')
            q=cohort(ds,phase)[1]
            idx=read_index(tag,stamp)
            for cat in cohort(ds,phase)[0]:
                samples=[v for v in q if v['category']==cat][:2]
                require(all(s['id'] in idx for s in samples),'bad replay order')
                table.append(dict(dataset=ds,category=cat,phase=phase,run_id=run_dir(tag).name,
                      query_sha256=keyset(samples),n=2,old_forwards=10,
                      historical_parent=previous(tag_for(ds,phase)).name,
                      first_raw_sha256=idx[samples[0]['id']]['sha'],second_raw_sha256=idx[samples[1]['id']]['sha']))
            require(record['forwards']==len(idx)*5,'replay total')
    return table


def stage_review(stamp,full):
    plan=load(R/'manifest/analysis-before-dev.json')
    snapshot=analysis6.source_snapshot(analysis6.SOURCE,verify=True)
    require(plan['stamp']==stamp and plan['snapshot']==snapshot
            and plan['pretest']<load(run_dir('dev')/'accepted.json')['accepted']
            and plan['controls']==list(analysis6.CONTROLS) and plan['anchors']==list(ANCHORS)
            and plan['analysis_ids']==list(ALL) and plan['seed']==42 and plan['reps']==2000
            and all(load(run_dir('analysis-'+ds)/'accepted.json')['snapshot']==snapshot for ds in DS),
            'postprocessing differs from pretest snapshot')
    for stage in stages():
        tag=stage[0]
        f=run_dir(tag)
        receipt=load(f/'accepted.json')
        tasks=read_jobs(tag,stamp)
        require(receipt['run']==f.name and receipt['tag']==tag and receipt['stamp']==stamp
                and set(tasks)==set(receipt['shards']) and
                receipt['job_sha256']==hashfile(f/'jobs.json'),'bad stage')
        for key,job in tasks.items():
            dest,done,actual=elected(key,stamp)
            require(actual==job and done['run']==f.name and done['keys']==job['keyset'],
                    'unverified shard')
        if full:
            accept(tag,stamp,full=True)
    before=load(run_dir('layouts')/'accepted.json')
    require(before['script']==hashfile(HERE/'layouts6.py') and before['digest']==digest(before['rows'])
            and before['end']<min(s['start'] for s in ledger6.windows()),'late change to layout groups')
    if full:
        require(before['rows']==layouts6.compute(),'layout group drift')
    for tag,root in provenance.CANCELED.items():
        previous_lock=load(root/'science.json')
        frozen=load(LOCK)
        require(load(root/'abandoned.json')['assigned']==0
                and len(list((root/'pending').glob('*.json')))==28
                and not (provenance.directory(tag)/'jobs').exists()
                and all(frozen['spec'][k]==previous_lock['spec'][k] for k in
                        ('base','industrial','anchors','grid','arm_ids','assets','revision','weights','prompt',
                         'backend','geometry','seed','budget','precision','calibration','uncertainty','kernel_sha')),
                'superseded preflight mixed with execution')
    print('All GPU stages match the elected shards',flush=True)


def verify_source(scope):
    src=provenance.sources(verify=True)
    require(scope['snapshot']==src and scope['stamp']==check(),'different implementation checkout')
    return src


def plot(verify):
    env=dict(os.environ,PYTHONPATH=str(R/'expert/isolated')+':'+os.environ['PYTHONPATH'])
    subprocess.run([PY,'-B',str(HERE/'plots6.py')]+(['--verify'] if verify else []),env=env,cwd=ROOT,check=True)


def inventory():
    exclude={'runs.jsonl','metrics.csv','acceptance.json','run_index.csv','execution.json'}
    return {str(f.relative_to(HERE)):dict(sha256=hashfile(f),bytes=f.stat().st_size)
            for f in sorted(OUT.rglob('*')) if f.is_file() and f.parent!=OUT/'runs'
            and f.name not in exclude and (f.suffix in ('.svg','.csv','.json') or f==OUT/'MATRIX.md')}


def quiescent():
    import fcntl
    require((CONTROL/'stop').exists() and (R/'monitor/control/STOP').exists()
            and not list(SLOTS.glob('*/lane.log.partial')),'active GPU scheduling')
    with (CONTROL.parent/'scheduler.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        shutdown=json.loads((CONTROL.parent/'events.jsonl').read_text().splitlines()[-1])
        require(shutdown['event']=='shutdown' and shutdown['remaining']==0,'scheduler has not drained')
    for fd in (1,2):
        path=Path('/proc/self/fd/'+str(fd)).resolve()
        require(R not in path.parents or (R/'verification') in path.parents,
                'place closeout logs in the verification directory')
    # A final sample can still be buffered in tee after the stop signal.
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid!=os.getuid():
                continue
            for fd in (proc/'fd').iterdir():
                if fd.resolve()==(R/'monitor/logs/gpus.log').resolve():
                    raise RuntimeError('wait for the sampling process to close its file')
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue


def synthesize(verify=False,rebuild=False):
    started=time.time()
    stamp=check()
    parents=['analysis-'+ds for ds in DS]+['banks','dev','history','layouts','smoke']
    require(all(ready(t) for t in parents),'analysis incomplete')
    quiescent()
    if not verify:
        folder=allocate('synthesis',[run_dir(t).name for t in parents],snapshot=provenance.sources(),
                        stamp=stamp,parents_sha256={t:hashfile(run_dir(t)/'accepted.json') for t in parents})
    else:
        folder=run_dir('synthesis')
    cfg=load(folder/'config.json')
    src=verify_source(cfg['scope'])
    require(all(hashfile(run_dir(t)/'accepted.json')==h for t,h in cfg['scope']['parents_sha256'].items()),
            'parent acceptance changed')
    OUT.mkdir(exist_ok=True)
    # Check every staged artifact before invoking any replay that can also create
    # files in a fresh run. Missing inputs must fail even if reproducible.
    prechecked=provenance.inventories(True) if verify else None
    old=history()
    stage_review(stamp,full=rebuild)
    if rebuild:
        for ds in DS:
            analysis6.run(ds,verify=True)
    analysis6.export(verify)
    summaries6.write(verify)
    if not verify or rebuild:
        ledger6.write(folder,verify)
        plot(verify)
    for name,rows in [('population',population(stamp)),('calibration_gates',calibration_boundaries(stamp)),
                      ('replays',calibration_info(stamp))]:
        analysis6.checked_csv(OUT/(name+'.csv'),rows,verify)
    patch=provenance.binary_patch(src)
    diff=folder/'implementation.patch'
    if not verify and not diff.is_file():
        diff.write_bytes(patch)
        diff.chmod(0o400)
    require(diff.read_bytes()==patch,'untracked patch differs')
    audit=inventory()
    curve_rows=len(csv_rows(OUT/'curves.csv'))
    require(curve_rows==162,'curve axis coverage')
    budget=csv_rows(OUT/'gpu_summary.csv')[0]
    output=dict(run=folder.name,stamp=stamp,previous_sha256=old['index_sha'],tables=audit,
                implementation_sha256=sha(patch),capture=src['sha256'],budget=budget,
                configs=64,scored=1089920,accepted_e005=85150,qwen_new=970710,
                registered_views=curve_rows,test_images=4891,calibration_images=11508)
    receipt=folder/'accepted.json'
    if receipt.exists():
        prior=load(receipt)
        require({k:prior[k] for k in output}==output,'synthesis drift')
    else:
        require(not verify,'missing synthesis receipt')
        put(receipt,dict(output,start=started,end=time.time()),pretty=True)
    files=provenance.export(verify,prechecked)
    spec=load(LOCK)
    publication=dict(plan_sha=PLAN,original_tree=spec['spec']['original_tree'],inference_sha256=stamp,
                     analysis_pretest_sha256=hashfile(R/'manifest/analysis-before-dev.json'),
                     analysis_capture=load(R/'manifest/analysis-before-dev.json')['snapshot']['sha256'],
                     source_sha256=src['sha256'],inference_source=provenance.uri(R/'code'/stamp),
                     implementation_patch=provenance.uri(diff),patch_sha256=sha(patch),
                     runtime='runtime.sh',base_python=PY,snapshot=provenance.uri(SNAP),
                     gpu41_root=str(R),prior_root=str(H5),available_only_on_gpu41=True,
                     original_models=REV,metadata={k:spec['spec'][k] for k in
                         ('revision','engine','arm_ids','anchors','files','backend','seed','precision','geometry',
                          'weights','external','external_precision','sampling','prompt','answer_ids','calibration',
                          'generation','selection','uncertainty','kernel_sha','budget')},
                     files=files,release_sha256=hashfile(receipt),tables=audit)
    provenance.public_json(OUT/'execution.json',publication,verify)
    print('E006 PASS',len(files),'Runs,',len(audit),'tables and figures,',
          len(ALL),'configurations,',output['scored'],'rows',time.time()-started,'s',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['synthesize','verify','rebuild','history'])
    args=ap.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    if args.action=='history':
        history()
    else:
        synthesize(args.action!='synthesize',args.action=='rebuild')

