"""Seal one supplemental Run on gpu41 after the analysis, audit and publication steps."""
from __future__ import annotations
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess

import pandas as pd
import torch

from signalops.closeout import patch,PREFIX
from signalops.provenance import ROOT,HERE,PLAN_SHA,sha,checked,read,write,digest,new_id,capture
from .export import DEST,GPU,CPU,STUDIES
from .released import ZERO,GRANT

BASE = Path(os.environ['E002_BASE'])
PARENT = Path(os.environ['E001_RUN'])
REPORTS = dict(extension='EXTENSION.md',frequency='FREQUENCY.md',mechanism='MECHANISM.md',
               sifting='SIFTING.md',postmap='POSTMAP.md',dispersion='DISPERSION.md',regrid='REGRID.md',
               binding='BINDING.md',**{'late-cross':'LATE-CROSS.md'})
STAGE_DIRS = dict(extension=['expansion'],frequency=['expansion','explore'],
                  mechanism=['expansion','explore','mechanism'],sifting=['expansion','explore','sifting'],
                  dispersion=['expansion','explore','dispersion'],regrid=['expansion','postmap','regrid'],
                  binding=['expansion','explore','binding'],
                  postmap=['expansion','postmap'],**{'late-cross':['expansion','postmap']})
REPORTED = dict(extension=['BEMD','LogGabor','VMD','K4Dir','K16Dir'],
                frequency=['FBandBalance','FBandFlat','FKurtosis','FPowerBandsPhase'],
                mechanism=['APlus','ATaperPlus','K16depSameFull','K16depAlignFull'],
                sifting=['BFull','BOne','TentE','BWhiteEach'],postmap=['Raw','Demean','Connect','Line'],
                binding=['Q11','IIncoherent','FPhaseChromaSum','K16ctxRingF','K16findFReadF'],
                regrid=['Raw','DctJoin','GradJoin','ShuffleJoin'],dispersion=['Q11','PhiD','PhiNegTop','RawD'])
EXTRA = {'extension':['migration'],'late-cross':['cross-weights','parent-final'],
         'dispersion':['readout-check'],'regrid':['grid-loss'],'frequency':['fusion-check']}


def snapshot(study):
    record = capture(new_id())
    target = ROOT/'source'/record['id']
    files = [HERE/f for f in ['ADDITIONAL-RUNS.md','EXPLORATION.md','HANDOFF.md','MIGRATION.md',REPORTS[study]]]
    for name in [*STAGE_DIRS[study],'additional']:
        files.extend(p for p in sorted((HERE/name).rglob('*')) if p.suffix in ('.py','.md','.sh','.cu'))
    for f in files:
        rel = f.relative_to(HERE)
        (target/rel).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,target/rel)
        record['files'][str(rel)] = sha(target/rel)
    patch(target)
    record['source'] = digest(record['files'])
    write(target/'fingerprints.json',record['files'])
    return target,record


def sessions():
    rows = []
    for start in sorted((ROOT/'logs').glob('20*/start.json')):
        path = start.parent
        cfg,end = read(start),read(path/'finish.json')
        checked(path/'plan.json',cfg['plan'])
        assert digest(read(ROOT/'source'/path.name/'fingerprints.json'))==cfg['source']['source']
        spans = {}
        for file in sorted(path.glob('gpu[0-7].json')):
            v = read(file)
            index = v['gpu']
            assert 0<=index<8 and cfg['devices'][str(index)]==v['uuid']
            if index==0:
                assert v['uuid']==ZERO and cfg['start']['utc']>=GRANT and cfg['release']==GRANT
            spans[index] = round(v['seconds'],6)
        if end['status']=='passed':
            assert not end['failures'] and spans
            if 'active' in cfg:
                assert set(cfg['active'])==set(spans)
        parallel = cfg.get('parallel',1)
        assert parallel==1 or (cfg['kind']=='quality' and parallel in (2,3))
        rows.append(dict(id=path.name,stage=cfg['stage'],kind=cfg['kind'],start=end['start'],end=end['end'],
              workers_per_gpu=parallel,
              wall_s=end['seconds'],status=end['status'],jobs=len(cfg.get('dispatched',read(path/'plan.json'))),
              planned=len(read(path/'plan.json')),source=cfg['source']['source'],
              worker_s=sum(spans.values()),device_s=spans,plan=cfg['plan'],raw=str(path),failures=len(end['failures'])))
    return rows


def collect_expected(study):
    expected = {}
    def add(f,value):
        assert expected.setdefault(f,value)==value
    for snap in (ROOT/'source').glob('*/fingerprints.json'):
        for p,h in read(snap).items():
            add(snap.parent/p,h)
    if study in GPU:
        rgb = read(ROOT/'meta/pixels.json')
        for u,row in rgb.items():
            add(ROOT/'rgb'/(u+'.npy'),row['source'])
        assert len(rgb)==len(list((ROOT/'rgb').glob('*.npy')))
    if study in CPU:
        folder = ROOT/'stages'/study
        if study=='regrid':
            for u,row in read(ROOT/'meta/anonymous-rgb.json').items():
                add(ROOT/'rgb'/(u+'.npy'),row['source'])
        provenance = read(folder/'imported.json')
        add(folder/'input-audit.json',provenance['provenance'])
        add(folder/'quality-plan.json',provenance['plan'])
        add(folder/'quality-sealed.json',read(folder/'quality-accepted.json')['seal'])
        for task,h in read(folder/'quality-sealed.json')['tasks'].items():
            add(ROOT/'tasks'/task/'sealed.json',h)
        for row in read(folder/'input-audit.json')['imported']:
            add(ROOT/'grids'/row['arm']/(row['uid']+'.npy'),row['grid'])
    if study=='late-cross':
        for name,h in read(ROOT/'stages/P3/imported.json')['imported'].items():
            add(ROOT/name,h)
        folder = ROOT/'stages/P3'
        cert = read(folder/'verified/receipt.json')
        add(folder/'cross/cross.json',cert['record'])
        assert cert['raw_files']==read(folder/'cross/cross.json')['files']
        for sub,k in [('verified','files'),('cross','raw_files')]:
            for name,h in cert[k].items():
                add(folder/sub/name,h)
    for record in (ROOT/'tasks').glob('*/accepted.json'):
        proof = read(record)
        where = record.parent/proof['attempt']
        assert proof['task']==record.parent.name
        if study in GPU:
            assert proof==read(where/'done.json')
            for file,fp in proof['files'].items():
                add(where/file,fp)
            config = read(ROOT/'logs'/proof['session']/'start.json')
            assert proof['uuid']==config['devices'][str(proof['gpu'])]
            if config.get('parallel',1)>1:
                lane = read(ROOT/'logs'/proof['session']/f"lanes-{proof['gpu']}.json")
                assert lane['gpu']==proof['gpu'] and lane['uuid']==proof['uuid']
                assert len(set(lane['quality']))==config['parallel'] and lane['pixel'] not in lane['quality']
                assert proof['pids'][0] in lane['quality'] and proof['pids'][1]==lane['pixel']
                assert proof['kind']=='quality' and proof['task'] in config['dispatched']
            if proof['gpu']==0:
                assert config['release']==GRANT and proof['uuid']==ZERO and proof['time']['start']>=GRANT
            assert digest([proof['kind'],read(where/'request.json')])==proof['task']
        else:
            assert study in CPU
            add(where/'seal.json',proof['seal'])
            add(where/'pixel.json',proof['pixel'])
            for file,fp in read(where/'seal.json')['files'].items():
                add(where/file,fp)
    if study in GPU or study in CPU:
        root = ROOT/'stages'/study
        for file,key in [('quality-accepted.json','quality'),('timer-accepted.json','timer')]:
            if key=='timer' and study in CPU:
                continue
            rec = read(root/file)
            assert rec['status']=='passed'
            add(root/(key+'-plan.json'),rec['plan'])
            for task,h in rec['tasks'].items():
                add(ROOT/'tasks'/task/'accepted.json',h)
            for f,h in rec.get('files',{}).items():
                add(root/f,h)
        for rel in ['scored/score.json','tables/metrics.json']:
            for f,h in read(root/rel)['files'].items():
                add((root/rel).parent/f,h)
    return expected


def index(study,where):
    expected = collect_expected(study)
    checked(ROOT/'meta/anonymous.key',read(ROOT/'meta/inputs.json')['key_sha256'])
    roots = ['meta','build','source','rgb','grids','private','tasks','stages','audits','cross-cache','logs']
    files = sorted(p for parent in roots for p in (ROOT/parent).rglob('*')
                   if p.is_file() and p.name!='anonymous.key' and not p.name.startswith('closeout-'))
    assert set(expected)<=set(files)
    def item(path):
        assert not path.is_symlink()
        before = path.stat()
        value = sha(path)
        after = path.stat()
        assert before.st_mtime_ns==after.st_mtime_ns and before.st_size==after.st_size
        if path in expected:
            assert value==expected[path],path
        return before.st_size,f"{value}  {path.relative_to(ROOT).as_posix()}\n"
    size = 0
    with where.open('x',encoding='utf-8') as dst,ThreadPoolExecutor(max_workers=4) as pool:
        for n,line in pool.map(item,files):
            dst.write(line)
            size += n
    return dict(files=len(files),bytes=size,predeclared=len(expected),sha256=sha(where),uri=str(where))


def metrics(study,evidence):
    source = PREFIX+'/results/'+study+'/'
    if study=='late-cross':
        return [dict(name=name,task='signal-model join',split='P3',arm='all',unit='pairs',
                     value=evidence['counts'][name],source=source+'evidence.json')
                for name in ('joint_success','spatial_pairs','region_pairs')]
    table = pd.read_csv(DEST/study/'main.csv')
    out = []
    for m in REPORTED[study]:
        selected = table[table.method==m]
        assert set(selected.arm)==set('LMHN') and len(selected)==4
        for r in selected.itertuples():
            gate = study=='dispersion'
            out.append(dict(name='gated_tiny_region_half_coverage' if gate else 'tiny_region_half_coverage',
                    task='calibrated opening at nominal 10%' if gate else 'fixed two windows at nominal 10%',
                    split='development subset' if study in ('extension',*CPU) else 'full development',
                    arm=r.arm+'/'+m,unit='fraction',value=r.gated_coverage if gate else r.coverage,source=source+'main.csv'))
    return out


def parents_for(study,evidence):
    assert ROOT.parent==BASE.parent and ROOT!=BASE
    if study=='late-cross':
        primary = evidence['e002_base']
        assert primary==read(ROOT/'stages/P3/imported.json')['base']==BASE.name
        return [primary]
    lock = read(ROOT/'stages'/study/'lock.json')
    p = lock['protocol']
    assert lock['hash']==evidence['protocol']==digest(p)
    if study=='extension':
        primary = p['parent']
        assert primary==read(ROOT/'meta/audit.json')['base']==BASE.name
        return [primary]
    prior = Path(os.environ['E002_PREV'])
    assert prior.parent==ROOT.parent and len({prior,ROOT,BASE})==3
    x = read(prior/'stages/extension/lock.json')
    assert x['hash']==digest(x['protocol']) and x['protocol']['parent']==BASE.name
    if study in CPU:
        primary,extra = p['base'],p['selection']
        checked(prior/'meta/audit.json',p['selection_audit'])
        assert p['parent']==PARENT.name
    else:
        prep = read(ROOT/'meta/prepared.json')
        primary,extra = prep['parent'],prep['bank_run']
        expected = p['roster' if study in ('mechanism','binding') else 'inputs']
        for k in ('decoded','scope','inputs'):
            assert prep[k]==expected[k]
        assert x['hash']==p['parent' if study=='sifting' else 'shared']
        if study=='frequency':
            assert primary==p['historical']['run']
        elif study in ('mechanism','binding'):
            assert (primary,extra)==(p['parent'],p['reference_run'])
        else:
            assert study in ('sifting','dispersion') and (primary,extra)==(p['base'],p['development'])
    assert (primary,extra)==(BASE.name,prior.name)
    if study=='binding':
        series = ROOT.parent/p['prior']/'stages/frequency'
        for name,h in p['evidence'].items():
            checked(series/name,h)
        checked(DEST/'fusion-check/evidence.json',p['fusion'])
        return [primary,extra,p['prior']]
    return [primary,extra]


def verify_supplements(study,evidence):
    records = {}
    files = []
    for name in EXTRA.get(study,[]):
        folder = DEST/name
        path = folder/'evidence.json'
        obj = read(path)
        assert obj['run']==ROOT.name
        for f,h in obj.get('code',{}).items():
            checked(HERE/f,h)
        if 'source' in obj:
            file = {'parent-final':'finalparent','cross-weights':'weights','migration':'capacity'}[name]
            checked(HERE/'additional'/(file+'.py'),obj['source'])
        for f,h in obj.get('receipts',{}).items():
            checked(ROOT/f,h)
        for f,h in obj['published'].items():
            checked(folder/f,h)
        if name=='migration':
            assert obj['host']=='gpu41' and not obj['gpu39_execution']
            for f,h in obj['compiler'].items():
                checked(ROOT/f,h)
        else:
            match, = [r for r in ROOT.glob('audits/*/*/receipt.json') if read(r).get('export')==sha(path)]
            records[str(match.relative_to(ROOT))] = sha(match)
        files.append(str(path.relative_to(HERE)))
    if study!='late-cross':
        support, = ROOT.glob('audits/support/*/receipt.json')
        rec = read(support)
        assert rec['status']=='passed' and rec['study']==study and rec['protocol']==evidence['protocol']
        assert rec['draws']==2000 and rec['max_error']<2e-12
        assert rec['pair_rows']==len(pd.read_csv(DEST/study/'tables/paired.csv.gz'))
        checked(ROOT/'stages'/study/'tables/metrics.json',rec['table'])
        checked(ROOT/'stages'/study/'scored/score.json',rec['input'])
        checked(support.parent/'counts.csv',rec['counts'])
        checked(HERE/'additional/resample.py',rec['source'])
        records[str(support.relative_to(ROOT))] = sha(support)
        viewer = read(DEST/'frequency-view.json')
        assert viewer['development_only'] and viewer['studies']==8
        checked(DEST/study/'evidence.json',viewer['sources'][study])
        checked(HERE/'additional/visual.py',viewer['script'])
        checked(HERE/'additional/decomposition.py',viewer['chart_script'])
        for f,h in viewer['outputs'].items():
            checked(DEST/f,h)
        files.append('results/frequency-view.json')
    return files,records


def register(study):
    checked(HERE/'PLAN.md',PLAN_SHA)
    commit = (ROOT/'meta/git-head').read_text().strip()
    assert commit==subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip()
    assert Path(subprocess.check_output(['git','rev-parse','--show-toplevel'],cwd=HERE,text=True).strip())/PREFIX==HERE
    target = DEST/study
    evidence = read(target/'evidence.json')
    assert evidence['study']==study and evidence['run']==ROOT.name and evidence['plan']==PLAN_SHA
    for name,h in evidence['published'].items():
        checked(target/name,h)
    for name,h in evidence['receipts'].items():
        checked(ROOT/name,h)
    checked(ROOT/'meta/pip.freeze',evidence['environment'])
    parents = parents_for(study,evidence)
    extra_files,extra_receipts = verify_supplements(study,evidence)
    code,record = snapshot(study)
    archive = ROOT/'archive'/record['id']
    archive.mkdir(parents=True)
    attempts = sessions()
    if study in GPU:
        assert {'pilot','quality','timer'}<={a['kind'] for a in attempts if a['status']=='passed'}
    else:
        assert not attempts
    events = {}
    for session in attempts:
        found = read(Path(session['raw'])/'start.json')['devices']
        for index_ in session['device_s']:
            assert events.setdefault(str(index_),found[str(index_)])==found[str(index_)]
    file_index = index(study,archive/'SHA256SUMS')
    config = read(ROOT/'meta/inputs.json')
    assert config['parent_uri']==str(PARENT)
    sources = ['PLAN.md','ADDITIONAL-RUNS.md','EXPLORATION.md','HANDOFF.md','MIGRATION.md',*extra_files,REPORTS[study],'results/'+study+'/evidence.json',
               'results/'+study+('/spatial.csv' if study=='late-cross' else '/main.csv')]
    if study in ('frequency','mechanism','sifting','dispersion','regrid','binding'):
        sources.append(('explore' if study=='frequency' else study)+'/PLAN.md')
    cmds = [str(f.relative_to(ROOT)) for f in sorted((ROOT/'logs').glob('*.command')) if not f.name.startswith('closeout-')]
    errors = [str(f.relative_to(ROOT)) for f in sorted((ROOT/'logs').glob('*.exit'))
              if not f.name.startswith('closeout-') and f.read_text().strip()!='0'
              and not f.with_suffix('.retired').exists()]
    retired = [str(f.relative_to(ROOT)) for f in sorted((ROOT/'logs').glob('*.retired'))]
    failures = [str(f.relative_to(ROOT)) for f in (ROOT/'tasks').glob('*/*/failed.json')]
    start = datetime.strptime(ROOT.name.split('-')[0],'%Y%m%dT%H%M%SZ').replace(tzinfo=timezone.utc)
    finish = datetime.now(timezone.utc)
    m = 'RGB only, no checkpoint' if study in GPU else 'E001 archived block-16 scores, no model invocation'
    status = dict(status='passed',experiment_id='E002',run_id=ROOT.name,study=study,
            kind='evaluation' if study in GPU else 'analysis',parent_run_ids=parents,
            artifact_uri=str(ROOT),git_commit=commit,config_hash=evidence['protocol'],
            working_tree_hash=record['source'],snapshot_uri=str(code),
            source_records=[PREFIX+'/'+f for f in sources],
            authored_source_sha256={PREFIX+'/'+f:sha(HERE/f) for f in sources},
            command=dict(cwd=str(HERE),E002_RUN=str(ROOT),E001_RUN=str(PARENT),E002_BASE=str(BASE),
                         E002_PREV=os.environ.get('E002_PREV'),scripts=cmds,instructions=PREFIX+'/ADDITIONAL-RUNS.md',
                         publish='./run.sh python -m additional.export '+study),
            model_revision=m,external_dependencies=dict(E001_run=PARENT.name,E001_config=config['parent_cfg'],
               E001_source=read(PARENT/'run.json')['working_tree_hash'],E001_evaluator=read(PARENT/'run.json')['evaluator_revision']),
            dataset_revision=dict(manifest=config['manifest'],source_audit=config['dataset']['source_audit_sha256'],
               real='6713deac4c5fb286c2139b2d674258a25af5ddde',split='P3 frozen' if study=='late-cross' else 'development only',
               roster=str(ROOT/'meta/inputs.json')),
            evaluator_revision={k:h for k,h in record['files'].items() if k in
              ('signalops/windows.py','signalops/pixels.py','signalops/score.py','signalops/audit.py','additional/fullscore.py',
               'signalops/statistics.py','signalops/cross.py','expansion/tables.py','additional/audit.py',
               'expansion/interpret.py','additional/export.py','postmap/late.py','postmap/runner.py')},
            hardware=dict(host='gpu41',cpu='AMD EPYC 7742 x2',cards='RTX 3090 24 GiB' if events else 'CPU only',
               gpu_uuid=events,driver='620.70.06'),
            environment=dict(python=platform.python_version(),torch=torch.__version__,precision='FP32',batch=1,
                 pip_freeze=evidence['environment'],pip_uri=str(ROOT/'meta/pip.freeze'),cpu_threads=1,
                 tf32=False,cufft_cache=128 if study in GPU else None),
            gpu_hours=round(sum(s['worker_s'] for s in attempts)/3600,8),
            gpu_accounting='Per-device worker wall time, including pilot, startup and repeated attempts. Excludes holders, queued shell waits and E001.',
            start_utc=start.isoformat(),closed_utc=finish.isoformat(),elapsed_s=round((finish-start).total_seconds(),3),
            attempts=attempts,failed_commands=errors,retired_waiters=retired,failed_task_receipts=failures,
            acceptance=dict(run_index=file_index,curated=sha(target/'evidence.json'),counts=evidence['counts'],
                            accepted_jobs=len(list((ROOT/'tasks').glob('*/accepted.json'))),
                            failed_attempts=len(failures),receipts={**evidence['receipts'],**extra_receipts}),
            metrics=metrics(study,evidence),
            evidence=[dict(uri=file_index['uri'],retention='key',state='available',sha256=file_index['sha256'],
                      size_bytes=(archive/'SHA256SUMS').stat().st_size),
                      dict(uri=str(ROOT/'stages'),retention='key',state='available'),
                      dict(uri=str(code),retention='key',state='available')])
    write(archive/'register.json',status)
    print('registered source',archive/'register.json',status['gpu_hours'],'GPU h',file_index)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('study',choices=STUDIES)
    register(parser.parse_args().study)
