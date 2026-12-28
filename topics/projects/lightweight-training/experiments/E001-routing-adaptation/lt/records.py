"""Check completed workers, freeze artifact receipts and register small run records locally."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shlex
import shutil
import subprocess as sp
import sys
import time

from .dispatch import ROOT, EXP, WORK, CODE, read, new, command, stamp
from .locks import digest, REAL, REVISION

RUNS = ROOT / 'runs'
REGISTER = EXP / 'results/runs'


def jobs():
    return {d:read(d/'config.json') for d in sorted(RUNS.iterdir()) if (d/'config.json').exists()}


def labels(*names, completed=True):
    by = defaultdict(list)
    for d, c in jobs().items():
        if completed and (not (d/'exit.json').exists() or read(d/'exit.json')['status'] != 'passed'):
            continue
        by[c['label']].append(d)
    for n in names:
        if len(by[n]) != 1:
            raise ValueError((n,by[n]))
    return [by[n][0] for n in names]


def freeze_evidence(d):
    index = d/'evidence.json'
    if not index.exists():
        files = {p.relative_to(d).as_posix():dict(size=p.stat().st_size, sha256=digest(p))
                 for p in sorted(d.rglob('*')) if p.is_file() and p.name != 'evidence.json'}
        new(index,files)
    return index


def registration(d, c):
    e = read(d/'exit.json')
    r = read(d/'request.json') if (d/'request.json').is_file() else {}
    result = read(d/'result.json') if (d/'result.json').is_file() else {}
    sha = digest(d/'config.json')
    assert sha == r.get('config_sha256', sha)
    src = Path(c['source_dir'])
    assert digest(src/'sha256.json') == c['source_hash']
    for p, h in c['manifests'].items():
        assert digest(p) == h
    metrics = []
    action, label = c['action'], c['label']
    if e['status'] == 'passed':
        assert result['complete']
        if action == 'eval':
            assert sum(1 for _ in (d/'pred.jsonl').open()) == result['predictions']
        if action == 'train':
            assert result['step'] == result['total_steps'] and (d/f"step-{result['step']:05d}.pt").exists()
        for key in ['trainable','mean_ce','weight_error','peak_bytes','processed','predictions','step']:
            if key in result:
                metrics.append(dict(name=key, value=result[key], task=action, split='+'.join(c['panels']),
                                    arm=label, source='result.json'))
        metrics += result.get('metrics',[])
    acceptance = {k:result[k] for k in ('complete','frozen','model_hash','stream','weights','weight_error',
                                        'teacher_calls','greedy_conflicts') if k in result}
    acceptance.update(reason=e['reason'], rc=e.get('rc'), timing=e.get('timing','process wall'))
    if action == 'smoke' and (d/'identity.json').exists():
        identity = read(d/'identity.json')
        acceptance.update({k:identity[k] for k in ('joint_exact','single_cache_exact','dense_max','cached_option_max')
                           if k in identity})
    index = freeze_evidence(d)
    evaluation = c.get('evaluator_revision') or digest(src/'lt/worker.py')
    rec = dict(experiment_id='E001', run_id=d.name, label=label, action=action, status=e['status'],
                kind={'eval':'inference','timing':'evaluation','smoke':'replay','prepare':'analysis','train':'analysis',
                      'score':'score-only'}.get(action, 'analysis'), parent_run_ids=c['parents'],
                git_commit=c['commit'], working_tree_hash=c['source_hash'], snapshot_uri=str(src),
                artifact_uri=str(d), config_hash=sha, model_revision=c['model_revision'],
                dataset_revision=c['dataset_revision'], evaluator_revision=evaluation,
                split=c['panels'], sample_uri=str(d/'config.json')+'#manifests',
                command=r.get('command','undispatched, see config.json'), environment=c['env_hash'],
                hardware=dict(host='gpu41', gpu=e.get('gpu'), uuid=r.get('state',{}).get('uuid'),
                              device=r.get('state',{}).get('name','CPU')),
                gpu_hours=e['gpu_hours'], acceptance=acceptance, metrics=metrics,
                evidence=[dict(uri=str(index), retention='key', state='available', sha256=digest(index),
                               size_bytes=index.stat().st_size)])

    if (action == 'timing' and label in ('T4', 'T5')) or c.get('request_suite'):
        # A registration is an immutable receipt. Persist identities, not the execution host's home.
        uri = 'lt://runs/' + d.name
        rec.update(artifact_uri=uri, sample_uri=uri+'/config.json#manifests',
                   snapshot_uri=uri+'/config.json#source_dir')
        rec['evidence'][0].update(uri=uri+'/evidence.json')
        if r.get('command'):
            # The worker invocation is bound to its request receipt, including the physical UUID.
            rec['command'] = (r['command'].replace(str(EXP), '"$LT_EXP"')
                              .replace(str(src), '"$SOURCE_DIR"')
                              .replace(str(d), '"$RUN_DIR"')
                              .replace(str(CODE), '"$LT_PY"'))
            rec['command_bindings'] = dict(SOURCE_DIR=rec['snapshot_uri'], RUN_DIR=uri,
                                           original=uri+'/request.json#command')
    return rec


def matches_run_uri(rec, directory):
    """Resolve new logical addresses under the current run root, or verify a legacy address."""
    return (rec['run_id'] == directory.name and directory.resolve() == (RUNS / directory.name).resolve()
            and rec['artifact_uri'] in (str(directory), 'lt://runs/' + directory.name))


def register():
    sys.path.insert(0,str(WORK/'tools'))
    from repository import repository_lock, verify_run, write_new
    REGISTER.mkdir(parents=True,exist_ok=True)
    pending = {d:c for d,c in jobs().items()
               if (d/'exit.json').exists() and not (REGISTER/(d.name+'.json')).exists()}
    while pending:
        last = len(pending)
        for d,c in list(pending.items()):
            if not all((REGISTER/(p+'.json')).exists() for p in c['parents']):
                continue
            v = registration(d,c)
            path = REGISTER/(d.name+'.json')
            with repository_lock(WORK):
                verify_run(path,v,'E001',WORK)
                if not path.exists():
                    write_new(path, json.dumps(v, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)+'\n')
                else:
                    assert read(path) == v
            print(d.name, v['label'], v['status'],flush=True)
            del pending[d]
        if len(pending) == last:
            raise ValueError(f'unresolved parents: {list(pending)}')
    command(CODE, WORK/'tools/build_index.py')
    rs = [read(f) for f in sorted(REGISTER.glob('*.json'))]
    print(len(rs),'runs, GPU hours including estimates',sum(v['gpu_hours'] for v in rs))


def score(panel, names, label, base, adapter, shot=1, fields=None, draws=2000, pairs=None, interactions=None, variant=None):
    parents = labels(*names)
    args = []
    d = RUNS/command(CODE, WORK/'tools/register_run.py','--new-id','--host','gpu41')
    src = d/'src'
    file = ROOT/'manifests'/f'{panel}.jsonl'
    predictions = []
    manifests = {str(file):digest(file)}
    for p in parents:
        c = read(p/'config.json')
        if variant=='budget_audit':
            assert c['action']=='score' and len(c['parents'])==3
            manifests.update(c['manifests'])
            continue
        if variant=='reference':
            assert c['action']=='eval' and c['slots'] in ([0],[0,0],[0,1])
            manifests.update(c['manifests'])
            continue
        assert c['action']=='eval' and c['slots'] == list(range(shot))
        if variant in ('control','order','budget','action','calpairs','conditional','swap'):
            manifests.update(c['manifests'])
            continue
        assert c['action']=='eval' and c['manifests'].get(str(file)) == digest(file)
        target = p / ('pred.jsonl' if len(c['manifests'])==1 else f'panel-{panel}.jsonl')
        assert target.is_file()
        if (p/'evidence.json').is_file():
            assert read(p/'evidence.json')[target.name]['sha256'] == digest(target)
        predictions.append(str(target))
        assert c['slots'] == list(range(shot))
    assert not interactions or pairs
    args = [CODE,'-B','-m','lt.score_compare' if pairs else 'lt.score','--manifest',str(file),'--pred',
            *predictions,'--out',str(d/'score'),
            '--shot',str(shot),
            '--bootstrap',str(draws),'--seed','20261228']
    if pairs:
        for pair in pairs:
            args.extend(['--pair',*pair])
        for interaction in interactions or []:
            args.extend(['--interaction',*interaction])
    else:
        args.extend(['--base-route',base,'--base-adapter',adapter])
    if fields:
        args.extend(['--fields',*fields])
    sources = ['score.py','score_io.py','score_compare.py','__init__.py','records.py']
    panels=[panel]
    if variant=='budget_audit':
        assert len(parents)==2 and not (pairs or fields or interactions)
        panels=['route','dev1','dev2']
        assert panel=='route' and {Path(f).stem for f in manifests}==set(panels)
        sources += ['budget_curve.py','budget_audit.py']
        args = [CODE,'-B','-m','lt.budget_audit','--runs',*[str(p) for p in parents],
                '--out',str(d/'score'),'--bootstrap',str(draws),'--seed','20261228']
    elif variant=='reference':
        assert panel in ('dev1','dev2') and not (pairs or fields or interactions) and len(parents)==8
        sources.append('reference_score.py')
        args = [CODE,'-B','-m','lt.reference_score','--dev',panel,'--runs',*[str(p) for p in parents],
                '--out',str(d/'score'),'--bootstrap',str(draws),'--seed','20261228']
    elif variant=='balanced':
        assert panel.startswith('bind_dev') and not (pairs or fields or interactions) and draws>0
        sources += ['balanced_score.py','field_order.py','control_score.py']
        args[3]='lt.balanced_score'
        args[-4:]=['--base',base,'--adapter',adapter]
    elif variant in ('budget','action'):
        assert not (pairs or fields or interactions) and len(parents)==3 and shot==1
        panels=['route','dev1','dev2']
        assert panel=='route' and {Path(f).stem for f in manifests}==set(panels)
        for p in parents:
            assert set(read(p/'config.json')['manifests'])==set(manifests)
        sources += ['budget_curve.py','locks.py','host.py','routes.py','routes_detail.py',
                    'routes_expected.py','routes_map.py','routes_map_extract.py','data.py']
        if variant=='action':
            sources.append('action_score.py')
        args = [CODE,'-B','-m','lt.budget_curve' if variant=='budget' else 'lt.action_score',
                '--runs',*[str(p) for p in parents], '--out',str(d/'score')]
    elif variant=='tune':
        assert panel in ('dev1','dev2') and not (fields or pairs or interactions) and draws>0 and shot==1
        primary=[str(p) for p in parents if read(p/'config.json')['label'].startswith('V2-dev-')]
        baseline=[str(p) for p in parents if read(p/'config.json')['label'].startswith('V1-dev-')]
        assert len(primary)==8 and len(baseline) in (0,4) and len(primary+baseline)==len(parents)
        sources += ['exposure_audit.py','tune_audit.py']
        args = [CODE,'-B','-m','lt.tune_audit','--dev',panel,'--runs',*primary,
                '--out',str(d/'score'),'--bootstrap',str(draws),'--seed','20261228']
        if baseline:
            args.extend(['--v1',*baseline])
        for name in ('warm','tune','tune_plus_1536'):
            path=ROOT/'manifests'/(name+'.jsonl')
            manifests[str(path)] = digest(path)
    elif variant=='exposure':
        assert panel in ('dev1','dev2') and not (fields or interactions) and draws>0 and shot==1
        sources.append('exposure_audit.py')
        args = [CODE,'-B','-m','lt.exposure_audit','--dev',panel,'--runs',*[str(p) for p in parents],
                '--out',str(d/'score'),'--bootstrap',str(draws),'--seed','20261228']
        for pair in pairs or []:
            args.extend(['--pair',*pair])
        for name in ('warm','a2_original_3072','a2_random_3072','a2_stratified_768','a2_stratified_3072'):
            path = ROOT/'manifests'/(name+'.jsonl')
            manifests[str(path)] = digest(path)
    elif variant=='swap':
        assert panel=='o5_dev1' and not (fields or interactions) and draws>0 and shot==1
        panels=['o5_dev1','o5_dev2','o5_dev3a']
        assert {Path(f).stem for f in manifests}=={p+suffix for p in panels for suffix in ('','_rev')}
        sources += ['control_score.py','field_order.py','swap_score.py']
        args = [CODE,'-B','-m','lt.swap_score','--root',str(ROOT/'manifests'),
                '--runs',*[str(p) for p in parents],'--out',str(d/'score'),'--shot',str(shot),
                '--bootstrap',str(draws),'--seed','20261228']
        for pair in pairs or []:
            args.extend(['--pair',*pair])
    elif variant=='conditional':
        assert panel=='dev1' and not (pairs or fields or interactions) and draws>0 and shot==1
        assert len(parents)==8
        panels=['dev1','dev2','dev3a']
        assert {Path(f).stem for f in manifests}=={p+suffix for p in panels for suffix in ('','_rev')}
        sources += ['control_score.py','field_order.py','conditional_auc.py']
        args = [CODE,'-B','-m','lt.conditional_auc','--root',str(ROOT/'manifests'),
                '--runs',*[str(p) for p in parents],'--out',str(d/'score'),'--shot',str(shot),
                '--bootstrap',str(draws),'--seed','20261228']
    elif variant=='calpairs':
        assert panel=='pair_dev' and not (pairs or fields or interactions) and draws>0 and shot==1
        assert len(parents)==16
        panels=['pair_dev','cal','cal_rev']
        sources += ['data.py','data_audit.py','data_build.py','data_controls.py','multiview.py',
                    'pair_score.py','control_score.py','pair_calibration.py','locks.py']
        args = [CODE,'-B','-m','lt.pair_calibration','--root',str(ROOT/'manifests'),
                '--runs',*[str(p) for p in parents],'--out',str(d/'score'),'--shot',str(shot),
                '--bootstrap',str(draws),'--seed','20261228','--base-adapter',adapter,'--base-route',base]
    elif variant=='pairs':
        assert panel=='pair_dev' and not (pairs or fields or interactions) and draws>0
        sources += ['data.py','data_audit.py','data_build.py','data_controls.py','multiview.py','pair_score.py','locks.py']
        args[3]='lt.pair_score'
        for p in parents:
            assert read(p/'config.json').get('pair_orders')=='both'
    elif variant:
        assert variant in ('control','order') and not (pairs or fields or interactions)
        sources.append('control_score.py')
        args = [ CODE,'-B','-m','lt.control_score','--root',str(ROOT/'manifests'),'--dev',panel,
                 '--runs',*[str(p) for p in parents],'--out',str(d/'score'),'--shot',str(shot),
                 '--bootstrap',str(draws),'--seed','20261228' ]
        if variant=='order':
            sources.append('field_order.py')
            args[3]='lt.field_order'
            del args[4:6]
            if adapter!='none' or base!='global':
                args.extend(['--base',f'{adapter}/{base}'])
    d.mkdir()
    src.mkdir()
    (src/'lt').mkdir()
    for f in sources:
        shutil.copy2(EXP/'lt'/f,src/'lt'/f)
    new(src/'sha256.json',{f.name:digest(f) for f in sorted((src/'lt').iterdir())})
    cfg = dict(label=label,action='score',panels=panels,parents=[p.name for p in parents],
               manifests=manifests, source_hash=digest(src/'sha256.json'), source_dir=str(src),
               evaluator_revision=digest(src/'sha256.json'), commit=command('git','rev-parse','HEAD'),
               model_revision=REVISION,dataset_revision=REAL,env_hash=digest(ROOT/'provenance/pip.freeze'),
               args=args)
    new(d/'config.json',cfg)
    start = time.monotonic()
    cmd = f'cd {EXP} && source ./env.sh && cd {src} && PYTHONPATH={src} '+shlex.join(args)
    new(d/'request.json',dict(at=stamp(), config_sha256=digest(d/'config.json'), command=cmd))
    status,rc = 'failed',None
    try:
        with (d/'stdout.log').open('x') as log:
            p = sp.run(args,cwd=src,env={**__import__('os').environ,'PYTHONPATH':str(src)},stdout=log,
                       stderr=sp.STDOUT,timeout=1530)
        rc = p.returncode
        if rc:
            raise ValueError((d/'stdout.log').read_text()[-700:])
        summary = read(d/'score/summary.json')
        assert all(a['greedy_conflicts']==0 for a in summary['arms'])
        for name, sha in summary['outputs'].items():
            assert digest(d/'score'/name) == sha
        new(d/'result.json', dict(complete=True, greedy_conflicts=0, processed=summary['panel']['groups'],
                                  arms=len(summary['arms'])))
        status='passed'
    finally:
        new(d/'exit.json',dict(at=stamp(),status=status,rc=rc,reason='scoring',seconds=time.monotonic()-start,
                               gpu_hours=0))
        print(label,d,flush=True)
    return d


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--score', nargs='+', metavar='LABEL')
    ap.add_argument('--panel', default='dev1')
    ap.add_argument('--name')
    ap.add_argument('--base', default='global')
    ap.add_argument('--adapter',default='none')
    ap.add_argument('--shot',type=int,default=1)
    ap.add_argument('--fields',nargs='+')
    ap.add_argument('--draws',type=int,default=2000)
    ap.add_argument('--pair',nargs=3,action='append')
    ap.add_argument('--interaction',nargs=3,action='append')
    ap.add_argument('--variant',choices=['control','pairs','order','balanced','budget','action','reference','calpairs','budget_audit','conditional','exposure','swap','tune'])
    a = ap.parse_args()
    if a.score:
        assert a.name
        # O5 validates the entire parent evidence index before reading predictions.
        if a.variant=="swap":
            if any(not (REGISTER/(d.name+".json")).is_file() for d in labels(*a.score)):
                register()
        score(a.panel,a.score,a.name,a.base,a.adapter,a.shot,a.fields,a.draws,a.pair,a.interaction,a.variant)
    register()
