"""Register an immutable E003 execution snapshot and lease one verified GPU per worker."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import time
import uuid

from lt.locks import ROOT, REVISION, REAL, digest, disk, verify
from gpu_guard import devices, pair, lease, gate, supervisor, check, event

HERE = Path(os.environ['E003_EXP'])
PARENT = Path(os.environ['E001_EXP'])


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def new_id():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-gpu41-'+uuid.uuid4().hex


def git(*args, work=HERE):
    return sp.check_output(['git', *args], cwd=work, text=True)


def snapshot(out):
    src = out/'src'
    src.mkdir()
    for ext in ('*.py', '*.sh', '*.md', '*.json', 'tests/*.py', 'configs/*.json'):
        for path in HERE.glob(ext):
            dest = src/path.relative_to(HERE)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    (out/'tracked.diff').write_text(git('diff', 'HEAD', '--', '.'))
    (out/'status.txt').write_text(git('status', '--porcelain', '-uall', '--', '.'))
    write(out/'source.json', {str(p.relative_to(src)):digest(p) for p in sorted(src.rglob('*')) if p.is_file()})
    check(git('rev-parse', 'HEAD', work=PARENT).strip() == '70ba7cca95057dcd2e529e8f83dc0f9a04570046',
          'E001 revision')
    return src


def confirmation_code(source=HERE):
    """Bind selection, forward and scoring semantics separately from operational scripts."""
    modules=('confirmation','matrix','engine','routing','routing_extra','position','position_extra',
             'inference','study','r3_train','transfer_cue','endpoint_fields','quality','formal_stats',
             'diagnostics','replication','joint_factors','repeated_interactions','robustness',
             'confirmed_pairs','fixed_gate','analysis_record','candidate_ties',
             'full','design','utilization','normal_calibration','relation_repeats','cue_supervision',
             'position_audit','publish','product_stability')
    return {name+'.py': digest(source/(name+'.py')) for name in modules}


def check_confirmation(spec,source=HERE):
    jobs=spec['jobs']
    review=[j for j in jobs if j.get('split')=='dev2' or 'dev2' in j.get('splits',())]
    if not review:
        return
    check(len(review)==len(jobs),'mixed development stages in one run')
    manifest=spec['confirmation']
    index=Path(manifest['index'])
    check(index.is_absolute() and index==index.resolve() and index.name=='index.json' and
          digest(index)==manifest['sha256'],'confirmation index changed')
    doc=json.loads(index.read_bytes())
    check(doc.get('code')==confirmation_code(source),'changed confirmation code')
    check(digest(index.parent/'selection.json')==doc['selection'],'confirmation choices changed')
    for tag,entry in doc['conditions'].items():
        check(re.fullmatch('[a-z][a-z0-9_-]*',tag) and
              digest(index.parent/(tag+'.json'))==entry['sha256'],'changed dev1 threshold file')
    check(doc['conditions'],'no frozen conditions')
    for job in jobs:
        if job.get('action')=='cache':
            check(job['splits']==['dev2'],'cache across splits')
        else:
            tag=manifest['tag']
            check(job['action']=='evaluate' and job['split']=='dev2' and
                  Path(job['freeze'])==index.parent/(tag+'.json') and
                  job['freeze_hash']==doc['conditions'][tag]['sha256'],'mismatched condition lock')
            frozen=json.loads(Path(job['freeze']).read_bytes())
            arms={a['name']:a for a in frozen['arms']}
            proposed=job['arms']
            check(job['module']=='study' and all(job[k]==frozen[k] for k in ('support_seed','reorder','batch'))
                  and len(proposed)==len({a['name'] for a in proposed})>0
                  and all(arms.get(a['name'])==a for a in proposed),'changed dev2 method or condition')


def dispatch(spec_path):
    spec = json.loads(spec_path.read_bytes())
    gate()
    check_confirmation(spec)
    verify()
    disk(spec.get('reserve_gib', 8) << 30)
    jobs = spec['jobs']
    check(1 <= len(jobs) <= 8 and all(j['module'] in
          {'pilot', 'full', 'timing', 'study', 'extensions'} for j in jobs), 'worker modules')
    gpus = spec.get('gpus')
    supervisor()
    before = devices()
    if gpus is None:
        gpus = [g for g,d in before.items() if pair(g,d) and d['used'] >= 12000][:len(jobs)]
    check(len(gpus) == len(jobs) == len(set(gpus)) and all(g in range(8) for g in gpus),
          'not enough available GPUs')
    check(all(pair(g, before[g]) for g in gpus), 'eligible devices')
    run_id = spec.get('run_id') or new_id()
    check(re.fullmatch(r'[0-9]{8}T[0-9]{6}Z-gpu41-[0-9a-f]{32}', run_id), 'run_id')
    root = ROOT/'runs'/run_id
    root.mkdir(exist_ok=True)
    attempt = 1+len(list(root.glob('attempt-*')))
    out = root/f'attempt-{attempt:02d}'
    out.mkdir()
    src = snapshot(out)
    check_confirmation(spec,src)
    hashes = {name:digest(ROOT/'manifests'/name) for name in sorted(set(spec['files']))}
    cohort = dict(run_id=run_id, attempt=attempt, spec=spec, gpus=gpus, before=before,
                  start=time.time(), commit=git('rev-parse','HEAD').strip(),
                  source_sha=digest(out/'source.json'), source=str(src),
                  e001=git('rev-parse','HEAD',work=PARENT).strip(), model=REVISION, data=REAL,
                  model_lock=verify(), manifests=hashes, pip=digest(ROOT/'provenance/pip-freeze.txt'),
                  command=f'cd {HERE} && E003_OPS={os.environ["E003_OPS"]} bash with-e001.sh -u -m dispatch {spec_path}',
                  methods='Qwen2.5-VL-7B-Instruct, BF16 SDPA, 448, H16, native merger, 1 A16 + query, seed 42 unless specified')
    write(out/'config.json', cohort)
    event('registered', run=run_id, out=str(out), devices=gpus, label=spec['label'])
    configs = []
    for index, (job, g) in enumerate(zip(jobs, gpus, strict=True)):
        path = out/f'worker-{index}'
        path.mkdir()
        uid = before[g]['uuid']
        env = dict(os.environ, E003_SRC=str(src), PYTHONPATH=f'{PARENT}:{src}')
        cmd = [sys.executable, '-B', '-u', '-m', job['module'], str(path)]
        # Restrict CPU affinity to the GPU's local NUMA node.
        cores = 64*(g//4)+8*(g%4)+16
        cmd = ['taskset','-c',f'{cores}-{cores+5}',*cmd]
        write(path/'resolved.json', dict(job=job, gpu=g, uuid=uid, command=cmd, parent_config=digest(out/'config.json')))
        configs.append((g, uid, cmd, path, env))

    def launch(args):
        g, uid, cmd, path, env = args
        start = time.time()
        rc, reason = None, None
        try:
            rc = lease(g, uid, cmd, path, env)
        except Exception as exc:
            import traceback
            reason = repr(exc)
            traceback.print_exc()
        end = time.time()
        item = dict(gpu=g, rc=rc, reason=reason, start=start, end=end, wall_s=end-start,
                    accepted=rc == 0 and (path/'done.json').exists())
        write(path/'dispatch.json', item)
        return item
    with ThreadPoolExecutor(len(jobs)) as pool:
        result = list(pool.map(launch, configs))
    receipt = dict(results=result, end=time.time(), devices=devices(),
                   passed=all(j['accepted'] for j in result))
    write(out/'dispatch.json', receipt)
    event('completed', run=run_id, **receipt)
    return 0 if receipt['passed'] else 1


if __name__ == '__main__':
    sys.exit(dispatch(Path(sys.argv[1]).resolve()))
