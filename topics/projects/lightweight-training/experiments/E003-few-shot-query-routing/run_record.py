"""Generate one immutable repository record per logical GPU run, preserving all attempts."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def store(path,data):
    if path.exists():
        if read(path)!=data:
            raise ValueError(f'conflicting evidence {path}')
        return
    with path.open('x') as f:
        json.dump(data,f,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')


def iso(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat()


def archive(path):
    """Seal the input and output bytes once all workers have closed their files."""
    files={}
    for item in sorted(path.rglob('*')):
        if item.is_file() and item!=path/'evidence.json':
            files[item.relative_to(path).as_posix()]=dict(sha256=digest(item),size_bytes=item.stat().st_size)
    store(path/'evidence.json',files)
    return dict(uri=str(path/'evidence.json'),retention='key',state='available',
                sha256=digest(path/'evidence.json'),size_bytes=(path/'evidence.json').stat().st_size)


def record(root, extra_parents=()):
    items=[]
    evidence=[]
    parents=set(extra_parents)
    for attempt in sorted(root.glob('attempt-*')):
        cfg=read(attempt/'config.json')
        receipt=read(attempt/'dispatch.json')
        if cfg['run_id']!=root.name or digest(attempt/'source.json')!=cfg['source_sha']:
            raise ValueError('source integrity')
        for fn,expected in read(attempt/'source.json').items():
            if digest(attempt/'src'/fn)!=expected:
                raise ValueError('snapshot mismatch '+fn)
        spec=cfg['spec']
        for ref in re.findall(r'/runs/([0-9]{8}T[0-9]{6}Z-gpu41-[a-f0-9]{32})/',json.dumps(spec)):
            if ref!=root.name:
                parents.add(ref)
        parents.update(spec.get('parents',[]))
        for job in spec['jobs']:
            if 'freeze' in job:
                lock=Path(job['freeze'])
                if digest(lock)!=job['freeze_hash']:
                    raise ValueError('wrong dev1 selection')
                for src in read(lock)['sources']:
                    parents.add(Path(src['path']).parents[1].name)
        messages=[]
        worker_seconds=0
        for i,entry in enumerate(receipt['results']):
            worker=attempt/f'worker-{i}'
            approved=read(worker/'dispatch.json')
            if approved!=entry or entry['gpu']!=cfg['gpus'][i]:
                raise ValueError('worker dispatch evidence')
            if (worker/'done.json').exists():
                worker_seconds+=read(worker/'done.json')['wall_s']
            else:
                path=worker/'error.json'
                if path.exists():
                    error=read(path)
                    worker_seconds+=error.get('elapsed_s',0)
                    messages.append(error['type']+' '+error['message'])
                else:
                    messages.append(str(entry['reason'] or entry['rc']))
        evidence.append(archive(attempt))
        items.append(dict(index=cfg['attempt'],status='passed' if receipt['passed'] else 'failed',
                     started=iso(cfg['start']),ended=iso(receipt['end']),source=cfg['source_sha'],
                     config=digest(attempt/'config.json'),wall_s=round(receipt['end']-cfg['start'],4),
                     worker_s=round(worker_seconds,4),lease_s=round(sum(x['wall_s'] for x in receipt['results']),4),
                     failures=messages,devices=cfg['gpus']))
    final=items[-1]
    module=spec['jobs'][0]['module']
    action=spec['jobs'][0].get('action',module)
    kind={'timing':'inference','replay':'replay','cache':'inference'}.get(action,'evaluation')
    return dict(experiment_id='E003',run_id=root.name,parent_run_ids=sorted(parents),
                kind=kind,status=final['status'],label=spec['label'],hypothesis=spec.get('hypothesis'),
                artifact_uri=str(root),git_commit=cfg['commit'],working_tree_hash=cfg['source_sha'],
                snapshot_uri=cfg['source'],config_hash=final['config'],command=cfg['command'],
                model_revision=cfg['model'],dataset_revision=cfg['data'],evaluator_revision=cfg['e001'],
                hardware=dict(host='gpu41',device='NVIDIA GeForce RTX 3090 24 GiB',gpus=cfg['gpus'],
                              uuids=[cfg['before'][str(g)]['uuid'] for g in cfg['gpus']]),
                environment=dict(torch='2.4.1+cu121',transformers='4.49.0',backend='SDPA BF16',
                                 freeze_sha256=cfg['pip'],freeze=str(root.parents[1]/'provenance/pip-freeze.txt')),
                gpu_hours=round(sum(t['lease_s'] for t in items)/3600,7),
                budget_scope='Per-GPU handoff through restored occupancy, including failed attempts. Worker seconds reported separately.',
                worker_seconds=round(sum(t['worker_s'] for t in items),4),attempts=items,
                acceptance=dict(action=action,workers=len(spec['jobs']),passed=receipt['passed']),
                evidence=evidence)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run_root',type=Path)
    parser.add_argument('--parent',action='append',default=[])
    args=parser.parse_args()
    root=args.run_root.resolve()
    doc=record(root,args.parent)
    dest=root/'run-record.json'
    store(dest,doc)
    print(dest)
