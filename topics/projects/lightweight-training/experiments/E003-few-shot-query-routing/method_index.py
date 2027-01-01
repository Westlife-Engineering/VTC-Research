"""Export the frozen E003 main condition and its training paths without loading predictions."""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEST = HERE / 'results' / 'confirmation' / 'methods'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verified(path, digest):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, f'changed evidence {path}')
    return data


@lru_cache(maxsize=None)
def evidence(attempt):
    run = attempt.parent
    doc = json.loads((HERE / 'results' / 'runs' / (run.name + '.json')).read_bytes())
    index = int(attempt.name.removeprefix('attempt-'))
    item, = [(a, x) for a, x in zip(doc['attempts'], doc['evidence'], strict=True) if a['index'] == index]
    a, x = item
    files = json.loads(verified(attempt / 'evidence.json', x['sha256']))
    cfg = json.loads(verified(attempt / 'config.json', a['config']))
    require(cfg['run_id'] == run.name and doc['acceptance']['passed'], 'unregistered training run')
    return files, cfg['spec']['jobs']


def collect_checkpoint(entry, runs, *, router=False):
    path = Path(entry['path'])
    branch = path.parent
    worker = branch.parents[1] if router else branch.parent
    attempt = worker.parent
    require(attempt.parent.parent == runs and path.resolve() == path, 'non-local training checkpoint')
    files, jobs = evidence(attempt)
    expected = files[path.relative_to(attempt).as_posix()]['sha256']
    require(expected == entry['sha256'], 'checkpoint reference drift')
    verified(path, expected)
    job = jobs[int(worker.name.removeprefix('worker-'))]
    if router:
        require(branch.parent.name == 'r3' and branch.name == entry['mode'] and entry['step'] == 192,
                'wrong routing head')
        settings = dict(type='r3', seed=entry['seed'], mode=entry['mode'], which='AB')
        name = 'r3-' + entry['mode']
    else:
        name = branch.name
        settings, = [r for r in job['runs'] if r['name'] == name]
        meta = branch / 'fit.json'
        fit = json.loads(verified(meta, files[meta.relative_to(attempt).as_posix()]['sha256']))
        last = fit['checkpoints'][-1]
        require(all(last[k] == entry[k] for k in ('sha256','step','weights')) and
                fit['steps'] == entry['step'], 'not the last training step')
    parent = Path(settings['parent']).name if settings.get('parent') else ''
    info = {k:settings.get(k, '') for k in
            ('type','seed','k','mode','which','position','head','input_mode','cue_supervision')}
    return dict(branch=name, **info, steps=entry['step'], parent=parent,
                parent_sha256=settings.get('parent_sha256',''), run=attempt.parent.name,
                checkpoint=path.relative_to(attempt.parent).as_posix(), sha256=expected,
                tensor_sha256=entry['weights'])


def recipes(items, resolve):
    rows = []
    for a in items:
        model = a['model']
        head, details, router = '', '', ''
        if model.get('native'):
            adapter = 'T0'
        else:
            primary = resolve(model['weights'])
            adapter = resolve(model['adapter_from']) if 'adapter_from' in model else primary
            if model.get('head'):
                head = primary
            if 'details' in model:
                details = resolve(model['details']['weights'])
        if 'router_head' in a:
            router = resolve(a['router_head'], router=True)
        c = a.get('controls', {})
        require(set(c) <= {'output_mode'}, 'unreported output intervention')
        rows.append(dict(arm=a['name'], k=a['k'], mode=a['mode'], which=a['which'],
                         weight_override=a.get('weight',''), position=a.get('position','p0'),
                         head=model.get('head',''), input_mode=model.get('input_mode',''),
                         output_mode=c.get('output_mode',''), adapter=adapter, detail_override=details,
                         head_source=head, router_source=router))
    require(len({r['arm'] for r in rows}) == len(rows), 'duplicate main arm')
    return rows


def encode(table):
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(table[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(table)
    return buf.getvalue().encode()


def build(lock):
    lock = lock.resolve()
    evidence.cache_clear()
    index = (HERE/'records'/'dev2-index.json').read_bytes()
    digest = sha256(index).hexdigest()
    doc = json.loads(verified(lock/'index.json', digest))
    plan = json.loads(verified(lock/'selection.json', doc['selection']))
    require(plan == json.loads((HERE/'configs'/'dev2-selection.json').read_bytes()), 'selection drift')
    main, = [c for c in plan['conditions'] if c['tag']=='main']
    frozen = json.loads(verified(lock/'main.json', doc['conditions']['main']['sha256']))
    require(main['arms'] == [a['name'] for a in frozen['arms']] and main['model_seed']==42,
            'main condition drift')
    inventory = {}
    cache = {}

    def resolve(entry, *, router=False):
        key = (router, entry['path'])
        if key in cache:
            old, name = cache[key]
            require(entry == old, 'inconsistent checkpoint metadata')
            return name
        info = collect_checkpoint(entry, lock.parents[1]/'runs', router=router)
        name = info['branch']
        require(name not in inventory and info['seed']==42, 'ambiguous training path')
        inventory[name] = info
        cache[key] = entry, name
        return name

    arms = recipes(frozen['arms'], resolve)
    for v in inventory.values():
        if v['parent']:
            require(inventory[v['parent']]['sha256'] == v['parent_sha256'], 'training lineage drift')
    tables = {'recipes.csv':encode(arms), 'branches.csv':encode([inventory[n] for n in sorted(inventory)])}
    stamp = dict(condition='main', model_seed=42, lock_sha256=digest, arms=len(arms),
                 checkpoints=len(inventory), code=sha256(Path(__file__).read_bytes()).hexdigest(),
                 outputs={f:sha256(data).hexdigest() for f,data in tables.items()})
    tables['source.json'] = (json.dumps(stamp, indent=2, sort_keys=True)+'\n').encode()
    return tables


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('lock', type=Path)
    cli.add_argument('--check', action='store_true')
    args = cli.parse_args()
    files = build(args.lock)
    if not args.check:
        DEST.mkdir(parents=True, exist_ok=False)
    for key, data in files.items():
        if args.check:
            require((DEST/key).read_bytes() == data, 'refresh '+key)
        else:
            (DEST/key).write_bytes(data)
    print(DEST, len(files['recipes.csv'].splitlines())-1, 'arms', len(files['branches.csv'].splitlines())-1, 'checkpoints')
