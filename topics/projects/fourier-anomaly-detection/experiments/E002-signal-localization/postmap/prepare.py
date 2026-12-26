"""Append-only late E001 join. P3 and development have separate imports and receipts."""
from __future__ import annotations
import argparse
from pathlib import Path
import os
import shutil
import sys

import numpy as np
from fad.geometry import geometry
from signalops import cross
from signalops.provenance import (ROOT,HERE,ARMS,PLAN_SHA,read,sha,write,elapsed,t0,checked,
                                  digest,new_id,stamp)
from signalops.prepare import PARENT,manifest,CODE
from expansion.prepare import BASE,cohort
from expansion.runner import snapshot as shared_snapshot
from .operators import SPECS

PREV = Path(os.environ['E002_PREV'])
STUDY = ROOT/'stages/postmap'
LOCK = STUDY/'lock.json'
BASE_ARCHIVE = 'archive/20261225T184919Z-gpu41-0038313ad6894e5c8fb0f7a52a6a6dae/SHA256SUMS'
ANCHOR = 'ca504cbdf06b6243d40b8885a0d30d07e51de640e3fcd55788e5199f500ed650'
AUDIT = 'e3f02eda357755d7989d3b15fac18c1b68a9c2aa36193c35aa0202eb35ecaf9c'
POOL = '278b4fde7e2e4b79d9341c2f55115758770614580fb8afc0e1ea4075dd370dd3'
ENVIRONMENT = 'f6e5a21449900e55e4971ad066c62942b42a287b263d1635120c2080822f4038'
PAIRS = [(m,k) for m,s in SPECS.items() for k in s['controls']]


def snapshot(label):
    record = shared_snapshot(label)
    target = ROOT/'source'/label
    for src in sorted((HERE/'postmap').rglob('*')):
        if src.suffix in ('.py','.md'):
            rel = src.relative_to(HERE)
            (target/rel).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,target/rel)
            record['files'][str(rel)] = sha(target/rel)
    record['source'] = digest(record['files'])
    write(target/'fingerprints.json',record['files'])
    return record


def archive():
    path = checked(BASE/BASE_ARCHIVE,ANCHOR)
    items = [row.split('  ',1) for row in path.read_text().splitlines()]
    mapping = {p:s for s,p in items}
    assert len(mapping)==len(items) and all(len(s)==64 for s in mapping.values())
    return mapping


def copy_verified(src,dest,expected):
    checked(src,expected)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        with src.open('rb') as source,dest.open('xb') as target:
            shutil.copyfileobj(source,target)
        dest.chmod(0o600)
    assert src.resolve()!=dest.resolve() and not dest.samefile(src)
    checked(dest,expected)


def purpose(root,confirmation,create=False):
    """One directory per role. Refuse using a development run for a confirmation readout."""
    roles = ('postmap-dev','frozen-p3-cross')
    name = roles[int(confirmation)]
    prohibited = (('meta/dev-pixels.json','meta/dev-verified.json','stages/postmap','meta/pool.json')
                  if confirmation else ('meta/confirm-pixels.json','meta/confirm-verified.json','stages/P3'))
    prohibited += ('stages/frequency','stages/extension','meta/prepared.json')
    if any((root/f).exists() for f in prohibited):
        raise ValueError(f'conflicting input pools for {name}')
    path = root/'meta/purpose'
    if create and not path.exists():
        with path.open('x') as f:
            print(name,file=f)
    if not path.exists() or path.read_text().strip()!=name:
        raise ValueError(f'run role does not match {name}')


def install(confirmation=False):
    assert len({p.resolve() for p in (ROOT,PREV,BASE,PARENT)})==4
    purpose(ROOT,confirmation,create=True)
    checks = archive()
    files = ['meta/inputs.json']
    if confirmation:
        assert (PARENT/'P3/accepted.json').is_file()
        files += ['meta/confirm-pixels.json','meta/confirm-verified.json',
                  'stages/P2b/freeze.json','stages/P2b/candidate-lock.json','stages/P2b/accepted.json',
                  'stages/P3/accepted.json','stages/P3/scored/score.json',
                  'stages/P3/scored/images.pkl','stages/P3/scored/regions.pkl']
    else:
        files += ['meta/dev-pixels.json','meta/dev-verified.json']
    for name in files:
        copy_verified(BASE/name,ROOT/name,checks[name])
    config = read(ROOT/'meta/inputs.json')
    # The private key is excluded from public and execution file lists by design.
    copy_verified(BASE/'meta/anonymous.key',ROOT/'meta/anonymous.key',config['key_sha256'])
    ids,cfg = manifest()
    assert digest(cfg)==digest(config)
    provenance = {key:checks[key] for key in files}
    if confirmation:
        original = read(ROOT/'stages/P3/accepted.json')
        assert original['stage']=='P3' and original['status']=='passed'
        cross.e002_gate('P3',ROOT/'stages/P3/scored')
    else:
        audit = read(checked(PREV/'meta/audit.json',AUDIT))
        scope = read(checked(PREV/'meta/pool.json',POOL))
        assert digest(scope)==audit['pool'] and audit['base']==BASE.name
        assert set(scope)==set(cfg['stages']['P2b'])
        for c,v in scope.items():
            spec = cfg['stages']['P2b'][c]
            q,t,g = cohort(ids,spec['queries'])
            assert (q,t,g)==(v['queries'],v['timed'],v['groups'])
            assert all(spec[n]==v[n] for n in ('db','width','height','cal'))
        assert sum(len(v['queries']) for v in scope.values())==348
        assert sum(len(v['cal']) for v in scope.values())==234
        copy_verified(PREV/'meta/pool.json',ROOT/'meta/pool.json',POOL)
        provenance.update(pool=POOL,selection=AUDIT)
    return provenance


def protocol():
    checked(HERE/'PLAN.md',PLAN_SHA)
    checked(ROOT/'meta/pip.freeze',ENVIRONMENT)
    for key,expected in CODE.items():
        local = checked(PARENT/'source/fad'/f'{key}.py',expected)
        assert Path(sys.modules['fad.'+key].__file__).resolve()==local.resolve()
    paths = ['postmap/'+f for f in ('prepare.py','blind.py','operators.py','OPERATORS.md','runner.py')]
    paths += ['run.sh','expansion/prepare.py','expansion/score.py','expansion/tables.py']
    paths += [str(p.relative_to(HERE)) for p in sorted((HERE/'signalops').glob('*.py'))]
    return dict(plan=PLAN_SHA,version=1,split='P2b-dev',input='archived E001 grid, single M reference',
                arms=ARMS,readout='{arm}.M.ref.16',support='first 8 normal and 8 tiny groups per class',
                base=BASE.name,selection=PREV.name,archive=ANCHOR,scope=POOL,selection_audit=AUDIT,
                parent=PARENT.name,parent_sources=CODE,env=ENVIRONMENT,source={p:sha(HERE/p) for p in paths},
                methods=SPECS,order=list(SPECS),pairs=PAIRS,backend='FP32 CPU one thread per packet',
                areas=[10,5,20],hot=[1,100],gate=[1,1000],threshold='ceil(.95*(n+1)),strict >',
                seed=42,bootstrap=2000,cost='all transforms plus rank diagnostics only, no E001 cost claim')


def verify():
    purpose(ROOT,False)
    lock = read(LOCK)
    assert lock['hash']==digest(lock['protocol'])==digest(protocol())
    checked(lock['tests'],lock['test_sha'])
    hashes = archive()
    for key in ('meta/inputs.json','meta/dev-pixels.json','meta/dev-verified.json'):
        assert lock['imported'][key]==hashes[key]
        checked(ROOT/key,hashes[key])
    checked(ROOT/'meta/pool.json',POOL)
    checked(ROOT/'meta/anonymous.key',read(ROOT/'meta/inputs.json')['key_sha256'])
    return lock['hash']


def lock(tests):
    assert not LOCK.exists() and ' passed' in tests.read_text() and 'failed' not in tests.read_text()
    staged = install()
    p = protocol()
    record = dict(hash=digest(p),at=stamp(),protocol=p,imported=staged,source=snapshot(new_id()),
                  tests=str(tests),test_sha=sha(tests),cmd=sys.argv)
    write(LOCK,record)
    print('locked',verify())


def development_tables():
    parent,matrix,ids,stage,pixels,versions = cross.parent_context('P2b',read(ROOT/'meta/inputs.json'))
    accepted = {s:cross.accepted_parent(parent,s,versions) for s in ('P2a','P2b')}
    assert all(accepted.values())
    previous = read(checked(BASE/'stages/P2b/cross-late/cross.json',
                          archive()['stages/P2b/cross-late/cross.json']))
    assert previous['status']=='passed'
    for k,s in (('trace','P2b'),('replay_trace','P2a')):
        assert accepted[s][3]==previous['parent'][k]
    manifest_by_id = {r['id']:r for r in ids.values()}
    audit = []
    tables,failures = cross.collect_rows('P2b',matrix,accepted['P2b'],manifest_by_id,audit)
    early,_ = cross.collect_rows('P2a',matrix,accepted['P2a'],manifest_by_id,audit)
    prior = cross.replay_sources(early,tables,audit)
    for cat,spec in matrix['stages']['P2a'].items():
        for i in spec['queries']+spec['cal']:
            for arm,cases in cross.planned_cases(spec).items():
                for case in cases:
                    key = f'{arm}.{case["reference"]}.{case["role"]}.16'
                    prior.setdefault((cat,(i,arm),key),None)
    support = read(checked(ROOT/'meta/pool.json',POOL))
    for cat,v in support.items():
        assert set(v['queries'])<=set(stage[cat]['queries']) and v['cal']==stage[cat]['cal']
        for role,items in [('cal',v['cal']),('dev',v['queries']),('ref',[stage[cat]['refs']['ref']])]:
            for u in items:
                r = ids[u]
                assert r['role']==role and r['category']==cat and r['dataset']==v['db']
                assert (r['width'],r['height'])==(v['width'],v['height'])
                cross.bind_identity(u,r,pixels[u],matrix['shapes'],ARMS)
    trace = dict(sources={s:p[3] for s,p in accepted.items()},versions=versions,
                 original_cross=sha(BASE/'stages/P2b/cross-late/cross.json'))
    return stage,ids,support,tables,failures,prior,audit,trace


def extract():
    start = t0()
    h = verify()
    assert not (STUDY/'imported.json').exists()
    source = snapshot(new_id())
    stage,ids,support,tables,failures,prior,audit,trace = development_tables()
    imported,unavailable,jobs = [],[],[]
    for c,s in support.items():
        native = [s['width'],s['height']]
        for a in ARMS:
            meta = geometry(*native,a)
            key = f'{a}.M.ref.16'
            ref = stage[c]['refs']['ref']
            req = dict(protocol=h,op='Raw',arm=a,methods=list(SPECS),native=native,
                       size=list(meta.grid_shape(14)[::-1]),reference=[dict(uid=ref)],support=[],queries=[])
            folder = ROOT/'grids'/a
            folder.mkdir(parents=True,exist_ok=True)
            for field,items in [('support',s['cal']),('queries',s['queries'])]:
                for u in items:
                    i = ids[u]['id']
                    item = cross.get_prediction(c,tables[c],prior,i,a,key)
                    info = dict(category=c,arm=a,uid=u,role=field,reference=ref,readout=key)
                    if item is None or item['heatmap']!='available':
                        reason = failures[c].get((i,a),'no_readout_or_replay') if item is None else item['heatmap']
                        unavailable.append(dict(**info,reason=reason))
                        continue
                    try:
                        path = checked(item['path'],item['sha256'])
                        with np.load(path,allow_pickle=False) as f:
                            grid = f[key]
                        cross.grid_measures(grid,meta,*item['scores'][key])
                    except (KeyError,ValueError,FileNotFoundError) as exc:
                        unavailable.append(dict(**info,reason=str(exc)))
                        continue
                    dest = folder/(u+'.npy')
                    if dest.exists():
                        assert np.array_equal(grid,np.load(dest,allow_pickle=False))
                    else:
                        with dest.open('xb') as target:
                            np.save(target,grid,allow_pickle=False)
                    fp = sha(dest)
                    req[field].append(dict(uid=u,effective=fp))
                    imported.append(dict(**info,file=str(path),sha256=item['sha256'],from_stage=item['from_stage'],
                          replay=item.get('replay_sha256'),attempt=item['attempt'],scores=item['scores'][key],grid=fp))
            jobs.append(dict(kind='quality',task=digest(['postmap',req]),cat=c,op='Raw',arm=a,
                             methods=req['methods'],request=req))
        print('verified',c,len(imported),len(unavailable),flush=True)
    write(STUDY/'input-audit.json',dict(imported=imported,missing=unavailable,issues=audit,**trace))
    if unavailable:
        raise RuntimeError('Missing or conflicting maps recorded. Never substitute scores, images or other arms.')
    assert len(imported)==(348+234)*4 and len({(r['uid'],r['arm']) for r in imported})==len(imported)
    assert len(jobs)==len({j['task'] for j in jobs})==28
    write(STUDY/'quality-plan.json',jobs)
    receipt = dict(protocol=h,source=source,plan=sha(STUDY/'quality-plan.json'),n=len(imported),
                   provenance=sha(STUDY/'input-audit.json'),execution=elapsed(start),cmd=sys.argv)
    write(STUDY/'imported.json',receipt)
    print('imported',receipt['n'],receipt['execution'])


def confirmation():
    """Install the *already frozen* P3 records into a separate append-only run."""
    start = t0()
    staged = install(confirmation=True)
    parent = read(PARENT/'P3/accepted.json')
    assert parent['status']=='passed' and parent['stage']=='P3'
    out = ROOT/'stages/P3/imported.json'
    assert not out.exists()
    write(out,dict(imported=staged,archive=ANCHOR,parent=sha(PARENT/'P3/accepted.json'),
                   cmd=sys.argv,base=BASE.name,source=snapshot(new_id()),execution=elapsed(start)))
    print('P3 joint readout ready',len(staged))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('lock','import','confirmation'))
    parser.add_argument('--tests',type=Path)
    args = parser.parse_args()
    if args.mode=='lock':
        lock(args.tests)
    elif args.mode=='import':
        extract()
    else:
        confirmation()
