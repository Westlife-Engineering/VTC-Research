"""Trusted preparation. Never imported by signal extraction or window selection."""
from __future__ import annotations
import argparse
import hashlib
import hmac
import os
import secrets
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import numpy as np
from PIL import Image

import fad.data as data
from fad.protocol import resolve, STAGES
from fad.geometry import prepare, geometry
from .provenance import (ROOT, HERE, PLAN_SHA, ARMS, BASE, checked, sha, read, write,
                         digest, t0, elapsed, capture, new_id)

PARENT = Path(os.environ["E001_RUN"])
P0 = Path.home() / 'vtc-runs/fad-e001/p0/20261225T124457Z-gpu41-b014a9188a9f4e37a4d852e8c20ff879'
FROZEN = P0 / 'frozen'
MANIFEST = '1e6036696de82592c79fb371f28b7bfb4a45df0123e3726b4da4dc6413180ab8'
CODE = {'data': '5d029c54829f116b283fcef91c357707041ba7867e1436b1f468d76e98a60f5e',
        'geometry': '83c4566a6a5d9a7b68e1e3d5798874aa217c29c2fa121a1b97877b8d29a0f192',
        'protocol': '776c8586704ff8572c8d1ee8bd65dab78030d84b4196053f8a5fb639ee2c59d1'}
META = ROOT/'meta'


def rows():
    for key, expected in CODE.items():
        path = checked(PARENT / 'source' / 'fad' / f'{key}.py', expected)
        assert Path(sys.modules['fad.' + key].__file__).resolve() == path
    return data.read_manifest(FROZEN / 'manifest.jsonl', MANIFEST)


def uid_key():
    # Persist the private salt for replays, apart from blind task files.
    path = META / 'anonymous.key'
    if not path.exists():
        with path.open('xb') as f:
            f.write(secrets.token_bytes(32))
    assert len(path.read_bytes()) == 32
    return path.read_bytes()


def identities():
    key = uid_key()
    return {hmac.digest(key, r['id'].encode(), 'sha256').hex(): r for r in rows()}


def manifest():
    ids = identities()
    rev = {r['id']: k for k, r in ids.items()}
    assert len(ids) == len(rev) == 2283
    ml = read(FROZEN/'lock.json')
    for name, checksum in ml['sha256'].items():
        checked(FROZEN/name, checksum)
    checked(Path(ml['source_audit_path']) / 'sources.json', ml['source_audit_sha256'])
    assert ml['repeat_sets'] == ml['isolated_groups'] == 0 and ml['exclusion_records'] == 792
    parent_cfg = read(checked(PARENT/'matrix.json', 'e9639899a8b27700d5f7705c03606c8f400b75808215ee5720fc56d74adbf67a'))
    recomputed = resolve(list(ids.values()))
    assert digest(parent_cfg) == digest(recomputed) == read(PARENT/'run.json')['config_hash']
    assert read(PARENT/'run.json')['dataset_revision']['manifest'] == MANIFEST
    stages = {}
    for stage, cats in parent_cfg['stages'].items():
        stages[stage] = {}
        for c, spec in cats.items():
            converted = {key: [rev[n] for n in spec[key]] for key in ['queries','cal','timed']}
            refs = {k: rev[v] for k,v in spec['refs'].items()}
            assert len(set(converted['cal'])) >= 19 and set(refs) == {'ref','ref2','ref3'}
            us = [*converted['queries'], *converted['cal'], *refs.values()]
            assert len(us) == len(set(us))
            assert all(ids[u]['category']==c and ids[u]['dataset']==spec['dataset'] for u in us)
            assert all(ids[u]['role']==r and not ids[u]['label'] for r,u in refs.items())
            assert all(ids[u]['role']=='cal' and not ids[u]['label'] for u in converted['cal'])
            normal_support = converted['cal'] + list(refs.values())
            assert len({ids[u]['group'] for u in normal_support})==len(normal_support)
            assert set(converted['timed'])<=set(converted['queries'])
            assert len({ids[u]['group'] for u in converted['timed']})==len(converted['timed'])
            sizes = {(ids[u]['width'], ids[u]['height']) for u in us}
            assert len(sizes) == 1, (c, sizes)
            width, height = sizes.pop()
            assert all(ids[u]['role'] == ('confirm' if stage == 'P3' else 'dev') for u in converted['queries'])
            stages[stage][c] = dict(db=spec['dataset'], refs=refs, width=width, height=height, **converted)
    for c, pilot in stages['P1'].items():
        dev=stages['P2a'][c]
        assert dev==stages['P2b'][c]
        expected=[next(u for u in dev['queries'] if not ids[u]['label']),
                  next((u for u in dev['queries'] if ids[u]['tiny']),None) or next(u for u in dev['queries'] if ids[u]['label'])]
        assert pilot['queries']==expected
    group_sets = [{ids[u]['group'] for spec in stages[s].values() for u in spec['queries']} for s in ('P2b','P3')]
    support = {r['group'] for r in ids.values() if r['role'] in {'cal','ref','ref2','ref3'}}
    assert not group_sets[0] & group_sets[1] and not (group_sets[0] | group_sets[1]) & support
    dims = {(r['width'], r['height']) for r in ids.values()}
    shapes = {f"{w}x{h}":{a:asdict(geometry(w,h,a)) for a in ARMS} for w,h in sorted(dims)}
    for size, arms in shapes.items():
        for a, config in arms.items():
            assert all(parent_cfg['shapes'][size][a][k] == v for k,v in config.items())
    base = [(a, m) for a in ARMS for m in BASE]
    assert len(set(base)) == len(base) == 128
    summary = []
    for stage in ['P1','P2a','P2b','P3']:
        for cat, spec in stages[stage].items():
            rs = [ids[u] for u in spec['queries']]
            out = dict(stage=stage,db=spec['db'],category=cat, n=len(rs),cal=len(spec['cal']),refs=len(spec['refs']), timed=len(spec['timed']))
            for kind, subset in [('normal',[r for r in rs if not r['label']]),('anomaly',[r for r in rs if r['label']]),('tiny',[r for r in rs if r['tiny']])]:
                out[kind] = len(subset)
                out[kind+'_groups'] = len({r['group'] for r in subset})
            out['history'] = dict(Counter(r['historical_exposure'] for r in rs))
            summary.append(out)
    return ids, dict(stages=stages, counts=summary, shapes=shapes, expected_base=base,
                     dataset=ml, manifest=MANIFEST, parent_uri=str(PARENT), parent_cfg=digest(parent_cfg),
                     code=CODE, key_sha256=sha(META/'anonymous.key'), plan=PLAN_SHA)


def decode(pair):
    uid, row = pair
    path = ROOT/'rgb'/(uid+'.npy')
    rgb = data.load_rgb(row)
    if path.exists():
        assert np.array_equal(np.load(path,allow_pickle=False), np.asarray(rgb))
    else:
        with path.with_suffix('.tmp').open('wb') as f:
            np.save(f, np.asarray(rgb), allow_pickle=False)
        os.replace(path.with_suffix('.tmp'), path)
    record = dict(uid=uid, source=sha(path), rgb=row['rgb_sha256'], shapes={})
    for arm in ARMS:
        meta = geometry(*rgb.size, arm)
        size = (meta.effective_width, meta.effective_height)
        actual = rgb if arm == 'N' else rgb.resize(size, Image.Resampling.BICUBIC)
        # Check our direct path against the exact valid crop of E001 for every input.
        ref, _ = prepare(rgb, arm)
        expected = ref.crop((0,0,*size))
        assert np.array_equal(np.asarray(actual), np.asarray(expected))
        fingerprint = data.rgb_sha256(actual)
        if arm == 'N':
            assert fingerprint == row['rgb_sha256']
        record['shapes'][arm] = dict(width=size[0],height=size[1],rgb=fingerprint)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('pool', choices=['dev','confirm'])
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    attempt = new_id()
    start = t0()
    checked(HERE/'PLAN.md', PLAN_SHA)
    if args.pool == 'confirm':
        from .dispatch import verify_lock
        verify_lock()
    src = capture(attempt)
    print('preparation', attempt, src['source'], args.pool, flush=True)
    ids, cfg = manifest()
    if args.pool == 'dev':
        write(META/'inputs.json', cfg)
    else:
        assert digest(read(META/'inputs.json')) == digest(cfg)
    stage = 'P2b' if args.pool == 'dev' else 'P3'
    wanted = {u for spec in cfg['stages'][stage].values() for u in (*spec['queries'],*spec['cal'],*spec['refs'].values())}
    pairs = [(u,ids[u]) for u in sorted(wanted)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = {}
        for i, record in enumerate(pool.map(decode, pairs, chunksize=3), 1):
            results[record['uid']] = record
            if i%100 == 0:
                print(i, len(pairs), flush=True)
    assert set(results) == wanted
    write(META/(args.pool+'-pixels.json'), results)
    receipt = dict(stage=args.pool, count=len(results), config=digest(cfg), decoded=digest(results),
                   script=src, attempt=attempt, cmd=sys.argv, hardware=os.uname().nodename,
                   pip=sha(META/'pip.freeze'), execution=elapsed(start), gpu_hours=0)
    write(META/(args.pool+'-verified.json'), receipt)
    print('verified',len(results),receipt['execution'], flush=True)


if __name__ == '__main__':
    main()
