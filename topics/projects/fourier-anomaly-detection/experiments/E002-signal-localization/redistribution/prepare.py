"""Trusted P0 replay. No caller on the RGB path needs this module."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import hmac
import os
from pathlib import Path
import sys

from scipy import ndimage
import numpy as np

from fad import audit, audit_sources as src, data, protocol
from fad.audit_history import Exposure
from fad.geometry import geometry
from signalops.prepare import CODE, MANIFEST, uid_key, decode
from signalops.provenance import ARMS, HERE, ROOT, PLAN_SHA, checked, digest, elapsed, read, sha, t0, write
from .sources import OUT, PARENT, PIN, AUDIT, MATRIX, EXCLUDE, local_row
from .space import guard

META = ROOT/'meta'
ROSTER = ROOT/'private/roster.json'
DEV = HERE/'results/migration/dev-inputs.csv'
AUDIT_SHA = '3c4e6f9aa9c2858a56002faffec4c39c880c9c973062416556a52caff5b30e9d'


def identities():
    info = read(META/'prepared.json')
    rows = read(checked(ROSTER,info['roster']))
    assert len(rows)==1272 and Counter(r['role'] for r in rows.values())==dict(dev=926,cal=234,bank=112)
    return rows


def independent_checks():
    checked(HERE/'PLAN.md',PLAN_SHA)
    checked(DEV,'8b4eea4bc7a4711e1a21000180dcb5c0f188030c92752d660c011782cf61e43f')
    checked(HERE/'results/geometry.csv','ee7204f3df86eee9faca6f9ca11d5b93c37bcca66ffce4f71d53cc94dded675f')
    for name,fp in {**CODE, 'audit':AUDIT_SHA}.items():
        path = PARENT/'fad'/f'{name}.py'
        assert Path(sys.modules['fad.'+name].__file__).resolve()==checked(path,fp)
    e = read(PARENT/'results/p0.lock.json')
    assert e['manifest_sha']==MANIFEST and e['files']['matrix.json']==MATRIX
    assert e['samples']==2283
    checked(AUDIT/'sources.json',PIN)
    rows = audit._scan_rows(AUDIT)
    isolated,dups = audit.duplicate_groups(rows)
    groups,excluded = audit.eligible_groups(rows,isolated)
    assert len(rows)==19249 and len({r['group'] for r in rows})==6081
    assert not isolated and not dups and len(excluded)==792 and not any(x.get('blocking') for x in excluded)
    # No historical usage logs were transferred. They did not participate in E001 sampling.
    # An exact hash of the source inventory and E001's complete matrix is required separately.
    manifest = audit.freeze_rows(groups,Exposure())
    data.validate_manifest(manifest)
    assert len(manifest)==2283
    for path,obj,dump,target in [
        ('exclusions.jsonl',excluded,src.jsonl_dump,EXCLUDE),
        ('matrix.json',protocol.resolve(manifest),src.json_dump,MATRIX),
        ('roles-without-history.jsonl',manifest,src.jsonl_dump,None)]:
        file = OUT/path
        if not file.exists():
            dump(file,obj)
        if target:
            checked(file,target)
        else:
            assert data.read_manifest(file)==manifest
    return manifest, audit.ranked_groups(groups)


def roster():
    manifest,pools = independent_checks()
    rows = {r['id']:r for r in manifest}
    forbidden = [r for r in manifest if r['role'] in {'cal','confirm','dev'}]
    barrier = {k:{r[k] for r in forbidden} for k in ('group','file_sha256','rgb_sha256','id')}
    key = uid_key()
    def uid(name):
        return hmac.digest(key,name.encode(),'sha256').hex()
    scopes,joined = {},{}
    classes = read(OUT/'matrix.json')['stages']['P2b']
    assert set(classes)==data.A2_DEVELOPMENT|data.REAL_CATEGORIES
    for category,s in sorted(classes.items()):
        ids = {role:[uid(j) for j in s[role]] for role in ('queries','timed','cal')}
        for name in s['queries']+s['cal']:
            source = rows[name]
            assert source['category']==category and source['role']==('cal' if name in s['cal'] else 'dev')
            joined[uid(name)] = local_row(source)
        bank, ranks = [],[]
        for rank,rank_sha,group in pools[(s['dataset'],category,'train',0)]:
            r, = group
            if r['group'] in barrier['group']:
                continue
            assert all(r[k] not in values for k,values in barrier.items())
            assert not r['label'] and r['official_pool']=='train' and r['lighting']=='standard'
            assert r['dataset']=='a2' or (r['camera']=='C1' and r['object_code']=='OK')
            u = uid(r['id'])
            bank.append(u)
            ranks.append(rank)
            joined[u] = local_row(dict(r,role='bank',rank=rank,rank_sha256=rank_sha))
            if len(bank)==16:
                break
        refs = {r:uid(i) for r,i in s['refs'].items()}
        assert bank[:3]==[refs[k] for k in ('ref','ref2','ref3')]
        assert ranks==([1,2,3]+list(range(36,49)) if s['dataset']=='real' else list(range(1,17)))
        w,h = {(joined[u]['width'],joined[u]['height']) for u in ids['queries']+ids['cal']+bank}.pop()
        assert all((joined[u]['width'],joined[u]['height'])==(w,h) for u in ids['queries']+ids['cal']+bank)
        assert set(ids['timed'])<=set(ids['queries']) and len(ids['cal'])>=19
        assert len({joined[u]['group'] for u in ids['timed']})==len(ids['timed'])
        scopes[category]=dict(db=s['dataset'],width=w,height=h,bank=bank,refs=refs,**ids)
    dev = [r for r in joined.values() if r['role']=='dev']
    assert len(dev)==926 and len({r['group'] for r in dev})==471
    assert sum(r['tiny'] for r in dev)==388 and len({r['group'] for r in dev if r['tiny']})==212
    assert len(joined)==1272 and sum(len(s['timed']) for s in scopes.values())==104
    assert len({r['group'] for r in joined.values()})==471+234+112
    for field in ['id','file_sha256','rgb_sha256']:
        assert len({r[field] for r in joined.values()})==len(joined)
    assert all(r['role'] in {'dev','cal','bank'} and (r['dataset']=='a2' or r['camera']=='C1') for r in joined.values())
    return scopes, joined


def check_one(pair):
    guard()
    uid,row = pair
    record = decode(pair)
    mask = data.load_mask(row)
    assert mask.dtype==np.bool_ and mask.shape==(row['height'],row['width'])
    assert int(mask.sum())==row['mask_pixels'] and bool(mask.any())==bool(row['label'])
    regions = ndimage.label(mask,structure=np.ones((3,3),bool))[1] if row['tiny'] else 0
    return record, regions


def prove(scope,pixels,rows,regions):
    with DEV.open() as f:
        fingerprints = list(csv.DictReader(f))
    assert {(v['category'],v['role']) for v in fingerprints}=={
        (c,k) for c in scope for k in ('queries','cal','bank','timed')} and len(fingerprints)==28
    evidence = []
    for v in fingerprints:
        c,k = v['category'],v['role']
        s = scope[c]
        ids = s[k]
        assert all(str(s[n])==v[n] for n in ('width','height','db')) and len(ids)==int(v['images'])
        assert digest(sorted(pixels[u]['rgb'] for u in ids))==v['set_sha256']
        for a in ARMS:
            assert digest([pixels[u]['shapes'][a]['rgb'] for u in ids])==v[a+'_sha256'],(c,k,a)
        evidence.append(dict(**v,raw_files=digest([rows[u]['file_sha256'] for u in ids]),
           masks=digest([[rows[u]['mask_sha256'],rows[u]['mask_pixels']] for u in ids]),
           foreground_pixels=sum(rows[u]['mask_pixels'] for u in ids),
           tiny_regions=sum(regions[u] for u in ids)))
    with (HERE/'results/geometry.csv').open() as f:
        geom = [v for v in csv.DictReader(f) if v['category'] in scope]
    assert len(geom)==28
    for v in geom:
        s = scope[v['category']]
        actual = asdict(geometry(s['width'],s['height'],v['arm']))
        assert all(str(value)==v[key] for key,value in actual.items()),(v,actual)
    assert sum(regions.values())==784
    assert sum(bool(r['label']) for r in rows.values())==567
    return evidence


def main():
    start = t0()
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and not (ROOT/'stages/P3').exists()
    assert not (META/'prepared.json').exists()
    guard()
    scope,rows = roster()
    write(ROSTER,rows)
    write(META/'pool.json',scope)
    pixels,regions = {},{}
    with ProcessPoolExecutor(10) as workers:
        for item,n in workers.map(check_one,sorted(rows.items()),chunksize=3):
            u = item['uid']
            pixels[u],regions[u] = item,n
            if len(pixels)%100==0:
                print(len(pixels),'verified decoded inputs',flush=True)
    assert set(pixels)==set(rows)
    write(META/'pixels.json',pixels)
    evidence = prove(scope,pixels,rows,regions)
    write(META/'fingerprints.json',evidence)
    code = {m:sha(PARENT/'fad'/m) for m in ('audit.py','audit_sources.py','protocol.py','geometry.py','data.py')}
    cfg = dict(parent_scientific_matrix=MATRIX,source_inventory=PIN,exclusions=EXCLUDE,
        historical_manifest=MANIFEST,manifest_reproduced=False,roles_sha=sha(OUT/'roles-without-history.jsonl'),
        source_format='extracted',key_sha256=sha(META/'anonymous.key'),plan=PLAN_SHA,code=code,
        geometry=sha(HERE/'results/geometry.csv'),dev=sha(DEV),verification=sha(META/'fingerprints.json'))
    write(META/'inputs.json',cfg)
    done = dict(scope=digest(scope),decoded=digest(pixels),inputs=digest(cfg),roster=sha(ROSTER),
        images=len(rows),masks=567,tiny_regions=sum(regions.values()),matched_inputs=len(evidence),
        version=sha(__file__),source=sha(HERE/'redistribution/sources.py'),execution=elapsed(start))
    write(META/'prepared.json',done)
    assert identities()==rows
    print(done,flush=True)


if __name__=='__main__':
    main()
