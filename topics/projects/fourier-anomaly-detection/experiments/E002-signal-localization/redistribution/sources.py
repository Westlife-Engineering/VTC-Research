"""P0 integrity replay using ordinary 1024 JSON and uncompressed local members.

The reference metadata describe gpu41's containers. We never claim to have
verified a compressed byte stream from its extracted members.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import csv
import json
import os
import sys

from fad import audit, audit_sources as src, data, protocol
from signalops.provenance import ROOT, HERE, digest, sha, checked, read, write, t0, elapsed
from .space import guard

ASSETS = Path.home()/'vtc-assets/datasets/industrial'
A2 = ASSETS/'MVTec-AD-2'
REAL = ASSETS/'Real-IAD'
PARENT = HERE.parent/'E001-resolution-sensitivity'
OUT = ROOT/'parent'
AUDIT = OUT/'audit'
PIN = '13d63d8faa94304202a19f2c832474e72bcd4893a7c035ae3e6fe00681e8ef68'
EXCLUDE = '721cdb7807489762da9f42ad51874f32275f103ba2fa26b8247f56f33f3a80ba'
MATRIX = 'e9639899a8b27700d5f7705c03606c8f400b75808215ee5720fc56d74adbf67a'


def release():
    # This small manifest is reconstructed from the public metadata, no gated file requests.
    path = ROOT/'assets/.download/manifest.tsv'
    if not path.exists():
        meta = read(ROOT/'meta/hf-real.json')
        assert meta['sha'] == src.REAL_REVISION
        lines = sorted((s['rfilename'],s['lfs']['sha256'],s['size']) for s in meta['siblings']
                       if s['rfilename']=='realiad_jsons.zip' or
                       (s['rfilename'].startswith('realiad_1024/') and s['rfilename'].endswith('.zip')))
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(''.join(f'{h}\t{size}\t{name}\n' for name,h,size in lines))
    checked(path,src.REAL_RELEASE_LOCK)
    entries = src.release_entries(ROOT/'assets')
    assert len(entries)==31
    return entries


def _archive(key):
    # Remote identity for reproducing the published source inventory, not a local locator.
    h,size = release()[key]
    return dict(path=str(REAL/key), sha256=h, bytes=size)


def real_category(category):
    base = REAL/'realiad_1024'
    label = f'realiad_jsons/{category}.json'
    arc = f'realiad_1024/{category}.zip'
    payload = (REAL/label).read_bytes()
    rows,masks,groups = src.real_annotations(payload,category,REAL/arc)
    members = {p.relative_to(base).as_posix() for p in (base/category).rglob('*') if p.is_file()}
    assert members == rows.keys() | masks, (category,len(members),len(rows),len(masks))
    assert not any((base/m).is_symlink() for m in members)
    # Deterministic, independent of directory enumeration and filesystem timestamps.
    ordered = (rows[name] for name in sorted(rows))
    def raw(key):
        return (base/key).read_bytes()
    src.jsonl_dump(AUDIT/f'real-{category}.jsonl',src._audit_rows(ordered,raw,(1024,1024),'JPEG'))
    return dict(dataset='real',category=category,rows=len(rows),groups=groups,masks=len(masks),
                counts=dict(Counter(r['official_pool'] for r in rows.values())),archive=_archive(arc),
                index_member=label,index_member_sha256=sha(REAL/label))


def local_row(row):
    """Resolve only validated archive members on disk; preserve hashes and annotation identity."""
    if row['dataset']!='real':
        return dict(row)
    result = dict(row)
    for field in ['image','mask']:
        key = field+'_member'
        if row[key] is None:
            continue
        f = (REAL/'realiad_1024'/row[key]).resolve(strict=True)
        assert f.is_relative_to(REAL/'realiad_1024'/row['category'])
        result[field+'_path'] = str(f)
        result[key] = None
    return result


def replay():
    guard()
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    AUDIT.mkdir()
    release()
    start = t0()
    metadata = {}
    for name in ['SOURCE.txt','readme.txt','license.txt']:
        path = A2/name
        metadata[name] = dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size)
    metadata['SOURCE.txt']['receipt'] = (A2/'SOURCE.txt').read_text()
    # The complete *source inventory* is checked for duplicates and exact split identity.
    # No model, signal extraction, scoring or response cache runs on a confirmation query.
    summaries = []
    with ProcessPoolExecutor(8) as workers:
        tasks = [workers.submit(src.audit_a2,A2,AUDIT,c) for c in src.A2_INVENTORY]
        tasks += [workers.submit(real_category,c) for c in src.REAL_CATEGORIES_ORDERED]
        for task in as_completed(tasks):
            info = task.result()
            path = AUDIT/f"{info['dataset']}-{info['category']}.jsonl"
            info['row_audit_sha256'] = sha(path)
            summaries.append(info)
            print(info['category'],info['rows'],info['row_audit_sha256'],flush=True)
    inventory = dict(
        a2=dict(official_source='https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2',
                official_table='https://arxiv.org/html/2503.21622v1#S3.T4',local_release=metadata),
        real=dict(revision=src.REAL_REVISION,download_manifest_sha256=src.REAL_RELEASE_LOCK,
                  index=_archive('realiad_jsons.zip'),
                  official_source=f'https://huggingface.co/datasets/Real-IAD/Real-IAD/tree/{src.REAL_REVISION}'),
        categories=sorted(summaries,key=lambda s:(s['dataset'],s['category'])),errors=[])
    src.json_dump(AUDIT/'sources.json',inventory)
    observed = sha(AUDIT/'sources.json')
    print('Inventory replay',observed,'matches gpu41',observed==PIN)
    write(OUT/'origin.json',dict(local_format='extracted members, no ZIP bytes verified',
        real_path=str(REAL/'realiad_1024'),real_json=str(REAL/'realiad_jsons'),a2=str(A2),
        manifest=src.REAL_RELEASE_LOCK,revision=src.REAL_REVISION,raw_inventory=observed,
        target=PIN,same_inventory=observed==PIN,execution=elapsed(start),source=sha(__file__)))


if __name__=='__main__':
    replay()
