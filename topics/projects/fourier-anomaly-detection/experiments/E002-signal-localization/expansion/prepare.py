"""Trusted E002 §2.6 sampler. Read sealed manifests only. No outcomes or new splits."""
from __future__ import annotations
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hmac
import json
import os
import shutil

import fad.audit as audit
from signalops.prepare import FROZEN, META, PARENT, decode, manifest, uid_key
from signalops.provenance import (HERE, ROOT, PLAN_SHA, checked, digest, elapsed, new_id,
                                  read, sha, t0, write)

BASE = Path(os.environ['E002_BASE'])
AUDIT = '3c4e6f9aa9c2858a56002faffec4c39c880c9c973062416556a52caff5b30e9d'
CUDA = '815517896b7ef2b62c35e599f32c5ebd0449bcf9a8efb2fee4db7ab8670bac38'
META_LOCK = '02581bfb9b2b3e9a7a4260ee60b7fce053644959011753f16947b731fedd8954'


def cohort(ids, sequence):
    chosen = {s: [] for s in ('normal', 'tiny')}
    for u in sequence:
        row = ids[u]
        assert row['role'] == 'dev'
        group, label = row['group'], row['group_stratum']
        if label in chosen and group not in chosen[label] and len(chosen[label]) < 8:
            chosen[label].append(group)
    keep = {g for groups in chosen.values() for g in groups}
    queries = [u for u in sequence if ids[u]['group'] in keep]
    first = {}
    for u in queries:
        r = ids[u]
        assert (r['group_stratum'] == 'tiny' and r['tiny']) or (
            r['group_stratum'] == 'normal' and not r['label'])
        first.setdefault(r['group'], u)
    assert set(first) == keep and len(queries) == len(set(queries))
    return queries, list(first.values()), {k: len(v) for k, v in chosen.items()}


def independent_support():
    assert Path(audit.__file__).resolve() == checked(PARENT/'source/fad/audit.py', AUDIT)
    lock = read(checked(FROZEN/'lock.json', META_LOCK))
    src = Path(lock['source_audit_path'])
    records = read(checked(src/'sources.json', lock['source_audit_sha256']))['categories']
    raw = []
    for rec in records:
        path = src/f"{rec['dataset']}-{rec['category']}.jsonl"
        lines = checked(path, rec['row_audit_sha256']).read_bytes().splitlines()
        assert len(lines) == rec['rows']
        raw.extend(json.loads(line) for line in lines)
    isolated, dups = audit.duplicate_groups(raw)
    groups, exclusions = audit.eligible_groups(raw, isolated)
    assert not isolated and not dups and len(exclusions) == lock['exclusion_records'] == 792
    assert not any(rec.get('blocking', False) for rec in exclusions)
    return audit.ranked_groups(groups), dict(audit=AUDIT, lock=META_LOCK,
            source=lock['source_audit_sha256'], rows=len(raw), categories=len(records),
            isolated=len(isolated), duplicates=len(dups), exclusions=len(exclusions))


def sample():
    checked(HERE/'PLAN.md', PLAN_SHA)
    assert ROOT.resolve() != BASE.resolve()
    for name in ('meta/anonymous.key', 'build/integrals.so'):
        target = ROOT/name
        if not target.exists():
            shutil.copyfile(BASE/name, target)
            target.chmod(0o600)
        checked(target, sha(BASE/name))
    checked(ROOT/'build/integrals.so', CUDA)
    ids, cfg = manifest()
    assert digest(cfg) == digest(read(BASE/'meta/inputs.json'))
    pools, receipt = independent_support()
    preserve = [r for r in ids.values() if r['role'] in {'dev','confirm','cal'}]
    forbidden = {k: {r[k] for r in preserve} for k in
                 ('group', 'id', 'file_sha256', 'rgb_sha256')}
    all_ids, specs, audit_rows = {}, {}, []
    key = uid_key()
    for c, s in sorted(cfg['stages']['P2b'].items()):
        db = s['db']
        queries, timed, summary = cohort(ids, s['queries'])
        refs, ranks, size = [], [], (s['width'], s['height'])
        candidates = pools[(db, c, 'train', 0)]
        for rank, rank_sha, group in candidates:
            r, = group
            if r['group'] in forbidden['group']:
                continue
            assert not any(r[k] in bad for k, bad in forbidden.items())
            assert r['official_pool'] == 'train' and not r['label']
            assert r['lighting'] == 'standard' if db == 'a2' else (
                r['camera'] == 'C1' and r['object_code'] == 'OK')
            assert (r['width'], r['height']) == size
            u = hmac.digest(key, r['id'].encode(), 'sha256').hex()
            if u in ids:
                assert ids[u]['role'] in ('ref','ref2','ref3')
                assert all(ids[u][k] == r[k] for k in forbidden)
            else:
                assert rank > 3
            refs.append(u)
            ranks.append(rank)
            all_ids[u] = dict(r, role='bank', rank=rank, rank_sha256=rank_sha)
            if len(refs) == 16:
                break
        assert refs[:3] == [s['refs'][k] for k in ('ref','ref2','ref3')]
        assert len(refs) == 16 and len({all_ids[u]['group'] for u in refs}) == 16
        for u in [*queries, *s['cal']]:
            assert u not in all_ids
            all_ids[u] = ids[u]
        specs[c] = dict(db=db, width=size[0], height=size[1], queries=queries, timed=timed,
                        cal=s['cal'], bank=refs, ranks=ranks, groups=summary)
        audit_rows.append(dict(db=db, category=c, **summary, frames=len(queries),
            tiny_frames=sum(int(ids[u]['tiny']) for u in queries), cal=len(s['cal']),
            eligible_train=len(candidates), ranks=ranks, timed=len(timed),
            history=dict(Counter(ids[u]['historical_exposure'] for u in queries))))
    assert len(all_ids) == sum(len(s['queries'])+len(s['cal'])+16 for s in specs.values())
    for k in ('file_sha256','rgb_sha256','id'):
        assert len({r[k] for r in all_ids.values()}) == len(all_ids)
    support = [r['group'] for r in all_ids.values() if r['role'] != 'dev']
    assert len(support) == len(set(support))
    write(META/'inputs.json', cfg)
    write(ROOT/'private/roster.json', all_ids)
    write(META/'pool.json', specs)
    write(META/'audit.json', dict(**receipt, samples=audit_rows, base=BASE.name,
        cfg=digest(cfg), pool=digest(specs), roster=digest(all_ids), plan=PLAN_SHA))
    for row in audit_rows:
        print(row, flush=True)
    return all_ids


def main():
    start, attempt = t0(), new_id()
    folder = ROOT/'source'/attempt
    folder.mkdir(parents=True)
    shutil.copyfile(__file__, folder/'prepare.py')
    ids = sample()
    prior = read(BASE/'meta/dev-pixels.json')
    assert digest(prior) == read(BASE/'meta/dev-verified.json')['decoded']
    pixels = {}
    with ProcessPoolExecutor(10) as workers:
        for record in workers.map(decode, sorted(ids.items()), chunksize=3):
            uid = record['uid']
            if uid in prior:
                assert prior[uid] == record
            else:
                assert ids[uid]['role'] == 'bank' and ids[uid]['rank'] > 3
            pixels[uid] = record
            if len(pixels) % 100 == 0:
                print(len(pixels), len(ids), flush=True)
    assert set(pixels) == set(ids)
    write(META/'pixels.json', pixels)
    result = dict(attempt=attempt, source=sha(folder/'prepare.py'),
                  count=len(pixels), prior=len(set(prior) & set(pixels)),
                  inputs=sha(META/'audit.json'), decoded=digest(pixels),
                  execution=elapsed(start), gpu_hours=0)
    write(META/'prepared.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
