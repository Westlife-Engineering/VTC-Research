"""CPU audit of two products. Only eligible C1 images are opened."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

from data import load_rgb
from identity import (ROOT, IMAGES, PRODUCTS, HELD, REAL_REVISION,
                      identities, assignments, ranked_groups, file_sha256)
from fad.audit import duplicate_groups, eligible_groups
from fad.data import decode_mask

PRIOR = '20261226T063244Z-gpu39-a762e02d4e2441e7be846ec3750d4b73'
AUDIT = Path.home() / 'vtc-runs/fourier-anomaly-detection/E002-signal-localization' / PRIOR / 'parent/audit'
PIN = '13d63d8faa94304202a19f2c832474e72bcd4893a7c035ae3e6fe00681e8ef68'
KEEP = ('id','group','camera','category','canonical_path','capture_timestamp','object_code',
        'view_code','official_pool','image_member','mask_member','label')


def digest(s):
    return sha256(s.encode()).hexdigest()


def metadata(product, source):
    prior = AUDIT / f'real-{product}.jsonl'
    entry, = [v for v in source['categories'] if v['category']==product]
    assert file_sha256(prior) == entry['row_audit_sha256']
    assert file_sha256(ROOT / entry['index_member']) == entry['index_member_sha256']
    fresh = {v['id']: v for v in identities(product)}
    rows = [json.loads(line) for line in prior.read_text().splitlines()]
    assert len(rows) == len(fresh) == 5*entry['groups']
    for row in rows:
        v = fresh.pop(row['id'])
        assert all(v[k] == row[k] for k in KEEP)
        row['e003'] = v['role']
    assert not fresh
    return rows


def choose(views):
    assert duplicate_groups(views) == (set(), [])
    groups, exclusions = eligible_groups(views, set())
    assert not any(x.get('blocking') for x in exclusions)
    kept, prior, roles = [], defaultdict(Counter), defaultdict(Counter)
    for key, ranked in sorted(ranked_groups(groups).items()):
        _, product, _, label = key
        dev = []
        for role, (rank, rank_sha, [v]) in assignments(key, ranked):
            if role == 'confirm':
                continue
            v.update(p0_role=role, p0_rank=rank, p0_digest=rank_sha)
            prior[product][f'{role}-{label}'] += 1
            roles[product][f'{role}-{label}-{v["e003"]}'] += 1
            if v['e003']=='confirmation' or (role=='dev' and v['e003'] in ('bank','calibration')):
                exclusions.append(dict(id=v['id'], group=v['group'], p0=role, reason='e003_'+v['e003']))
                continue
            if role == 'dev':
                dev.append(v)
            else:
                kept.append(dict(v, role='cal' if role=='cal' else 'ref'))
        dev.sort(key=lambda v: digest('IED/E001/42/'+v['group']))
        if dev:
            fit = 0 if label else 16
            # Preserve half the remaining workpieces for the one-time retest.
            boundary = fit + (len(dev)-fit+1)//2
            assert len(dev)>boundary>fit
            for i,v in enumerate(dev):
                kept.append(dict(v, role='fit' if i<fit else 'dev' if i<boundary else 'holdout'))
    expected = {'dev-0':64,'dev-1':64,'cal-0':32,'ref-0':1,'ref2-0':1,'ref3-0':1}
    assert all(prior[p]==expected for p in PRODUCTS)
    assert len(kept)==len(set(v['group'] for v in kept))
    for v in kept:
        assert v['category'] in PRODUCTS and v['category'] not in HELD
        assert v['camera']=='C1' and v['e003'] in {'train','design','bank','calibration'}
        assert v['p0_role']!='confirm' and v['e003']!='confirmation'
    return kept, exclusions, roles


def verify(v):
    fields = ('group','width','height','file_sha256','rgb_sha256','label','tiny','mask_pixels',
              'mask_sha256','p0_role','p0_rank','p0_digest','e003','role','official_pool','camera')
    row = dict({k:v[k] for k in fields}, id=digest(v['id']), source_id=v['id'], product=v['category'],
               path=str(IMAGES/v['image_member']), mask_path=str(IMAGES/v['mask_member']) if v['label'] else None)
    image = load_rgb(row)
    assert image.size == (1024,1024)
    if row['label']:
        mask = Path(row['mask_path']).read_bytes()
        assert sha256(mask).hexdigest() == row['mask_sha256']
        bitmap, _, _ = decode_mask(mask, image.size, 'real')
        assert int(bitmap.sum()) == row['mask_pixels'] > 0
    assert row['tiny'] == (0 < 400*row['mask_pixels'] < image.width*image.height)
    return row


def write(path, rows):
    with path.open('x') as out:
        for row in rows:
            print(json.dumps(row, sort_keys=True),file=out)
    assert [json.loads(line) for line in path.read_text().splitlines()] == rows
    return file_sha256(path)


def main(out):
    assert __debug__
    lock = AUDIT/'sources.json'
    assert file_sha256(lock)==PIN
    source = json.loads(lock.read_text())
    views = [v for product in PRODUCTS for v in metadata(product, source)]
    kept, exclusions, cross = choose(views)
    kept.sort(key=lambda v:(v['category'], ('ref','fit','dev','cal','holdout').index(v['role']),
                            v['label'], v['p0_rank']))
    print('Eligible', Counter((v['category'],v['role'],v['label']) for v in kept),flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(verify,kept))
    for key in ('group','path','id','file_sha256','rgb_sha256'):
        assert len({r[key] for r in rows}) == len(rows)
    stats = {}
    for p in PRODUCTS:
        stats[p] = {}
        for role in ('ref','fit','dev','cal','holdout'):
            sub = [r for r in rows if r['product']==p and r['role']==role]
            assert sub
            pos = sum(r['label'] for r in sub)
            stats[p][role] = dict(normal=len(sub)-pos, anomaly=pos, tiny=sum(r['tiny'] for r in sub))
    summary = dict(revision=REAL_REVISION, p0_sources_sha256=PIN, audit=str(AUDIT),
                   views=len(views), products=stats, p0_x_e003=cross, groups=len(rows),
                   exclusions=Counter(x['reason'] for x in exclusions),
                   exclusions_sha256=write(out/'exclusions.jsonl', exclusions),
                   manifest_sha256=write(out/'manifest.jsonl', rows))
    print(json.dumps(summary,indent=2,sort_keys=True))
    (out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))
