"""Check full image bytes, decoded RGB, masks and disjoint E005 role keys on CPU."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path

from audit_inputs import verify as check_masks
from common6 import (DS, allocate, check_image, cohort, csv_rows, digest, hashfile,
                     keyset, load, p, plan_check, put, require, run_dir)


def role(ds, name):
    banks, rows = cohort(ds, 'cal' if name == 'bank' else name)
    return [s for group in banks.values() for s in group] if name == 'bank' else rows


def check_rgb(s):
    image = check_image(s)
    image.close()
    return 1


def run(test_ds=None, threads=4):
    base = plan_check()
    parents = [run_dir('preflight').name]
    if test_ds:
        cal = run_dir('cal-'+test_ds)
        require(load(cal/'accepted.json')['cuts_sha256'] == hashfile(cal/'cuts.json'),
                'unsealed calibration')
        parents.append(cal.name)
    stages = [(ds, r) for ds in DS for r in (('bank','cal','dev') if ds=='KSDD2' else ('bank','cal'))]
    disclosures = {}
    # A manifest-level isolation audit does not open test images.
    all_ids = set()
    all_keys = {k:{} for k in ('sha256','group_id','pixel_sha')}
    for ds, name in stages + [(ds,'test') for ds in DS]:
        rows = role(ds, name)
        for s in rows:
            require(s['id'] not in all_ids, 'shared ID')
            all_ids.add(s['id'])
            for k, known in all_keys.items():
                owner = (ds, name, s['category'])
                require(known.setdefault(s[k], owner) == owner, f'{k} leakage')
        disclosures[ds+'/'+name] = dict(n=len(rows), keys=keyset(rows))
    require(len(all_ids)==17906 and len(all_keys['group_id'])==17902, 'role drift')
    tag = 'inputs'+('-test-'+test_ds if test_ds else '')
    folder = allocate(tag, parents, base=base, manifest=disclosures, threads=threads)
    started = time.time()
    verified = []
    old = {(r['dataset'], r['role']):r for r in csv_rows(p.HERE/'results/roles.csv')}
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for ds, name in ([(test_ds, 'test')] if test_ds else stages):
            rows = role(ds, name)
            _, audit = check_masks(ds, name)
            expected = old[ds, name]
            require(audit['identity_sha256'] == expected['identity_sha256']
                    and audit['support_disagreements'] == 0, 'different masks')
            count = sum(pool.map(check_rgb, rows))
            require(count == len(rows) == int(expected['images']), 'wrong count')
            verified.append(audit)
            print(ds, name, count, 'verified', time.time()-started, flush=True)
    put(folder/'accepted.json', dict(start=started, end=time.time(), checked=verified,
        roles=disclosures, files=len(all_ids), distinct={k:len(v) for k,v in all_keys.items()},
        script=hashfile(__file__)), pretty=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', choices=DS)
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    run(args.test, args.threads)

