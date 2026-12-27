"""Cross-check role selection against E003's original assign_roles and the E002 transfer table."""
from collections import defaultdict
from hashlib import sha256
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys

from build import AUDIT, PRODUCTS, ROOT, HELD
from realiad.audit import annotations
from realiad.freeze import assign_roles

TRANSFER = ('ea3732f7b2be189f06b810ffdf6008bcfe5632db:topics/projects/fourier-anomaly-detection/'
            'experiments/E002-signal-localization/results/transfer/classes.csv.gz')


def review(manifest):
    assert __debug__
    table = subprocess.check_output(['git','show',TRANSFER])
    folds = defaultdict(set)
    for item in csv.DictReader(gzip.decompress(table).decode().splitlines()):
        if item['db']=='real':
            folds[item['fold']].add(item['category'])
    assert {k:len(v) for k,v in folds.items()} == {'A':12,'B':6,'C':9}
    all_products = {p.stem for p in (ROOT/'realiad_jsons').glob('*.json')}
    assert all_products - set.union(*folds.values()) == set(PRODUCTS) | {'mint'}
    src = defaultdict(list)
    ranks = defaultdict(list)
    for product in PRODUCTS:
        views, _ = annotations((ROOT/f'realiad_jsons/{product}.json').read_bytes(),product)
        for line in (AUDIT/f'real-{product}.jsonl').read_text().splitlines():
            v = json.loads(line)
            view = views.pop(v['image_member'])
            normal = view['object_defect_code']=='OK'
            view['visibility'] = 'normal' if normal else 'visible' if v['mask_pixels'] else 'excluded'
            src[view['object_id']].append(view)
            if view['camera']=='C1' and (normal or v['mask_pixels']):
                pool = view['official_split']
                status = 'normal' if normal else 'visible_anomaly'
                key = f"E001/42/real/{product}/{pool}/{status}/real/{view['object_id']}"
                ranks[product,pool,status].append((sha256(key.encode()).hexdigest(),view['object_id']))
        assert not views
    _, held = assign_roles(src,all_products,seed=42)
    assert set(held)==HELD
    expected = {}
    for (prod,pool,status), items in ranks.items():
        for rank, (h, obj) in enumerate(sorted(items),1):
            if pool=='train':
                if rank>35:
                    continue
                p0 = ['ref','ref2','ref3'][rank-1] if rank<=3 else 'cal'
            else:
                if rank%2==0 or rank>128:
                    continue
                p0 = 'dev'
            role, = {v['role'] for v in src[obj]}
            if role!='confirmation' and (p0!='dev' or role in ('train','design')):
                expected['real/'+obj] = (rank,h,p0,role)
    actual = {}
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        assert row['group'] not in actual
        actual[row['group']] = tuple(row[k] for k in ('p0_rank','p0_digest','p0_role','e003'))
        assert row['p0_role']=='dev' if row['role'] in ('dev','fit','holdout') else row['p0_role'].startswith(row['role'])
    assert expected==actual and len(actual)==268
    print(json.dumps(dict(eligible=len(actual),checked_views=sum(map(len,src.values())),
                          digest=sha256(manifest.read_bytes()).hexdigest(),transfer=TRANSFER,
                          transfer_sha256=sha256(table).hexdigest(),
                          transfer_overlap=sorted(set.union(*folds.values()) & set(PRODUCTS)),
                          development_candidates=sorted(folds['A']-HELD)),indent=2))


if __name__ == '__main__':
    review(Path(sys.argv[1]))
