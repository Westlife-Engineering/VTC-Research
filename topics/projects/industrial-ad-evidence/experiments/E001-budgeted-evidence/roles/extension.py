"""Rebuild transfer A roles using only input metadata, never detector results."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from identity import ROOT, HELD, REAL_REVISION, real_annotations, file_sha256
from realiad.freeze import assign_roles
from build import write, digest
from data import load_rgb

CFG = json.loads(Path(__file__).with_name('extension.json').read_text())
BASE = Path.home()/'vtc-runs/fourier-anomaly-detection/E002-signal-localization'/CFG['source_run']


def checked(name, expected):
    path = BASE/name
    assert file_sha256(path) == expected, name
    return path


def inputs():
    key = f"{CFG['source_commit']}:{CFG['source_root']}/results/runs/{CFG['source_run']}.json"
    lock = json.loads(subprocess.check_output(['git','show',key]))['dataset_revision']
    assert lock['real_revision'] == REAL_REVISION
    cohort = json.loads(checked('meta/cohort.json',lock['cohort']).read_text())
    assert cohort['audit']['cross_library_edges']==0
    roster = json.loads(checked('private/roster.json', lock['roster']).read_text())
    frames = json.loads(checked('blind/frames.json', lock['frames']).read_text())
    assert frames.keys()==roster.keys()
    selected = {v['group']:v for v in roster.values() if v['db']=='real' and v['fold']==CFG['cohort']}
    assert len(selected)==12*(32+128)
    names = {v['category'] for v in selected.values()} - set(CFG['exclude'])
    products = sorted(names,key=lambda p:digest(CFG['rank_prefix']+p))
    assert len(products)==10 and not HELD.intersection(names)
    summary = json.loads(checked('real/summary.json', CFG['real_summary']).read_text())
    info = json.loads(checked('real/inventory/scan.json',summary['files']['inventory/scan.json']).read_text())
    fingerprints = cohort['audit']['fingerprints']
    pool = defaultdict(list)
    for line in checked('real/eligible.jsonl',fingerprints['real/eligible.jsonl']).read_text().splitlines():
        v=json.loads(line)
        if v['category'] in names:
            pool[v['category']].append(v)
    # Exclude both endpoints of published loose hits within A.
    screen=json.loads(checked('screen_real/summary.json',CFG['screen_summary']).read_text())
    avoid=set()
    with checked('screen_real/detail.csv',screen['detail']).open() as f:
        for row in csv.DictReader(f):
            if row['loose']=='True':
                for key in ('uid_a','uid_b'):
                    v=roster[row[key]]
                    if v['group'] in selected:
                        avoid.add(v['group'])
    assert Counter(selected[g]['category'] for g in avoid)=={'tape':2,'end_cap':2}
    return products,pool,selected,frames,avoid,info['categories'],fingerprints


def catalog(product, entry, pins):
    annotations = ROOT/'realiad_jsons'
    path = annotations/(product+'.json')
    assert file_sha256(path)==entry['index_sha256']
    views, masks, _ = real_annotations(path.read_bytes(), product, ROOT)
    key=f'real/inventory/{product}.jsonl'
    assert pins[key] == entry['source_sha256']
    inventory={}
    for line in checked(key,pins[key]).read_text().splitlines():
        x=json.loads(line)
        inventory[product+'/'+x['path']]=x
    assert set(inventory)==set(views)|masks
    groups=defaultdict(list)
    for v in views.values():
        v['object_id']=v['group'].removeprefix('real/')
        v['visibility']='normal' if v['object_code']=='OK' else 'visible' if v['label'] else 'invisible'
        groups[v['object_id']].append(v)
    _, held=assign_roles(groups,[p.stem for p in annotations.glob('*.json')],seed=42)
    assert set(held)==HELD
    return views,inventory


def transfer_hash(v):
    kind='positive' if v['positive'] else 'normal'
    return digest(f"E002/transfer/42/real/{v['category']}/{v['split']}/{kind}/{v['group']}")


def make(v, viewer, inventory, old, cohort, role, rank):
    member=viewer['image_member']
    src=inventory[member]
    assert viewer['group']==v['group'] and viewer['camera']=='C1'
    assert viewer['label']==int(v['positive']) and viewer['official_pool']==v['split']
    assert viewer['object_code']!='OK' or viewer['label']==0
    assert v['sha256']==src['sha256'] and v['rgb_sha256']==src['rgb_sha256']
    assert v['path']=='Real-IAD/realiad_1024/'+member
    mask=inventory[viewer['mask_member']] if v['mask'] else {}
    if v['mask']:
        assert v['mask']=='Real-IAD/realiad_1024/'+viewer['mask_member']
        assert old['mask_sha']==mask['sha256'] and mask['pixels']==v['pixels']>0
    assert (v['width'],v['height'])==(1024,1024)
    row=dict(id=digest(viewer['id']),source_id=viewer['id'],group=v['group'],product=v['category'],
             role=role,cohort=cohort,camera='C1',width=1024,height=1024,official_pool=v['split'],
             path=str(ROOT.parent/v['path']),label=int(v['positive']),tiny=0<400*v['pixels']<1024**2,
             file_sha256=src['sha256'],rgb_sha256=src['rgb_sha256'],rgb_schema='rgb_bytes',
             mask_path=str(ROOT.parent/v['mask']) if v['mask'] else None,mask_sha256=mask.get('sha256'),
             mask_pixels=v['pixels'],e003=viewer['role'],transfer_rank=rank,transfer_digest=transfer_hash(v),
             transfer_role=old['role'] if old else 'ref_reserved' if role=='ref' else 'unused_train')
    if old:
        assert row['tiny']==old['tiny']
    return row


def plan(product, cohort, values, selected, frames, avoid, views, inventory, excluded):
    strata=defaultdict(list)
    for v in values:
        strata[v['split'],v['positive']].append(v)
    assert len(strata)==3
    candidates=[]
    for (split,positive), group in sorted(strata.items()):
        for rank,v in enumerate(sorted(group,key=transfer_hash),1):
            if split=='test' and rank>64:
                continue
            kind=('query' if split=='test' else 'ref' if rank<=3 else 'cal' if rank<=35 else 'fit')
            old=selected.get(v['group'])
            if kind in ('query','cal'):
                assert old['role']==kind and all(old[k]==x for k,x in v.items())
                assert frames[old['uid']]['sha256']==v['sha256']
            else:
                assert not old
            if kind=='fit' and cohort=='transfer':
                continue
            view = views[v['path'].removeprefix('Real-IAD/realiad_1024/')]
            if view['role'] not in CFG[kind+'_e003'] or v['group'] in avoid:
                if kind!='fit':
                    excluded.append(dict(group=v['group'],kind=kind,cohort=cohort,
                                         e003=view['role'],loose_hit=v['group'] in avoid))
                continue
            role=kind if kind!='query' else ('dev' if cohort=='expand' else 'holdout')
            row=make(v,view,inventory,old,cohort,role,rank)
            row['p0_rank']=rank  # common sorting key, rank within E002 transfer pool
            candidates.append(row)
    fit=sorted((r for r in candidates if r['role']=='fit'),
               key=lambda r:digest(CFG['rank_prefix']+'fit/'+r['group']))
    nonfit=[r for r in candidates if r['role']!='fit']
    return nonfit+fit[:CFG['max_fit']]


def readback(row):
    assert row['cohort']=='expand'
    assert load_rgb(row).size==(1024,1024)
    if row['label']:
        assert file_sha256(row['mask_path'])==row['mask_sha256']


def main(out):
    assert __debug__
    p0=out.parents[1]/'manifest.jsonl'
    assert file_sha256(p0)==CFG['p0_manifest']
    products,pool,selected,frames,avoid,info,pins=inputs()
    stats,rows,excluded={},[],[]
    seen_src,seen_rgb=set(),set()
    for i,product in enumerate(products):
        cohort='expand' if i<CFG['expand'] else 'transfer'
        views,inventory=catalog(product,info[product],pins)
        for v in views.values():
            x=inventory[v['image_member']]
            assert x['sha256'] not in seen_src and x['rgb_sha256'] not in seen_rgb
            seen_src.add(x['sha256'])
            seen_rgb.add(x['rgb_sha256'])
        group=plan(product,cohort,pool[product],selected,frames,avoid,views,inventory,excluded)
        roles=Counter(v['role'] for v in group)
        assert not any(v['role']=='fit' and cohort=='transfer' for v in group)
        assert not any(v['e003']=='confirmation' for v in group)
        query=[v for v in group if v['role'] in {'dev','holdout'}]
        pos=sum(v['label'] for v in query)
        stats[product]=dict(cohort=cohort,ref=roles['ref'],fit=roles['fit'],cal=roles['cal'],
                            normal=len(query)-pos,anomaly=pos,tiny=sum(v['tiny'] for v in query))
        print(product,stats[product],flush=True)
        group.sort(key=lambda v:(('ref','fit','dev','cal','holdout').index(v['role']),v['label'],v['p0_rank']))
        rows.extend(group)
    assert len(rows)+len(excluded)==1630+sum(v['role']=='fit' for v in rows)
    for key in ('id','path','group','file_sha256','rgb_sha256'):
        assert len({v[key] for v in rows})==len(rows)
    for key in ('group','file_sha256','id'):
        assert not {v[key] for v in rows}.intersection(json.loads(line)[key] for line in p0.read_text().splitlines())
    dev=[v for v in rows if v['cohort']=='expand']
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(readback,dev))
    # Exercise the legacy RGB contract without opening any reserved items.
    first=json.loads(p0.read_text().splitlines()[0])
    assert first['role']=='ref' and load_rgb(first).size==(1024,1024)
    summary=dict(products=stats,source=str(BASE),checked_views=len(seen_src),groups=len(rows),
                 decoded_expand=len(dev),decoded_transfer=0,excluded=len(excluded),
                 loose_hits=sum(v['loose_hit'] for v in excluded),
                 excluded_e003_confirmation=sum(v['e003']=='confirmation' for v in excluded),
                 manifest_sha256=write(out/'extension.jsonl',rows),
                 exclusions_sha256=write(out/'exclusions.jsonl',excluded))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary['manifest_sha256'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
