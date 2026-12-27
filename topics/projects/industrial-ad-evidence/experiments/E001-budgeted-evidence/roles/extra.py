"""P1b, deterministic equal-size reference bank. Audit only previously locked metadata."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

from identity import ROOT, P0, PRODUCTS, HELD, IMAGES, file_sha256
from build import AUDIT, PIN, digest, metadata, write
from extension import inputs, checked, catalog, transfer_hash, CFG

SALT = 'IED/E001/extra/42/'
LIMIT = 8
P1 = 'd31479a0e57fbef62bb29b88033ef97bb3680322cf69e38aab4fbb455493b750'


def original_support(product, prior):
    lock = AUDIT/'sources.json'
    assert file_sha256(lock)==PIN
    rows=metadata(product,json.loads(lock.read_text()))
    inventory={}
    for v in rows:
        src=prior[v['image_member']]
        assert src['sha256']==v['file_sha256']
        inventory[v['image_member']]=src
    train=[v for v in rows if v['camera']=='C1' and v['official_pool']=='train']
    train.sort(key=lambda v:digest(f"E001/42/real/{product}/train/normal/{v['group']}"))
    # Additional E002 bank ranks 36..48 are absent from the original P0 roles.
    path=P0.parent/'E002-signal-localization/results/migration/dev-inputs.csv'
    with path.open() as stream:
        by_role={v['role']:v for v in csv.DictReader(stream) if v['db']=='real' and v['category']==product}
    for role,sub in [('bank',train[:3]+train[35:48]),('cal',train[3:35])]:
        hashes=[v['rgb_sha256'] for v in sub]
        assert digest(json.dumps(hashes,separators=(',',':')))==by_role[role]['N_sha256']
    return rows,inventory,train,48


def extension_support(product, pool, selected, entries, pins):
    views,inventory=catalog(product,entries[product],pins)
    rows=list(views.values())
    for v in rows:
        v['e003']=v['role']
    train=sorted((v for v in pool[product] if v['split']=='train'),key=transfer_hash)
    assert {v['group'] for v in train[3:35]}=={g for g,v in selected.items()
         if v['category']==product and v['role']=='cal'}
    assert not any(v['group'] in selected for v in train[:3]+train[35:])
    normal=[views[v['path'].removeprefix('Real-IAD/realiad_1024/')] for v in train]
    assert len(normal)==sum(v['camera']=='C1' and v['official_pool']=='train' for v in rows)
    return rows,inventory,normal,35


def main(out):
    assert __debug__
    root=out.parents[1]
    occupied={}
    for name,sha in [('manifest.jsonl',CFG['p0_manifest']),('extension.jsonl',P1)]:
        assert file_sha256(root/name)==sha
        for line in (root/name).read_text().splitlines():
            v=json.loads(line)
            assert v['group'] not in occupied
            occupied[v['group']]=v['role']
    products,pool,selected,_,_,entries,pins=inputs()
    prior={}
    for line in checked('private/past.jsonl',pins['private/past.jsonl']).read_text().splitlines():
        v=json.loads(line)
        member=v['path'].removeprefix('Real-IAD/realiad_1024/')
        if member.split('/')[0] in PRODUCTS:
            prior[member]=v
    cross=defaultdict(set)
    keep, audit, stats = [], [], {}
    for product in [*PRODUCTS,*products]:
        assert product not in HELD
        if product in PRODUCTS:
            rows,inventory,train,cut=original_support(product,prior)
            cohort='initial'
        else:
            rows,inventory,train,cut=extension_support(product,pool,selected,entries,pins)
            cohort='expand' if product in products[:CFG['expand']] else 'transfer'
        siblings=defaultdict(list)
        for v in rows:
            siblings[v['group']].append(v)
            item=inventory[v['image_member']]
            for h in ('sha256','rgb_sha256'):
                assert item[h] not in cross[h]
                cross[h].add(item[h])
        valid=[]
        counts=Counter()
        for rank,v in enumerate(train,1):
            group=v['group']
            assert len(siblings[group])==5 and all(
                w['official_pool']=='train' and w['label']==0 and w['object_code']=='OK'
                and w['e003']==v['e003'] and not w['mask_member'] for w in siblings[group])
            reason=('previous_support' if rank<=cut else 'e003_'+v['e003'] if v['e003']!='train'
                    else 'current_'+occupied[group] if group in occupied else 'eligible')
            if reason=='eligible':
                assert group not in selected and v['camera']=='C1'
                valid.append((digest(SALT+group),rank,v))
            counts[reason]+=1
            audit.append(dict(product=product,group=group,rank=rank,decision=reason))
        chosen=sorted(valid)[:LIMIT]
        for i,(key,rank,v) in enumerate(chosen,1):
            item=inventory[v['image_member']]
            keep.append(dict(id=digest(v['id']),source_id=v['id'],group=v['group'],product=product,
                 cohort=cohort,role='extra',camera='C1',official_pool='train',e003=v['e003'],
                 p0_rank=i,extra_digest=key,old_pool_rank=rank,path=str(IMAGES/v['image_member']),
                 width=1024,height=1024,label=0,tiny=False,mask_path=None,mask_pixels=0,mask_sha256=None,
                 file_sha256=item['sha256'],rgb_sha256=item['rgb_sha256'],rgb_schema='rgb_bytes'))
        stats[product]=dict(cohort=cohort,selected=len(chosen),pool=len(train),counts=counts)
        print(product,len(train),len(valid),len(chosen),flush=True)
    assert len(stats)==12 and len(keep)==len({x['group'] for x in keep})
    assert not set(occupied).intersection(v['group'] for v in keep)
    assert len(cross['sha256'])==len(cross['rgb_sha256'])==60290
    summary=dict(products=stats,views=len(cross['sha256']),groups=len(keep),pixels_opened=0,
                 rank_prefix=SALT,limit=LIMIT,manifest_sha256=write(out/'extra.jsonl',keep),
                 audit_sha256=write(out/'audit.jsonl',audit))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary['manifest_sha256'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
