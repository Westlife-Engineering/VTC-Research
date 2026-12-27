"""P1c. Take ranks 9–24 of the exact audited P1b eligible pool. No pixels."""
from pathlib import Path
import json,sys,os
from common import ROOT,OUT,P0_SHA,P1_SHA,PRODUCTS,EXPAND,read_jsonl,save

project=Path(os.environ['IED_EXP']).parents[2]
sys.path[:0]=[str(project/'fourier-anomaly-detection/experiments/E001-resolution-sensitivity'),
              str(project/'efficient-industrial-vtc/experiments/E003-real-iad-scorer')]
from identity import file_sha256,IMAGES
from extra import original_support,extension_support,inputs,checked,write,digest,SALT

BANK='20261226T200118Z-gpu39-14a08bd537714155a302a82f726c5737'
AUDIT_SHA='f26dad77f22a6b7b6d332493d3100786027b05463fa6583ebac89fa84eaa831c'
HASHES=dict(manifest=P0_SHA,extension=P1_SHA,
            extra='7c89dfaf7ec3d2bbb6cef81b4c7b21d83e20ddc1d4dec3da6502ed79486c54ad',
            visibility='33094bfcf396128064c1fe5135ef897a00797b54ec39b4d01d301f3d0c8eb75a')


def main():
    audit=ROOT/'roles'/BANK/'a1/audit.jsonl'
    assert file_sha256(audit)==AUDIT_SHA
    old=read_jsonl(audit)
    records={}
    for name,pin in HASHES.items():
        path=ROOT/'roles'/(name+'.jsonl')
        assert file_sha256(path)==pin
        records[name]=read_jsonl(path)
    prior={}
    products,pool,selected,_,_,entries,pins=inputs()
    for v in read_jsonl(checked('private/past.jsonl',pins['private/past.jsonl'])):
        key=v['path'].removeprefix('Real-IAD/realiad_1024/')
        if key.split('/')[0] in PRODUCTS:
            prior[key]=v
    before=[v for s in records.values() for v in s]
    occupied={v['group'] for v in before}
    chosen=[]
    stats={}
    for p in [*PRODUCTS,*products]:
        cohort='initial' if p in PRODUCTS else 'expand' if p in EXPAND else 'transfer'
        if p in PRODUCTS:
            rows,inventory,train,cut=original_support(p,prior)
        else:
            rows,inventory,train,cut=extension_support(p,pool,selected,entries,pins)
        candidates=sorted([v for v in old if v['decision']=='eligible' and v['product']==p],
                          key=lambda v:digest(SALT+v['group']))
        assert len(candidates)>=24
        assert [v['group'] for v in candidates[:8]]==[v['group'] for v in records['extra'] if v['product']==p]
        for rank,item in enumerate(candidates[8:24],9):
            group=item['group']
            v=train[item['rank']-1]
            assert v['group']==group and item['rank']>cut and group not in occupied
            assert v['camera']=='C1' and group not in selected
            siblings=[w for w in rows if w['group']==group]
            assert len(siblings)==5 and all(w['e003']=='train' and w['official_pool']=='train'
                and w['label']==0 and w['object_code']=='OK' and not w['mask_member'] for w in siblings)
            src=inventory[v['image_member']]
            chosen.append(dict(id=digest(v['id']),source_id=v['id'],group=group,product=p,
                cohort=cohort,role='trainfit',camera='C1',official_pool='train',e003=v['e003'],
                p0_rank=rank,extra_digest=digest(SALT+group),old_pool_rank=item['rank'],
                path=str(IMAGES/v['image_member']),width=1024,height=1024,label=0,tiny=False,
                mask_path=None,mask_pixels=0,mask_sha256=None,file_sha256=src['sha256'],
                rgb_sha256=src['rgb_sha256'],rgb_schema='rgb_bytes'))
        stats[p]=dict(cohort=cohort,n=16,eligible=len(candidates))
    assert len(chosen)==192
    for key in ('id','group','file_sha256','rgb_sha256'):
        values={v[key] for v in chosen}
        assert len(values)==192 and not values.intersection(v[key] for v in before)
    save('summary.json',dict(sha256=write(OUT/'trainfit.jsonl',chosen),n=len(chosen),
                             source_audit=AUDIT_SHA,previous=HASHES,products=stats,pixels_opened=0))


if __name__=='__main__':
    main()
