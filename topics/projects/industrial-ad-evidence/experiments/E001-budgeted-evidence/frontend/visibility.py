"""Diagnostic C1-invisible matching. Never include these objects in a false-positive count."""
from collections import defaultdict,Counter
from datetime import datetime
import os,json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from common import OUT,ROOT,PRODUCTS,EXPAND,P0_SHA,P1_SHA,read_jsonl,save
from frontend.probe import EXTRA

# Reuse the snapshot's roles modules and the committed baseline's data parsers.
project=Path(os.environ['IED_EXP']).parents[2]
sys.path[:0]=[str(Path(__file__).parents[1]/'roles'),
              str(project/'fourier-anomaly-detection/experiments/E001-resolution-sensitivity'),
              str(project/'efficient-industrial-vtc/experiments/E003-real-iad-scorer')]
from build import AUDIT,PIN,metadata,digest,write
from identity import IMAGES,file_sha256
from extension import catalog,inputs


def delta(v):
    return datetime.strptime(v['capture_timestamp'],'%Y%m%d%H%M%S')


def main():
    occupied=set()
    dev={}
    hashes={'manifest':P0_SHA,'extension':P1_SHA,'extra':EXTRA}
    for domain,expected in hashes.items():
        path=ROOT/'roles'/(domain+'.jsonl')
        assert file_sha256(path)==expected
        for v in read_jsonl(path):
            assert v['group'] not in occupied
            occupied.add(v['group'])
            if v['role']=='dev' and v['label']:
                assert v['product'] in PRODUCTS+EXPAND
                dev[v['group']]=v
    assert len(dev)==275
    _,pool,selected,_,_,entries,pins=inputs()
    assert file_sha256(AUDIT/'sources.json')==PIN
    source=json.loads((AUDIT/'sources.json').read_text())
    results=[]
    report={}
    unmatched=[]
    for p in PRODUCTS+EXPAND:
        orig=p in PRODUCTS
        if orig:
            rows=metadata(p,source)
        else:
            views,inv=catalog(p,entries[p],pins)
            rows=list(views.values())
            for v in rows:
                item=inv[v['image_member']]
                v.update(e003=v['role'],file_sha256=item['sha256'],rgb_sha256=item['rgb_sha256'],
                         mask_pixels=inv[v['mask_member']]['pixels'] if v['mask_member'] else 0)
        # P1b audited SHA-256 and same-size RGB uniqueness over all 12 products and cameras.
        groups=defaultdict(list)
        for v in rows:
            groups[v['group']].append(v)
        pos,hidden=defaultdict(list),defaultdict(list)
        excluded=Counter()
        for g,views in sorted(groups.items()):
            main,=[r for r in views if r['camera']=='C1']
            code=main['object_code']
            if code=='OK':
                continue
            assert {r['official_pool'] for r in views}=={'test'}
            assert len(views)==5 and len({r['e003'] for r in views})==1
            if g in dev:
                assert dev[g]['id']==digest(main['id']) and dev[g]['file_sha256']==main['file_sha256']
                assert main['mask_pixels'] and main['label']==1
                pos[code].append(main)
                continue
            if main['label'] or main['view_code']!='OK' or main['mask_member'] is not None:
                continue
            if not any(r['mask_pixels']>0 and r['label'] for r in views):
                excluded['no_visible_sibling']+=1
                continue
            if any(r['mask_member'] and not r['mask_pixels'] for r in views):
                excluded['empty_sibling_mask']+=1
                continue
            if main['e003'] not in {'train','design'}:
                excluded['e003_'+main['e003']]+=1
                continue
            assert g not in occupied and g not in selected
            if not orig:
                assert g not in {r['group'] for r in pool[p]}
            hidden[code].append(main)
        gaps=[]
        counts={}
        for code in sorted(pos.keys()|hidden.keys()):
            a,b=pos[code],hidden[code]
            costs=np.empty((len(a),len(b)),dtype=np.int64)
            for i,left in enumerate(a):
                for j,right in enumerate(b):
                    costs[i,j]=abs(int((delta(left)-delta(right)).total_seconds()))
            ix,jx=linear_sum_assignment(costs)
            counts[code]=dict(dev=len(a),eligible=len(b),paired=len(ix))
            unmatched.extend(dev[v['group']]['id'] for i,v in enumerate(a) if i not in ix)
            for i,j in zip(ix,jx,strict=True):
                target=dev[a[i]['group']]
                v=b[j]
                dt=int(costs[i,j])
                gaps.append(dt)
                results.append(dict(id=digest(v['id']),source_id=v['id'],group=v['group'],product=p,
                    cohort='initial' if orig else 'expand',role='hidden',official_pool='test',e003=v['e003'],
                    camera='C1',width=1024,height=1024,view_code='OK',path=str(IMAGES/v['image_member']),
                    file_sha256=v['file_sha256'],rgb_sha256=v['rgb_sha256'],
                    rgb_schema='size_and_rgb' if orig else 'rgb_bytes',label=0,tiny=False,mask_path=None,
                    mask_pixels=0,mask_sha256=None,matched_id=target['id'],time_gap=dt,type=code,
                    signed_gap_s=int((delta(v)-delta(a[i])).total_seconds()),object_anomalous=True))
        stats=dict(paired=len(gaps),dev=sum(map(len,pos.values())),eligible=sum(map(len,hidden.values())),
                   by_type=counts,excluded=excluded)
        if gaps:
            stats.update(gap_s=np.percentile(gaps,[0,50,95,100]).tolist(),within_300=sum(d<=300 for d in gaps))
        report[p]=stats
        print(p,stats,flush=True)
    assert len(unmatched)+len(results)==len(dev)
    for key in ('matched_id','id','group','file_sha256','rgb_sha256'):
        assert len({v[key] for v in results})==len(results)
    assert not occupied.intersection(v['group'] for v in results)
    assert set(unmatched)|{v['matched_id'] for v in results} == {r['id'] for r in dev.values()}
    save('unmatched.json',unmatched)
    save('summary.json',dict(products=report,parents=hashes,n=len(results),unmatched=len(unmatched),
         sha256=write(OUT/'visibility.jsonl',results),time_units='seconds',rasters_opened=0))


if __name__=='__main__':
    main()
