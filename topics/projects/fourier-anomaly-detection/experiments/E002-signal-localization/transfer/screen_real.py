"""Independent Real-IAD input screen, with frozen E002 RGB inputs only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from itertools import combinations
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from . import overlap as o

ARMS='LMHN'
KEYS=('uid','db','category','fold','role','sha256','rgb_sha256','width','height','path','group')
ROOT=Path(os.environ.get('T',''))
OUT=ROOT/'screen_real'


def load(path,h=None):
    if h is not None:
        assert o.filehash(path)==h
    return json.loads(path.read_bytes())


def inputs():
    meta=load(ROOT/'meta/cohort.json')
    roster=load(ROOT/'private/roster.json',meta['roster'])
    frames=load(ROOT/'blind/frames.json',meta['frames'])
    assert len(roster)==meta['inputs']==10105 and roster.keys()==frames.keys()
    rows=[]
    for u,item in roster.items():
        r={k:item[k] for k in KEYS}
        f=frames[u]
        assert len(u)==64 and set(u)<=set('0123456789abcdef') and u==r['uid']==f['uid']
        assert all(r[k]==f[k] for k in ['sha256','width','height'])
        assert r['role'] in ('cal','query') and r['fold'] in ('A','B','C')
        assert r['db']=='real' or r['fold']=='C'
        assert set(f['arms'])==set(ARMS) and f['arms']['N']==dict(size=[r['width'],r['height']],effective=f['rgb'])
        rows.append(r)
    rows.sort(key=lambda r:(r['db']!='real',r['db'],r['fold'],r['category'],r['role'],r['uid']))
    assert len({r['path'] for r in rows})==len(rows)
    assert sum(r['db']=='real' for r in rows)==4320
    assert Counter(v[0] for v in {(r['db'],r['category']) for r in rows})==dict(real=27,ad=15,visa=12,ksdd2=1)
    return rows,frames


def relation(a,b):
    if a['db']!=b['db']:
        return 'cross_db'
    if a['category']!=b['category']:
        return 'cross_product'
    return 'same_product'


def scope(a,b):
    return '/'.join([relation(a,b),'-'.join(sorted([a['fold'],b['fold']])),
                     '-'.join(sorted([a['role'],b['role']]))])


def hashes(rows,frames):
    """All UID pairs, including collisions across two different sampling arms."""
    seen=defaultdict(list)
    levels=Counter()
    for i,r in enumerate(rows):
        for arm,f in frames[r['uid']]['arms'].items():
            h=f['effective']
            assert len(h)==64 and set(h)<=set('0123456789abcdef')
            seen[h].append((i,arm))
    edges=[]
    for bucket in seen.values():
        levels.update({arm:1 for _,arm in bucket})
        for (p,s),(q,t) in combinations(bucket,2):
            if p!=q:
                edges.append(dict(uid_a=rows[p]['uid'],uid_b=rows[q]['uid'],arm_a=s,arm_b=t,
                                  scope=scope(rows[p],rows[q])))
    return dict(distinct_per_arm=levels,distinct_all=len(seen),different_uid_hits=len(edges),
                same_uid_reuse=sum(len(v)-1 for v in seen.values() if len(set(i for i,_ in v))==1)),edges


def raw(r):
    data=(ROOT/'rgb'/(r['uid']+'.img')).read_bytes()
    assert o.digest(data)==r['sha256']
    return data


def picture(r):
    with Image.open(io.BytesIO(raw(r))) as im:
        rgb=im.convert('RGB')
    assert rgb.size==(r['width'],r['height']) and o.digest(rgb.tobytes())==r['rgb_sha256']
    return rgb


def decode(r):
    if r['db']=='real':
        return o.signatures(picture(r))
    raw(r)
    return None


def scan():
    rows,frames=inputs()
    state,edges=hashes(rows,frames)
    o.save_csv(OUT/'effective.csv',edges,['uid_a','uid_b','arm_a','arm_b','scope'])
    identical=o.exact(rows)
    o.save_csv(OUT/'exact.csv',[dict(uid_a=rows[i]['uid'],uid_b=rows[j]['uid'],reason=why)
                for (i,j),why in identical.items()],['uid_a','uid_b','reason'])
    print('all arms',state,'original duplicates',len(identical),flush=True)
    source=ROOT/'overlap'
    metadata=load(source/'scan.json')
    assert metadata['files']['images.jsonl']==load(ROOT/'meta/cohort.json')['audit']['fingerprints']['overlap/images.jsonl']
    for name in ['images.jsonl','gray128.u8']:
        assert o.filehash(source/name)==metadata['files'][name]
    old={r['path']:(i,r) for i,r in enumerate(map(json.loads,(source/'images.jsonl').read_bytes().splitlines()))}
    assert len(old)==metadata['images']
    thumb=np.memmap(source/'gray128.u8',dtype=np.uint8,mode='r').reshape(len(old),128,128)
    fingerprints=[]
    with ProcessPoolExecutor(max_workers=3) as pool,(OUT/'gray.u8').open('xb') as stream:
        for n,(r,item) in enumerate(zip(rows,pool.map(decode,rows,chunksize=8),strict=True),1):
            if item is None:
                i,v=old[r['path']]
                assert all(r[k]==v[k] for k in ('sha256','rgb_sha256','width','height'))
                h,pix=v['phash'],thumb[i].tobytes()
            else:
                h,pix=item
            fingerprints.append([r['uid'],h])
            stream.write(pix)
            if n%1000==0:
                print(n,'verified',flush=True)
    o.save(OUT/'uids.json',fingerprints)
    info=dict(effective=state,exact=len(identical),cohort=o.filehash(ROOT/'meta/cohort.json'),
              scan=o.filehash(source/'scan.json'),overlap=o.filehash(Path(o.__file__)),
              rows=Counter(r['db']+'/'+r['fold']+'/'+r['role'] for r in rows),
              files={k:o.filehash(OUT/k) for k in ['effective.csv','exact.csv','gray.u8','uids.json']})
    o.save(OUT/'inputs.json',info)
    print('verified',len(rows),info['rows'])



def partitions(rows):
    """Group adjacent images for exact role, product and fold denominators."""
    members=defaultdict(list)
    for i,r in enumerate(rows):
        members[tuple(r[k] for k in ('db','fold','category','role'))].append(i)
    blocks=[]
    for ids in members.values():
        assert ids==list(range(ids[0],ids[-1]+1))
        for start in range(ids[0],ids[-1]+1,256):
            blocks.append(slice(start,min(start+256,ids[-1]+1)))
    return blocks


def coarse(rows,hashes,gray):
    """Same retrieval as overlap.coarse, taking only pairs with a Real-IAD endpoint."""
    low=o.means(gray,8)
    medium=o.means(gray,32)
    dims=np.array([(r['width'],r['height']) for r in rows],np.int64)
    blocks=partitions(rows)
    report=defaultdict(Counter)
    finalists=[]
    for i,u in enumerate(blocks):
        a=rows[u.start]
        if a['db']!='real':
            break
        for v in blocks[i:]:
            b=rows[v.start]
            key=scope(a,b)
            tally=report[key]
            hd,sq=o.pair_masks(hashes[u],hashes[v],low[u],low[v])
            valid=(hd<=12)|(sq<=256)
            tally['pairs']+=hd.size
            if u==v:
                valid=np.triu(valid,1)
                tally['pairs']-=len(hd)*(len(hd)+1)//2
            p,q=np.nonzero(valid)
            tally['retrieved']+=len(p)
            if not len(p):
                continue
            h=hd[p,q]
            p+=u.start
            q+=v.start
            x=dims[p,0]*dims[q,1]
            y=dims[p,1]*dims[q,0]
            match=np.flatnonzero(abs(x-y)*40<=np.minimum(x,y))
            tally['aspect']+=len(match)
            for s in range(0,len(match),512):
                k=match[s:s+512]
                d=medium[p[k]]-medium[q[k]]
                k=k[np.mean(d*d,axis=1)<=25]
                tally['gray32']+=len(k)
                for t in range(0,len(k),128):
                    w=k[t:t+128]
                    diff=gray[p[w]].astype(np.float32)-gray[q[w]]
                    mse=np.mean(diff*diff,axis=(1,2),dtype=np.float64)
                    for l in np.flatnonzero(mse<=16):
                        j=w[l]
                        finalists.append((int(p[j]),int(q[j]),int(h[j]),float(np.sqrt(mse[l]))))
                        tally['gray128']+=1
    count=sum(r['db']=='real' for r in rows)
    assert sum(v['pairs'] for v in report.values())==count*(len(rows)-count)+count*(count-1)//2
    return dict(report),finalists


def order(rows,rec):
    i,j=rec[:2]
    a,b=rows[i],rows[j]
    return (a['fold']==b['fold'],relation(a,b)=='same_product',a['role']==b['role'],i,j)


def check():
    rows,frames=inputs()
    info=load(OUT/'inputs.json')
    assert info['cohort']==o.filehash(ROOT/'meta/cohort.json')
    assert info['overlap']==o.filehash(Path(o.__file__))
    for k,h in info['files'].items():
        assert o.filehash(OUT/k)==h
    fingerprints=load(OUT/'uids.json')
    assert [r['uid'] for r in rows]==[u for u,h in fingerprints]
    assert info['exact']==0 and hashes(rows,frames)[0]==info['effective']
    gray=np.memmap(OUT/'gray.u8',dtype=np.uint8,mode='r').reshape(len(rows),128,128)
    hashes64=np.array([int(h,16) for _,h in fingerprints],dtype=np.uint64)
    report,finalists=coarse(rows,hashes64,gray)
    print('tested',sum(v['pairs'] for v in report.values()),'refine',len(finalists),
          dict(Counter(scope(rows[i],rows[j]) for i,j,_,_ in finalists)),flush=True)

    @lru_cache(maxsize=164)
    def fine(i):
        return o.precise(picture(rows[i]))

    totals=Counter()
    involved={level:set() for level in o.GATES}
    products=defaultdict(Counter)
    columns=['uid_a','uid_b','scope','db_b','product_a','product_b','same_group',
             'hamming','gray128','aspect','rgb256','tile','cosine',*o.GATES]
    with (OUT/'detail.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,lineterminator='\n')
        writer.writeheader()
        for n,(i,j,h,rms) in enumerate(sorted(finalists,key=lambda f:order(rows,f)),1):
            a,b=rows[i],rows[j]
            assert a['db']=='real' and i<j
            key=scope(a,b)
            rgb,tile,cos=o.compare_detail(fine(i),fine(j))
            ratio=o.size_ratio(a,b)
            flags=o.assess(ratio,rms,rgb,tile,cos)
            assert flags['strict']<=flags['isolate']<=flags['loose']
            writer.writerow(dict(uid_a=a['uid'],uid_b=b['uid'],scope=key,db_b=b['db'],
                product_a=a['category'],product_b=b['category'],same_group=a['group']==b['group'],
                hamming=h,gray128=rms,aspect=ratio,rgb256=rgb,tile=tile,cosine=cos,**flags))
            for level,match in flags.items():
                if match:
                    report[key][level]+=1
                    totals[level]+=1
                    involved[level].update((i,j))
                    products[a['category']+'/'+b['db']+'/'+b['category']+'/'+key][level]+=1
            if n%5000==0:
                print(n,dict(totals),flush=True)
    index=dict(code=o.filehash(Path(__file__)),inputs=o.filehash(OUT/'inputs.json'),
               detail=o.filehash(OUT/'detail.csv'),pairs=sum(v['pairs'] for v in report.values()),
               gates=o.GATES,counts=report,products=products,finalists=len(finalists),
               matches={g:totals[g] for g in o.GATES},unique={g:len(ids) for g,ids in involved.items()})
    o.save(OUT/'summary.json',index)
    print('matches',index['matches'],'involved UIDs',index['unique'],flush=True)


if __name__=='__main__':
    assert __debug__ and not os.getenv('CUDA_VISIBLE_DEVICES')
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('scan','check'))
    args=parser.parse_args()
    if args.action=='scan':
        scan()
    else:
        check()
