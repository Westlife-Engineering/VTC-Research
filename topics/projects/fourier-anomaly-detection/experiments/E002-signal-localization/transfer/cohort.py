"""External E002 cohorts. Only labels and source files, never operator output."""
import csv
import hashlib
import hmac
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path

from PIL import Image

from fad.geometry import geometry
from signalops.prepare import uid_key
from signalops.provenance import ROOT, HERE, ARMS, digest, sha, write, read, checked, canonical
from redistribution.space import guard
from .history import DB

P = ROOT/'private'
META = ROOT/'meta'
BASE = 'E002/transfer/42/'
SHORT = {'VisA':'visa','KSDD2':'ksdd2','MVTec-AD':'ad','MVTec-AD-2':'old'}
EXPECTED = {'VisA':10821,'KSDD2':3336,'MVTec-AD':5354,'MVTec-AD-2':8004}


def lines(file):
    with file.open('rb') as f:
        for line in f:
            yield json.loads(line)


def listing(file):
    with file.open(newline='') as f:
        return list(csv.DictReader(f))


def save_csv(file, rows):
    assert rows
    with file.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def salted(text):
    return hashlib.sha256((BASE+text).encode()).hexdigest()


def partition(counts):
    assert len(counts)==27
    ordered = sorted(counts,key=lambda c:(counts[c],salted(c)))
    stages = {}
    for i in range(9):
        layer = sorted(ordered[3*i:3*i+3],key=salted)
        for c,role in zip(layer, 'AAC' if i%3==2 else 'ABC',strict=True):
            stages[c]=role
    assert Counter(stages.values())==dict(A=12,B=6,C=9)
    return stages


class Components:
    def __init__(self):
        self.parent = {}

    def root(self,x):
        p = self.parent
        trail = []
        while x in p:
            trail.append(x)
            x=p[x]
        for y in trail:
            p[y]=x
        return x

    def link(self,x,y):
        x,y=self.root(x),self.root(y)
        if x!=y:
            self.parent[max(x,y)]=min(x,y)


def external(dbrow, visa):
    r = {k:v for k,v in dbrow.items() if k!='phash'}
    r['db'] = SHORT[r['db']]
    p = Path(r['path'])
    mask = None
    if r['db']=='ad' and r['split']=='test' and p.parent.name!='good':
        mask = (p.parents[2]/'ground_truth'/p.parent.name/(p.stem+'_mask.png')).as_posix()
    elif r['db']=='visa':
        item=visa[r['path']]
        assert r['category']==item['object'] and r['split']==item['split']
        assert (item['label']=='anomaly')==bool(item['mask'])
        if item['mask']:
            mask='VisA/'+item['mask']
    elif r['db']=='ksdd2':
        mask=p.with_name(p.name.replace(' (copy)','').replace('.png','_GT.png')).as_posix()
        if ' (copy)' in p.name:
            assert sha(DB/mask)==sha((DB/p).with_name(p.name.replace(' (copy)','_GT (copy)')))
    return dict(r,mask=mask,positive=None,group=r['path'])


def label(row):
    if not row['mask']:
        assert row.get('positive') in (None,False)
        return dict(row,positive=False,mask_sha=None,pixels=0,tiny=False)
    path=DB/row['mask']
    assert not path.is_symlink() and path.resolve().is_relative_to(DB)
    b=path.read_bytes()
    with Image.open(BytesIO(b)) as im:
        assert im.format=='PNG' and im.mode in ('1','L','P') and im.n_frames==1
        assert im.size==(row['width'],row['height']) and im.getexif().get(274,1)==1
        pixels=im.width*im.height-im.histogram()[0]
    positive=pixels>0
    assert positive or row['db']=='ksdd2',row['mask']
    assert pixels<row['width']*row['height']
    assert row.get('positive') in (None,positive) and row.get('pixels',pixels)==pixels
    return dict(row,positive=positive,mask_sha=hashlib.sha256(b).hexdigest(),
                pixels=pixels,tiny=0<400*pixels<row['width']*row['height'])


def exact(identity,first,edges,db,group):
    """Link identical files/pixels with an earlier product, even via a non-C1 view."""
    for kind,key in [('raw',identity['sha256']),('rgb',(identity['width'],identity['height'],identity['rgb_sha256']))]:
        old=first.setdefault((kind,key),(db,group))
        if old!=(db,group):
            edges.add((old[0],old[1],db,group,kind))


def inventory():
    over,real=ROOT/'overlap',ROOT/'real'
    index=DB/'VisA/split_csv/1cls.csv'
    visa={'VisA/'+row['image']:row for row in listing(index)}
    items=list(lines(over/'images.jsonl'))
    assert Counter(r['db'] for r in items)==EXPECTED
    assert len({v['path'] for v in items})==len(items)
    allpaths={v['path'] for v in items}
    c=Components()
    archive,edges,targets,excluded={},set(),[],[]
    historical=set()
    for raw in items:
        row=external(raw,visa)
        p=row['path']
        exact(row,archive,edges,row['db'],p)
        if row['db']=='old':
            historical.add(p)
        elif ' (copy).' in p:
            assert row['db']=='ksdd2'
            other=p.replace(' (copy)','')
            assert other in allpaths and sha(DB/other)==row['sha256']
            excluded.append(dict(path=p,reason='redundant-train-copy'))
        else:
            targets.append(row)
    for x in listing(over/'links.csv'):
        assert x['path_a'] in allpaths and x['path_b'] in allpaths
        c.link(x['path_a'],x['path_b'])
    # Apply the looser screen to grouping only, without labelling these confirmed copies.
    for x in listing(over/'fine.csv'):
        if x['loose']=='True':
            assert x['path_a'] in allpaths and x['path_b'] in allpaths
            c.link(x['path_a'],x['path_b'])
    pair=[f'VisA/candle/Data/Images/Anomaly/{k:03d}.JPG' for k in [15,16]]
    assert set(pair)<=allpaths
    c.link(*pair)
    old=read(META/'past.json')
    for r in lines(checked(P/'past.jsonl',old['sha256'])):
        exact(r,archive,edges,'oldreal',r['path'])
        historical.add(r['path'])
    files=sorted((real/'inventory').glob('*.jsonl'))
    assert len(files)==27
    masks={}
    for f in files:
        checked(f,read(f.with_suffix('.json'))['source_sha256'])
        for v in lines(f):
            assert 'error' not in v
            if v['path'].endswith('.png'):
                masks['Real-IAD/realiad_1024/'+f.stem+'/'+v['path']]=v['sha256']
                continue
            group='real/'+f.stem+'/'+str(Path(v['path']).parent)
            exact(dict(v,width=1024,height=1024),archive,edges,'real',group)
    blocked=set()
    for db,a,db2,b,kind in sorted(edges):
        c.link(a,b)
        if 'real' in (db,db2) and (db!=db2 or a!=b):
            blocked.update([a,b])
    if edges:
        save_csv(P/'identical.csv',[dict(db=db,group=a,other_db=e,other_group=b,kind=k) for db,a,e,b,k in sorted(edges)])
    eligible=list(lines(real/'eligible.jsonl'))
    assert len({v['group'] for v in eligible})==len(eligible)
    targets.extend(dict(r,db='real') for r in eligible)
    blocks={c.root(s) for s in blocked|historical}
    grouped=defaultdict(list)
    with ProcessPoolExecutor(8) as pool:
        for x in pool.map(label,targets,chunksize=32):
            if x['db']=='real' and x['mask']:
                assert masks[x['mask']]==x['mask_sha']
            grouped[c.root(x['group'])].append(x)
    kept=[]
    for component,rows in sorted(grouped.items()):
        identities={(r['db'],r['category'],r['split'],r['positive']) for r in rows}
        if component in blocks or len(identities)!=1:
            why='overlap-history-or-real' if component in blocks else 'split-product-or-label-conflict'
            excluded.extend(dict(path=r['path'],reason=why) for r in rows)
            continue
        unique={}
        for r in sorted(rows,key=lambda r:r['path']):
            identity=(r['width'],r['height'],r['rgb_sha256'])
            if identity in unique:
                assert unique[identity]['mask_sha']==r['mask_sha'],'conflicting masks for identical image'
                excluded.append(dict(path=r['path'],reason='same-pixels-same-mask'))
                continue
            unique[identity]=r
            kept.append(dict(r,group=component))
    assert len(kept)+len(excluded)==len(targets)+1
    assert sum(' (copy).' in v['path'] for v in excluded)==1
    if excluded:
        save_csv(P/'quarantine.csv',excluded)
    sources=[over/'images.jsonl',over/'links.csv',over/'fine.csv',P/'past.jsonl',real/'eligible.jsonl',*files]
    return kept,dict(fingerprints={f.relative_to(ROOT).as_posix():sha(f) for f in sources},
                     visa=sha(index),available=len(kept),excluded=Counter(v['reason'] for v in excluded),
                     identical_edges=len(edges),cross_library_edges=sum(d!=e for d,_,e,_,_ in edges),
                     classes=Counter(db for db,cat in {(r['db'],r['category']) for r in kept}))


def select(records):
    by=defaultdict(lambda:defaultdict(list))
    for row in records:
        by[row['db'],row['category']][row['group']].append(row)
    chosen={}
    for (db,cat),groups in sorted(by.items()):
        real=db=='real'
        keep=[]
        for split,positive in [('train',False),('test',False),('test',True)]:
            suffix='positive' if positive else 'normal'
            tag=f'{db}/{cat}/{split}/{suffix}/'
            candidates=[g for g,r in groups.items() if r[0]['positive']==positive and r[0]['split']==split]
            candidates.sort(key=lambda g:(salted(tag+g),g))
            if split=='train':
                start=3 if real else 0
                candidates=candidates[start:start+32]
                assert len(candidates)>=19,(db,cat,len(candidates))
                for g in candidates:
                    k=min(groups[g],key=lambda r:r['path'])
                    keep.append(dict(k,role='cal'))
            else:
                for g in candidates[:64] if real else candidates:
                    keep.extend(dict(k,role='query') for k in sorted(groups[g],key=lambda r:r['path']))
        q=[r for r in keep if r['role']=='query']
        assert {r['positive'] for r in q}=={True,False},(db,cat)
        chosen[db,cat]=keep
    counts={cat:len({r['group'] for r in values if r['tiny']}) for (db,cat),values in chosen.items() if db=='real'}
    stages=partition(counts)
    assert Counter(db for db,cat in chosen)=={'real':27,'ad':15,'visa':12,'ksdd2':1}
    out=[]
    for (db,cat),values in chosen.items():
        for row in values:
            out.append(dict(row,fold=stages[cat] if db=='real' else 'C'))
    for k in ('path','sha256','rgb_sha256'):
        assert len({r[k] for r in out})==len(out),k
    assert len({(r['fold'],r['db'],r['category'],r['group'],r['role']) for r in out})==len({r['group'] for r in out})
    return out


def pack(r):
    guard()
    raw=checked(DB/r['path'],r['sha256']).read_bytes()
    with Image.open(BytesIO(raw)) as im:
        assert im.getexif().get(274,1)==1 and getattr(im,'n_frames',1)==1
        pil=im.convert('RGB')
    w,h=pil.size
    b=pil.tobytes()
    assert (w,h)==(r['width'],r['height']) and hashlib.sha256(b).hexdigest()==r['rgb_sha256']
    pixel_hash=hashlib.sha256(f'{w}x{h}\n'.encode()+b).hexdigest()
    target=ROOT/'rgb'/(r['uid']+'.img')
    if target.exists():
        checked(target,r['sha256'])
    else:
        with target.open('xb') as f:
            f.write(raw)
    entry=dict(uid=r['uid'],width=w,height=h,rgb=pixel_hash,sha256=r['sha256'],arms={})
    for arm in ARMS:
        g=geometry(w,h,arm)
        size=[g.effective_width,g.effective_height]
        img=pil if size==[w,h] else pil.resize(tuple(size),Image.Resampling.BICUBIC)
        fp=hashlib.sha256(f'{size[0]}x{size[1]}\n'.encode()+img.tobytes()).hexdigest()
        assert arm!='N' or fp==pixel_hash
        entry['arms'][arm]=dict(size=size,effective=fp)
    return entry


def main():
    guard()
    assert not (META/'cohort.json').exists()
    rows,audit=inventory()
    assert audit['classes']==dict(ad=15,real=27,ksdd2=1,visa=12)
    print('screened',audit['available'],audit['excluded'],audit['cross_library_edges'],flush=True)
    pick=select(rows)
    key=uid_key()
    for row in pick:
        row['uid']=hmac.digest(key,row['path'].encode(),'sha256').hex()
    roster={r['uid']:r for r in pick}
    assert len(roster)==len(pick)
    summary=[]
    for db,cat in sorted({(r['db'],r['category']) for r in pick}):
        data=[r for r in pick if (r['db'],r['category'])==(db,cat)]
        q=[r for r in data if r['role']=='query']
        tiny=[r for r in q if r['tiny']]
        summary.append(dict(db=db,category=cat,fold=q[0]['fold'],cal=len(data)-len(q),queries=len(q),
            groups=len({r['group'] for r in q}),normal=sum(not r['positive'] for r in q),
            positive=sum(r['positive'] for r in q),tiny=len(tiny),tiny_groups=len({r['group'] for r in tiny}),
            very_small=sum(2000*r['pixels']<r['width']*r['height'] for r in tiny),
            shapes=len({(r['width'],r['height']) for r in q})))
    save_csv(META/'support.csv',summary)
    print('Cohort:',len(pick),Counter((r['db'],r['fold']) for r in pick),flush=True)
    write(P/'roster.json',roster)
    keys={}
    with ProcessPoolExecutor(8) as pool:
        for v in pool.map(pack,pick,chunksize=8):
            keys[v['uid']]=v
            if len(keys)%500==0:
                print(len(keys),'verified RGB',flush=True)
    assert set(roster)==set(keys)
    write(ROOT/'blind/frames.json',keys)
    report=dict(audit=audit,key=sha(META/'anonymous.key'),roster=sha(P/'roster.json'),
                frames=sha(ROOT/'blind/frames.json'),support=sha(META/'support.csv'),
                intent=sha(HERE/'transfer/DESIGN.md'),source=sha(__file__),inputs=len(pick))
    write(META/'cohort.json',report)
    print('cohort',digest(report),flush=True)


if __name__=='__main__':
    main()
