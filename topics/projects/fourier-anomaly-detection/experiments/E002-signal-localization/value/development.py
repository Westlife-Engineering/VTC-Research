"""A0 only. Read sealed M evidence without a raw roster, B/C data or a response backend."""
from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE=Path(__file__).resolve().parents[1]
TRANSFER=HERE/'results/transfer/evidence.json'
SOURCES=[TRANSFER]
CORE=('Q01','Q06','Q11','Q19','Harmonic')
RGB=('contrast','direction','chromatic')
PRE=('texture',)+RGB
POST=('cal_rank','hot_mass','agreement')
PAIRS=tuple(combinations(CORE,2))


def checked(path,expected):
    with path.open('rb') as src:
        h=hashlib.sha256()
        for b in iter(lambda:src.read(1<<20),b''):
            h.update(b)
    if h.hexdigest()!=expected:
        raise ValueError(f'wrong input digest {path}')
    return path


def read(path):
    return json.loads(path.read_bytes())


def image_cues(rgb):
    """M input, luma standard deviation in [0,1] units and two dimensionless ratios."""
    assert rgb.ndim==3 and rgb.shape[2]==3 and rgb.dtype==np.uint8 and min(rgb.shape[:2])>=2
    a,b,c=rgb.transpose(2,0,1).astype(np.float64)
    y=299*a+587*b+114*c
    v=y[:-1,:-1]
    x,z=y[:-1,1:]-v,y[1:,:-1]-v
    xx,zz,xz=(x*x).sum(),(z*z).sum(),(x*z).sum()
    direc=np.hypot(xx-zz,2*xz)/(xx+zz) if xx+zz else 0.
    def energy(g):
        return (np.diff(g,axis=0)**2).sum()+(np.diff(g,axis=1)**2).sum()
    total=energy(a)+energy(b)+energy(c)
    chroma=(energy(a-b)+energy(a-c)+energy(b-c))/(3*total) if total else 0.
    assert 0<=direc<=1+1e-14 and 0<=chroma<=1+1e-14
    return dict(contrast=y.std()/255000.,direction=direc,chromatic=chroma)


def decode(base,key):
    def check_rgb(im,fp):
        h=hashlib.sha256(f'{im.width}x{im.height}\n'.encode()+im.tobytes()).hexdigest()
        assert h==fp
    assert len(key['uid'])==64 and set(key['uid'])<=set('0123456789abcdef')
    path=checked(base/'rgb'/(key['uid']+'.img'),key['sha256'])
    with Image.open(path) as im:
        rgb=im.convert('RGB')
    assert rgb.size==(key['width'],key['height'])
    check_rgb(rgb,key['rgb'])
    assert key['size']==[672,672]
    effective=rgb.resize(tuple(key['size']),Image.Resampling.BICUBIC)
    check_rgb(effective,key['effective'])
    return image_cues(np.asarray(effective))


def overlap(a,b):
    """IoU of unions of two non-overlapping, equal-sized squares. Coordinates are native."""
    x1,y1,x2,y2,s=a
    u1,v1,u2,v2,t=b
    assert s==t and s>0
    assert max(abs(x1-x2),abs(y1-y2))>=s and max(abs(u1-u2),abs(v1-v2))>=s
    hit=sum(max(0,s-abs(x-u))*max(0,s-abs(y-v))
            for x,y in [(x1,y1),(x2,y2)] for u,v in [(u1,v1),(u2,v2)])
    assert 0<=hit<=2*s*s
    return hit/(4*s*s-hit)


def output_cues(score,cal,windows,width,height):
    assert len(cal)==32 and np.isfinite(cal).all() and np.isfinite(score)
    rank=sum(float(c<score)+.5*float(c==score) for c in cal)/len(cal)
    w,=[x for x in windows if x[:2]==[10,10]]
    _,_,x,y,u,v,s,first,second,n1,n2=w
    assert 0<=min(x,y,u,v) and max(x,u)+s<=width and max(y,v)+s<=height
    assert 0<=first<=1 and 0<=second<=1 and n1>0 and n2>0
    mass=100*(first+second)*s*s/(width*height)
    assert 0<=mass<=1+1e-14
    return dict(cal_rank=rank,hot_mass=mass,boxes=(x,y,u,v,s))


def admitted(base):
    """The transfer release pins the original receipt, which pins each local pickle."""
    meta=read(TRANSFER)
    assert base.name==meta['run'] and base.is_dir()
    def proof(name):
        rel='stages/A0/'+name+'.json'
        return read(checked(base/rel,meta['receipts'][rel]))
    cert=proof('certified')
    score,quality=proof('score-accepted'),proof('quality-accepted')
    assert cert['stage']=='A0' and cert['protocol']==score['protocol']==quality['protocol']
    assert score['protocol']==meta['stages']['A0']['protocol']
    folder=base/'stages/A0'/score['attempt']
    def load(name):
        return pd.read_pickle(checked(folder/(name+'.pkl'),score['files'][name]))
    labels=load('labels').set_index('uid',verify_integrity=True)
    assert set(labels.db)=={'real'} and len(labels)==1536 and labels.category.nunique()==12
    assert labels.group.is_unique and labels.tiny.sum()==503 and (labels.groupby('category').size()==128).all()
    image=load('images').query("arm == 'M'").set_index(['uid','method'],verify_integrity=True)
    assert len(image)==16*len(labels) and image.index.get_level_values('method').nunique()==16
    assert set(image.index.get_level_values('uid'))==set(labels.index)
    regs=load('regions').query("arm == 'M'").set_index(['uid','component','method'],verify_integrity=True)
    assert len(regs)==544*16 and set(regs.index.get_level_values('uid'))==set(labels.index[labels.tiny])
    assert np.isfinite(regs[['covered','miss','top01']]).all().all()
    return labels,image,regs,quality


def collect(base,labels,image,quality):
    inputs,context,features={},{},{}
    tasks=0
    for task,expected in sorted(quality['receipts'].items()):
        path=base/'tasks'/task
        info=read(checked(path/'accepted.json',expected))
        assert task==info['task'] and info['kind']=='quality'
        folder=path/info['attempt']
        req=read(checked(folder/'request.json',info['files']['request.json']))
        assert req['round']=='A0' and quality['protocol']==req['protocol']
        if req['arm']!='M':
            continue
        tasks+=1
        keys=req['support']+req['queries']
        ids=[r['uid'] for r in keys]
        assert len(ids)==len(set(ids))==160 and len(req['support'])==32
        assert set(ids[:32]).isdisjoint(labels.index)
        category,=set(labels.loc[ids[32:],'category'])
        with checked(folder/'pred.jsonl',info['files']['pred.jsonl']).open() as f:
            rows=[json.loads(line) for line in f]
        assert [r['uid'] for r in rows]==ids
        for key,r in zip(keys,rows,strict=True):
            uid=r['uid']
            assert key==inputs.setdefault(uid,key)
            assert r['effective']==key['effective'] and not r['failed']
            role=(category,'query' if uid in labels.index else 'cal')
            assert context.setdefault(uid,role)==role
        for m in set(CORE).intersection(req['methods']):
            cal=[r['scores'][m] for r in rows[:32]]
            for key,r in zip(keys[32:],rows[32:],strict=True):
                uid=r['uid']
                d=r['methods'][m]
                row=image.loc[(uid,m)]
                assert row.score==d['score'] and row.threshold==max(cal)
                assert bool(row.opened)==(row.score>row.threshold)
                assert (uid,m) not in features
                features[uid,m]=output_cues(d['score'],cal,d['windows'],key['width'],key['height'])
    assert tasks==36 and len(inputs)==1920 and len(features)==len(CORE)*len(labels)
    for (uid,m),d in features.items():
        d['agreement']=np.mean([overlap(d['boxes'],features[uid,k]['boxes']) for k in CORE if k!=m])
    signal=pd.DataFrame.from_dict(features,orient='index').drop(columns='boxes')
    signal.index.names=['uid','method']
    rows=[]
    for i,(uid,key) in enumerate(sorted(inputs.items())):
        category,role=context[uid]
        rows.append(dict(uid=uid,category=category,role=role,**decode(base,key)))
        if (i+1)%320==0:
            print('verified A0 images',i+1,flush=True)
    pre=pd.DataFrame(rows).set_index('uid',verify_integrity=True)
    cal=pre[pre.role=='cal'].groupby('category')
    assert (cal.size()==32).all()
    query=labels[['category','texture']].join(pre.loc[:,list(RGB)],validate='one_to_one')
    assert not query.isna().any().any() and not signal.isna().any().any()
    return query,signal,cal[list(RGB)].median()
