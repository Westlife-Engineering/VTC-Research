"""CPU-only post-freeze audit for global offsets, gain and D4 transforms, AD vs AD 2."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from .overlap import BILINEAR, ROOT, digest, filehash, save, signatures

AD, AD2 = 'MVTec-AD','MVTec-AD-2'
N = 128**2
MIN = .98
MARGIN = 1e-12
CUTS = (MIN,.99,.995,.999)
BATCH = 256


def transform(x, g):
    """g=4..7 reflects left-right before counterclockwise rotation by 90*(g%4)."""
    return np.rot90(x[...,::-1] if g>=4 else x, g%4, axes=(-2,-1))


def projection(x, side=16):
    # E = N||x-mean(x)||². All integer products and sums below fit in 53 bits.
    assert x.dtype==np.uint8 and x.shape[1:]==(128,128) and 128%side==0
    k = 128//side
    sums = x.reshape(len(x),side,k,side,k).sum(axis=(2,4),dtype=np.float64)
    total = sums.sum(axis=(1,2))
    energy = np.empty(len(x))
    for p in range(0,len(x),BATCH):
        z=x[p:p+BATCH].astype(np.float64)
        energy[p:p+BATCH]=N*np.einsum('ijk,ijk->i',z,z)
    energy -= total**2
    tail = energy + total**2 - side**2*np.einsum('ijk,ijk->i',sums,sums)
    assert np.all(energy>=tail) and np.all(tail>=0)
    if (energy==0).any():
        raise ValueError('constant source image, correlation undefined')
    return sums,total,energy,tail


def upper(left,right):
    a,s,e,r = left
    b,t,f,q = right
    dot = a.reshape(len(a),-1) @ b.reshape(len(b),-1).T
    dot *= a.shape[1]**2
    dot -= s[:,None]*t
    dot += np.sqrt(r[:,None]*q)
    dot /= np.sqrt(e[:,None]*f)
    return dot


def corr(a,b):
    x=a.astype(np.float64)
    y=b.astype(np.float64)
    x-=x.mean()
    y-=y.mean()
    e=(x*x).sum()
    f=(y*y).sum()
    if min(e,f)==0:
        raise ValueError('zero variance')
    return float((x*y).sum()/np.sqrt(e*f))


def search(a,b):
    """Calculate exact centered correlations only if the bound cannot reject a pair."""
    left=projection(a)
    right=projection(b)
    for g in range(8):
        y=transform(b,g)
        rhs=(np.ascontiguousarray(transform(right[0],g)),*right[1:])
        tally=Counter()
        hits=[]
        maximum=-1.
        upper_rejected=-1.
        for i in range(0,len(a),BATCH):
            lhs=tuple(arr[i:i+BATCH] for arr in left)
            limit=upper(lhs,rhs)
            tally['all']+=limit.size
            maximum=max(maximum,float(limit.max()))
            mask=limit>=MIN-MARGIN
            upper_rejected=max(upper_rejected,float(limit.max(where=~mask,initial=-1)))
            for p,j in zip(*np.nonzero(mask)):
                tally['refined']+=1
                v=corr(a[i+p],y[j])
                assert v<=limit[p,j]+MARGIN
                if v>=MIN-MARGIN:
                    hits.append((int(i+p),int(j),v))
                    for cut in CUTS:
                        tally[str(cut)]+=int(v>=cut)
        assert tally['all']==len(a)*len(b)
        report=dict(g=g,pairs=tally['all'],upper_max=maximum,upper_rejected=upper_rejected,
                    refined=tally['refined'],hits=len(hits),at_least={str(c):tally[str(c)] for c in CUTS})
        yield report,hits


def detail(a,b):
    """Independent check at a finer sampling scale, with gradients and affine fit error."""
    x,y=a.astype(np.float64),b.astype(np.float64)
    u,v=x-x.mean(),y-y.mean()
    gain=(u*v).sum()/(u*u).sum()
    offset=y.mean()-gain*x.mean()
    dx,dy=[np.concatenate([np.diff(z,axis=d).ravel() for d in (0,1)]) for z in (x,y)]
    norm=np.sqrt((dx*dx).sum()*(dy*dy).sum())
    return dict(gray512=corr(x,y),gain=float(gain),offset=float(offset),
                rms512=float(np.sqrt(((v-gain*u)**2).mean())),
                gradient=float((dx*dy).sum()/norm) if norm else None)


def original(row,thumbnail):
    path=Path(row['path'])
    assert path.parts[0]==row['db'] and '..' not in path.parts and 'ground_truth' not in path.parts
    raw=(ROOT/path).read_bytes()
    assert digest(raw)==row['sha256']
    with Image.open(io.BytesIO(raw)) as image:
        rgb=image.convert('RGB')
    assert (rgb.width,rgb.height)==(row['width'],row['height'])
    assert digest(rgb.tobytes())==row['rgb_sha256'] and signatures(rgb)[1]==thumbnail.tobytes()
    return np.asarray(rgb.convert('L').resize((512,512),BILINEAR))


def main():
    assert __debug__ and not os.getenv('CUDA_VISIBLE_DEVICES')
    root=Path(os.environ['T'])
    source,out=root/'overlap',root/'orientation'
    scan=json.loads((source/'scan.json').read_bytes())
    assert filehash(source/'scan.json')=='494ef497ab3c31da1526ebb74abb34efb798e8473dcf1fdb2c3ca517168d7c56'
    assert scan['code']==filehash(source/'scan-2.py')
    for f in ('images.jsonl','gray128.u8'):
        assert filehash(source/f)==scan['files'][f]
    rows=[json.loads(z) for z in (source/'images.jsonl').read_bytes().splitlines()]
    assert len(rows)==scan['images']==len({v['path'] for v in rows})
    assert Counter(v['db'] for v in rows)==scan['counts']
    data=np.memmap(source/'gray128.u8',mode='r',dtype=np.uint8).reshape(len(rows),128,128)
    ids=[[i for i,r in enumerate(rows) if r['db']==d] for d in (AD,AD2)]
    assert list(map(len,ids))==[5354,8004]
    @lru_cache(maxsize=32)
    def finer(idx):
        return original(rows[idx],data[idx])
    reports=[]
    pairs=set()
    with (out/'candidates.jsonl').open('x') as f:
        for record,hits in search(*(data[z] for z in ids)):
            reports.append(record)
            print(json.dumps(record),flush=True)
            for i,j,rho in hits:
                p,q=ids[0][i],ids[1][j]
                pairs.add((p,q))
                g=record['g']
                result=dict(a=rows[p]['path'],b=rows[q]['path'],g=g,gray128=rho,
                            **detail(finer(p),transform(finer(q),g)))
                print(json.dumps(result),file=f,flush=True)
    report=dict(files=scan['files'],scan=filehash(source/'scan.json'),code=filehash(Path(__file__)),
                scanner=scan['code'],overlap_code=filehash(Path(__file__).with_name('overlap.py')),images=list(map(len,ids)),pairs=len(ids[0])*len(ids[1]),
                evaluated=sum(r['pairs'] for r in reports),orientations=reports,margin=MARGIN,minimum=MIN,
                unique_hits=len(pairs),candidate_file=filehash(out/'candidates.jsonl'))
    save(out/'summary.json',report)
    print('evaluations',report['evaluated'],'distinct candidate pairs',len(pairs),flush=True)


if __name__=='__main__':
    main()
