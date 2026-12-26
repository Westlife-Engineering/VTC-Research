"""Ground truth is joined in this scorer only after the anonymous packet is sealed."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch

from .provenance import ROOT, sha, read, digest, write, checked, t0, elapsed
from .windows import gpu_ap, to_native
from .prepare import identities, data


@lru_cache(maxsize=1)
def source():
    return identities()


@lru_cache(maxsize=12)
def positives(uids):
    chunks=[]
    offset=0
    gt=hashlib.sha256()
    shape=None
    rows=source()
    for uid in uids:
        row=rows[uid]
        assert row['role'] in {'dev','confirm'}
        scene=row['category'],row['role'],row['width'],row['height']
        if shape is None:
            shape=scene
        assert shape==scene
        if row['label']:
            mask=data.load_mask(row)
            ix=np.flatnonzero(mask).astype(np.int32)
            assert len(ix)==row['mask_pixels']
            chunks.append(ix+offset)
        gt.update(f"{uid}/{row['mask_sha256']}/{row['mask_pixels']}\n".encode())
        offset+=row['width']*row['height']
    assert 0<offset<2**31
    return np.concatenate(chunks) if chunks else np.empty(0,np.int32),offset,gt.hexdigest()


def sealed_predictions(directory):
    seal=read(directory/'seal.json')
    req=read(directory/'request.json')
    assert seal['request']==digest(req)
    for name,fp in seal['files'].items():
        checked(directory/name,fp)
    predictions=[json.loads(x) for x in (directory/'pred.jsonl').read_bytes().splitlines()]
    keys=req['support']+req['queries']
    assert [p['uid'] for p in predictions]==[k['uid'] for k in keys]
    assert len({p['uid'] for p in predictions})==len(keys)
    assert all(not p['failed'] and p['effective']==k['effective'] for p,k in zip(predictions,keys))
    return req,predictions


def method_ap(path,predictions,m,req,indices,n):
    w,h=req['native']
    ew,eh=req['size']
    count=len(predictions)
    assert n==w*h*count and path.stat().st_size==count*ew*eh*4
    maps=np.memmap(path,mode='c',dtype=np.float32,shape=(count,eh,ew))
    target=torch.empty((count,h,w),device='cuda',dtype=torch.float32)
    chunk=max(1,24_000_000//(w*h))
    for begin in range(0,count,chunk):
        end=min(begin+chunk,count)
        for image,p in zip(maps[begin:end],predictions[begin:end]):
            if hashlib.sha256(memoryview(image)).hexdigest()!=p['methods'][m]['map_sha256']:
                raise ValueError(f"response bytes differ from seal: {p['uid']}/{m}")
        source_batch=torch.from_numpy(maps[begin:end]).to(device='cuda')
        to_native(source_batch,h,w,out=target[begin:end])
    # Left-shift drops the zero sign bit. The spare bit stores the binary mask.
    keys=target.view(torch.int32).flatten().bitwise_left_shift_(1)
    keys[indices]=keys[indices] | 1
    result=gpu_ap(keys,len(indices))
    assert result is None or 0 <= result <= 1
    return result


@torch.no_grad()
def score(directory,scratch):
    start=t0()
    torch.cuda.reset_peak_memory_stats()
    req,preds=sealed_predictions(directory)
    queries=preds[len(req['support']):]
    uids=tuple(r['uid'] for r in queries)
    pos,n,gt=positives(uids)
    assert all(source()[k['uid']]['rgb_sha256']==k['rgb'] for k in req['queries'])
    assert len(pos)==sum(source()[u]['mask_pixels'] for u in uids)
    indices=torch.from_numpy(pos).to(device='cuda',dtype=torch.long)
    ap={}
    for m in req['methods']:
        path=scratch/(m+'.f32')
        ap[m]=method_ap(path,queries,m,req,indices,n)
    torch.cuda.synchronize()
    result=dict(seal=sha(directory/'seal.json'),ap=ap,pixels=n,positive=len(pos),gt=gt,n=len(uids),
                peak=torch.cuda.max_memory_allocated(),time=elapsed(start))
    write(directory/'pixel.json',result)
    return result
