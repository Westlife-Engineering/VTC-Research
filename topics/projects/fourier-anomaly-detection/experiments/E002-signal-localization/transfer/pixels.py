"""Post-seal, whole-category AP and same-image tiny-component diagnostics."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from redistribution.pixel import _components, _rank
from signalops.pixels import sealed_predictions
from signalops.provenance import ARMS, ROOT, canonical, checked, elapsed, read, sha, t0, write
from signalops.windows import gpu_ap, to_native
from .history import DB


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _validate_rgb(key, row, frame, arm):
    uid = key['uid']
    require(len(uid)==64 and not set(uid)-set('0123456789abcdef'), 'invalid anonymous ID')
    for field in ('uid', 'width', 'height', 'sha256'):
        require(key[field]==frame[field]==row[field], 'wrong source geometry or identity')
    require(key['rgb']==frame['rgb'] and all(key[k]==frame['arms'][arm][k] for k in ('size','effective')),
            'wrong arm or RGB fingerprint')


def _mask(row):
    w,h = row['width'],row['height']
    mask = None
    n = 0
    if row['mask']:
        path = DB/row['mask']
        require(not Path(row['mask']).is_absolute() and not path.is_symlink()
                and path.resolve(strict=True).is_relative_to(DB), 'unsafe mask reference')
        raw = path.read_bytes()
        require(sha256(raw).hexdigest()==row['mask_sha'], 'mask fingerprint changed')
        with Image.open(BytesIO(raw)) as im:
            require(im.format=='PNG' and im.mode in ('1','L','P') and im.size==(w,h)
                    and im.n_frames==1 and im.getexif().get(274,1)==1, 'unexpected mask encoding')
            # Preserve palette indices, including nonzero indices whose displayed color is black.
            mask = np.asarray(im)!=0
        n = int(mask.sum())
        require(n or row['db']=='ksdd2', 'unexpected empty mask')
    else:
        require(row['mask_sha'] is None, 'mask reference missing')
    require(n==row['pixels']<w*h and row['positive']==(n>0) and row['tiny']==(0<400*n<w*h),
            'mask or size stratum changed')
    return mask


def _layout(req, preds):
    meta = read(ROOT/'meta/cohort.json')
    roster = read(checked(ROOT/'private/roster.json',meta['roster']))
    frames = read(checked(ROOT/'blind/frames.json',meta['frames']))
    require(roster.keys()==frames.keys(), 'different source inventories')
    arm, stage = req['arm'],req['round']
    require(arm in tuple(ARMS) and stage in ('A0','A1','A2','B','C'), 'unknown transfer round or arm')
    support, queries, methods = req['support'],req['queries'],req['methods']
    require(queries and support and 1<=len(methods)<=6 and len(set(methods))==len(methods)
            and all(m and Path(m).name==m for m in methods), 'invalid transfer packet')
    first = roster[queries[0]['uid']]
    category = {uid:r for uid,r in roster.items()
                if (r['db'],r['category'])==(first['db'],first['category'])}
    ids = [k['uid'] for k in support+queries]
    require(set(ids)==set(category) and len(ids)==len(category), 'incomplete or repeated class')
    require([p['uid'] for p in preds]==ids, 'wrong prediction order')
    require(all(set(p['methods'])==set(methods) for p in preds[len(support):]), 'wrong prediction methods')
    roles = {}
    for keys,role,split in ((support,'cal','train'),(queries,'query','test')):
        for key in keys:
            uid = key['uid']
            row = category[uid]
            require((row['fold'],row['role'],row['split'])==(stage[0],role,split)
                    and roles.setdefault(row['group'],role)==role, 'wrong fold, split or role')
            _validate_rgb(key,row,frames[uid],arm)
            if role=='cal':
                require(not row['positive'], 'abnormal calibration image')
                _mask(row)

    total = 0
    positive = []
    gt = sha256()
    tiny = {}
    for key in queries:
        uid = key['uid']
        row = category[uid]
        mask = _mask(row)
        end = total + row['width']*row['height']
        require(0<end<2**31, 'full class exceeds exact AP index range')
        if row['positive']:
            pos = np.flatnonzero(mask)
            if row['tiny']:
                coords,sizes = _components(mask)
                require(np.array_equal(np.sort(coords),pos), 'component union differs from AP')
                tiny[uid] = (coords,sizes)
            positive.append(pos.astype(np.int32)+total)
        gt.update(f"{uid}/{row['mask_sha']}/{row['pixels']}\n".encode())
        total = end
    require(positive, 'no positive pixels')
    return np.concatenate(positive), total, gt.hexdigest(), tiny


def _method(path, method, queries, predictions, target, indices, tiny, stream):
    count = sum(k['size'][0]*k['size'][1] for k in queries)
    require(path.stat().st_size==4*count, 'wrong scratch length')
    maps = np.memmap(path,mode='c',dtype=np.float32,shape=(count,))
    src = dst = 0
    for key,pred in zip(queries,predictions,strict=True):
        uid,w,h = key['uid'],key['width'],key['height']
        ew,eh = key['size']
        image = maps[src:src+ew*eh].reshape(eh,ew)
        require(sha256(memoryview(image)).hexdigest()==pred['methods'][method]['map_sha256'],
                'response differs from seal')
        require(image.min()>=0 and np.isfinite(image.max()), 'invalid FP32 response')
        native = target[dst:dst+w*h].view(h,w)
        to_native(torch.from_numpy(image).to(device=target.device),h,w,out=native)
        if uid in tiny:
            coords,sizes = tiny[uid]
            regions = _rank(native,torch.from_numpy(coords).to(device=target.device),sizes)
            stream.write(canonical(dict(uid=uid,method=method,regions=regions))+b'\n')
        src += ew*eh
        dst += w*h
    require(src==count and dst==target.numel(), 'incomplete class')
    lo,hi = torch.aminmax(target)
    require(float(lo)>=0 and np.isfinite(float(hi)), 'invalid native map')
    # Native scores are nonnegative FP32. Shift out the sign, normalizing -0, then
    # store GT in the low bit. A single global sort handles ties across images.
    keys = target.view(torch.int32).bitwise_left_shift_(1)
    keys[indices] = keys[indices] | 1
    ap = gpu_ap(keys,indices.numel())
    require(ap is not None and 0<=ap<=1, 'invalid whole-class AP')
    return float(ap)


def _evaluate(directory, scratch, device):
    start = t0()
    require(__debug__, 'run the sealed reader with assertions enabled')
    require(not any((directory/k).exists() for k in ('pixel.json','ranking.jsonl','done.json')),
            'pixel receipt or outputs already present')
    seal = sha(directory/'seal.json')
    require('pred.jsonl' in read(directory/'seal.json')['files'], 'missing prediction digest')
    req,preds = sealed_predictions(directory)
    pos,n,gt,tiny = _layout(req,preds)
    queries = req['queries']
    predicted = preds[len(req['support']):]
    indices = torch.from_numpy(pos).to(device=device,dtype=torch.long)
    target = torch.empty(n,dtype=torch.float32,device=device)
    with TemporaryDirectory(dir=directory) as tmp:
        ranking = Path(tmp)/'ranking.jsonl'
        with ranking.open('xb') as stream:
            ap = {m:_method(scratch/(m+'.f32'),m,queries,predicted,target,indices,tiny,stream)
                  for m in req['methods']}
        if target.is_cuda:
            torch.cuda.synchronize()
        checked(directory/'seal.json',seal)
        result = dict(seal=seal,ap=ap,pixels=n,positive=len(pos),gt=gt,n=len(queries),
                      ranking=sha(ranking),tiny=len(tiny),regions=sum(len(x[1]) for x in tiny.values()),
                      peak=torch.cuda.max_memory_allocated() if target.is_cuda else 0,time=elapsed(start))
        ranking.rename(directory/'ranking.jsonl')
    write(directory/'pixel.json',result)
    return result


@torch.no_grad()
def score(directory: Path, scratch: Path):
    """Evaluate exactly one complete category, with at most six response maps per query."""
    torch.cuda.reset_peak_memory_stats()
    return _evaluate(directory,scratch,'cuda')
