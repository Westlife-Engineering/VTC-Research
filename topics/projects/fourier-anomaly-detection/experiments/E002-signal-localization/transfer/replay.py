"""Independent CPU replay on the N arm, before the scratch files are released."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from redistribution.backend_ap import exact_ap
from signalops.provenance import ROOT, checked, digest, elapsed, read, sha, t0
from .history import DB

ATOL = 1.e-12


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _inputs(folder, method):
    req = read(folder/'request.json')
    _require(req['arm']=='N' and req['round'] in ('A0','A1','A2','B','C'), 'expected native transfer packet')
    _require(method and Path(method).name==method and req['methods'].count(method)==1,
             'expected one occurrence of the selected method')
    pixel = read(folder/'pixel.json')
    seal = read(checked(folder/'seal.json',pixel['seal']))
    _require(seal['request']==digest(req) and 'pred.jsonl' in seal['files'], 'invalid request or seal')
    for file,h in seal['files'].items():
        checked(folder/file,h)
    checked(folder/'ranking.jsonl',pixel['ranking'])
    preds = [json.loads(line) for line in (folder/'pred.jsonl').read_bytes().splitlines()]

    meta = read(ROOT/'meta/cohort.json')
    roster = read(checked(ROOT/'private/roster.json',meta['roster']))
    frames = read(checked(ROOT/'blind/frames.json',meta['frames']))
    cal,queries = req['support'],req['queries']
    _require(cal and queries and len(preds)==len(cal)+len(queries), 'incorrect packet counts')
    first = roster[queries[0]['uid']]
    expected = {uid for uid,r in roster.items()
                if (r['db'],r['category'])==(first['db'],first['category'])}
    _require(len(expected)==len(preds) and expected=={q['uid'] for q in cal+queries},
             'missing or duplicated category records')
    for i,(key,pred) in enumerate(zip(cal+queries,preds,strict=True)):
        uid = key['uid']
        row,frame = roster[uid],frames[uid]
        role = ('cal','train') if i<len(cal) else ('query','test')
        _require((row['role'],row['split'])==role and row['fold']==req['round'][0],
                 'wrong cohort role, split or fold')
        _require(not pred['failed'] and uid==pred['uid']==frame['uid']==row['uid'],
                 'unsealed or reordered prediction')
        _require(all(row[k]==frame[k]==key[k] for k in ('width','height','sha256')),
                 'source identity changed')
        _require(pred['effective']==key['effective']==frame['arms']['N']['effective']==key['rgb']==frame['rgb']
                 and key['size']==frame['arms']['N']['size']==[row['width'],row['height']],
                 'native identity changed')
        if i>=len(cal):
            _require(set(pred['methods'])==set(req['methods']), 'different method list')
    return req, roster, preds[len(cal):], pixel


def _truth(row, image, hasher):
    mask_sha = None
    active = np.empty(0,dtype=np.float32)
    if row['mask'] is not None:
        path = DB/row['mask']
        _require(not Path(row['mask']).is_absolute() and not path.is_symlink()
                 and path.resolve(strict=True).is_relative_to(DB), 'invalid mask path')
        raw = path.read_bytes()
        mask_sha = sha256(raw).hexdigest()
        _require(mask_sha==row['mask_sha'], 'mask digest changed')
        with Image.open(BytesIO(raw)) as im:
            _require(im.format=='PNG' and im.n_frames==1 and im.mode in ('P','1','L')
                     and im.size==(row['width'],row['height']) and im.getexif().get(274,1)==1,
                     'invalid mask raster')
            active = image[np.asarray(im)!=0]
    _require(mask_sha==row['mask_sha'] and active.size==row['pixels']
             and bool(active.size)==row['positive'], 'mask digest or area mismatch')
    hasher.update(f"{row['uid']}/{mask_sha}/{active.size}\n".encode())
    return active


def check(folder: Path, scratch: Path, method='Q01') -> dict:
    """Return the replay receipt only on agreement. Never open scratch for writing."""
    start = t0()
    req, roster, predictions, pixel = _inputs(folder,method)
    queries = req['queries']
    count = sum(q['width']*q['height'] for q in queries)
    path = scratch/(method+'.f32')
    _require(len(queries)==pixel['n'] and count==pixel['pixels'] and path.stat().st_size==4*count,
             'wrong class or FP32 file length')
    scores = np.empty(count,dtype=np.float32)
    labels = []
    gt = sha256()
    offset = 0
    with path.open('rb') as f:
        for key,pred in zip(queries,predictions,strict=True):
            w,h = key['width'],key['height']
            image = scores[offset:offset+w*h].reshape(h,w)
            data = memoryview(image).cast('B')
            _require(f.readinto(data)==len(data)
                     and sha256(data).hexdigest()==pred['methods'][method]['map_sha256'],
                     'FP32 map length or sealed hash mismatch')
            _require(np.isfinite(image).all() and image.min()>=0, 'invalid FP32 value')
            labels.append(_truth(roster[key['uid']],image,gt))
            offset += image.size
        _require(offset==count and not f.read(1), 'incomplete or trailing native data')
    positives = np.concatenate(labels)
    _require(gt.hexdigest()==pixel['gt'] and positives.size==pixel['positive'], 'wrong GT order or mass')
    cpu = dict(n=len(queries),pixels=count,positive=positives.size,gt=gt.hexdigest(),
               **exact_ap(scores,positives))
    gpu = float(pixel['ap'][method])
    error = abs(cpu['ap']-gpu)
    _require(0<=gpu<=1 and math.isfinite(error) and error<=ATOL,
             f"whole-category {method} AP mismatch: cpu={cpu['ap']}, gpu={gpu}, abs_error={error}")
    first = roster[queries[0]['uid']]
    return dict(status='passed',category=first['category'],db=first['db'],fold=first['fold'],
                arm='N',method=method,cpu=cpu,gpu=gpu,abs_error=error,atol=ATOL,
                request=digest(req),seal=pixel['seal'],pixel=sha(folder/'pixel.json'),time=elapsed(start),
                code=sha(__file__),ap_code=sha(Path(__file__).resolve().parents[1]/'redistribution/backend_ap.py'))
