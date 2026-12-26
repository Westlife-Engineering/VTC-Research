"""RGB-only forward pass. A separate pixel process opens ground truth after the per-task seal."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from PIL import Image
import torch

from signalops.frontend import frame, resize, rgb_hash, compressed
from signalops.provenance import ROOT, digest, read, write, t0, elapsed, canonical, sha
from signalops.relational import Relational
from signalops.windows import gpu_select, cpu_select, to_native, image_score, AREAS, PRIMARY
from harmonics import local
from harmonics.service import _main_log_gabor
from redistribution.service import backend
from redistribution.space import guard


def image(key):
    uid=key['uid']
    assert len(uid)==64 and set(uid)<=set('0123456789abcdef')
    data=(ROOT/'rgb'/(uid+'.img')).read_bytes()
    assert hashlib.sha256(data).hexdigest()==key['sha256']
    with Image.open(BytesIO(data)) as im:
        pil=im.convert('RGB')
    assert pil.size==(key['width'],key['height']) and rgb_hash(pil)==key['rgb']
    return pil


def compute(pil,names):
    """Same implementations as the gpu39 D/H runs. No ground truth, routing, or side channels."""
    q=frame(pil)
    want=set(names)
    assert names and len(want)==len(names)
    out={}
    direct={m for m in names if m.startswith('Q')}
    if direct:
        out.update(q.maps(direct))
        out.update(Relational(q,None).maps(direct))
    if 'LogGabor' in want:
        out['LogGabor']=_main_log_gabor(q)
    h=[m for m in names if m in local.READOUTS]
    if h:
        out.update(local.compute(h,q,audit=False)[0])
    a=[m for m in names if m.startswith('Axis')]
    if a:
        from .axis import compute as axis
        out.update(axis(a,q))
    other=[m for m in names if m not in out]
    if other:
        from .challenger import compute as extra
        out.update(extra(other,q))
    assert set(out)==want
    assert all(v.dtype==torch.float32 and v.device.type=='cuda' and v.shape==pil.size[::-1] for v in out.values())
    return {m:out[m].contiguous() for m in names}


def normalized(key):
    im=resize(image(key),key['size'])
    assert rgb_hash(im)==key['effective']
    return im


def fingerprint(val):
    return hashlib.sha256(memoryview(val.cpu().numpy()).cast('B')).hexdigest()


@torch.no_grad()
def pilot(path,req):
    names=req['methods']
    cases=[]
    torch.cuda.reset_peak_memory_stats()
    for k in req['queries']:
        pil=normalized(k)
        truth=compute(pil,names)
        records={}
        for m in names:
            single=compute(pil,[m])[m]
            v=truth[m]
            assert torch.equal(single,v),(m,k['uid'])
            w,h=k['width'],k['height']
            result,_=gpu_select(v,k['uid'],w,h,AREAS)
            assert gpu_select(single,k['uid'],w,h,AREAS)[0]==result
            native=to_native(v,h,w).cpu().numpy()
            assert result['windows']==cpu_select(native,k['uid'],AREAS)
            records[m]=dict(**result,map_sha256=fingerprint(v))
        if 'AxisWeight' in names:
            assert torch.equal(truth['AxisWeight'],compute(pil,['HarmonicWeight'])['HarmonicWeight'])
        cases.append(dict(uid=k['uid'],values=records))
    write(path/'pilot.json',dict(request=digest(req),cases=cases,peak=torch.cuda.max_memory_allocated()))


@torch.no_grad()
def quality(path,req,scratch):
    start=t0()
    methods=req['methods']
    torch.cuda.reset_peak_memory_stats()
    with ExitStack() as stack:
        def fresh(f):
            return stack.enter_context(f.open('xb'))
        raw={m:fresh(scratch/(m+'.f32')) for m in methods}
        file=fresh(path/'pred.jsonl')
        grid=fresh(path/'grid.z')
        for role in ('support','queries'):
            for i,key in enumerate(req[role]):
                if i%32==0:
                    guard()
                uid=key['uid']
                maps=compute(normalized(key),methods)
                record=dict(uid=uid,effective=key['effective'],failed=False)
                if role=='support':
                    values=torch.stack([image_score(maps[m]) for m in methods]).tolist()
                    assert all(math.isfinite(v) and v>=0 for v in values)
                    record['scores']=dict(zip(methods,values,strict=True))
                else:
                    record['methods']={}
                    for name in methods:
                        val=maps[name]
                        fields,packed=gpu_select(val,uid,key['width'],key['height'],AREAS,True)
                        fields['integrals']=compressed(grid,packed)
                        host=val.cpu().numpy()
                        buf=memoryview(host).cast('B')
                        fields['map_sha256']=hashlib.sha256(buf).hexdigest()
                        assert raw[name].write(buf)==len(buf)
                        record['methods'][name]=fields
                        del val
                file.write(canonical(record)+b'\n')
                del maps
    torch.cuda.synchronize()
    write(path/'seal.json',dict(request=digest(req),queries=len(req['queries']),support=len(req['support']),
          methods=methods,files={k:sha(path/k) for k in ('pred.jsonl','grid.z')},
          peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),time=elapsed(start)))


def once(im,key,m,threshold):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter_ns()
    val=compute(resize(im,key['size']),[m])[m]
    result,_=gpu_select(val,key['uid'],im.width,im.height,PRIMARY)
    opened=result['score']>threshold
    torch.cuda.synchronize()
    ms=(time.perf_counter_ns()-start)*1e-6
    return dict(uid=key['uid'],method=m,ms=ms,peak=torch.cuda.max_memory_allocated(),opened=opened,**result)


@torch.no_grad()
def timing(path,req):
    """Decoded RGB to score, two windows, host threshold. Alternate direction on each repeat."""
    start=t0()
    batch=[(k,image(k)) for k in req['queries']]
    methods=req['methods']
    cuts=req['cuts']
    def call(k,im,m):
        return once(im,k,m,cuts[m])
    meta={}
    shapes={}
    for k,im in batch:
        shapes.setdefault((im.width,im.height,*k['size']),[]).append((k,im))
    for m in methods:
        meta[m]=[]
        for size,subset in shapes.items():
            first=call(*subset[0],m)
            warm=[call(*subset[i%len(subset)],m)['ms'] for i in range(5)]
            meta[m].append(dict(geometry=list(size),first=first,warm=warm))
    with (path/'measurements.jsonl').open('xb') as f:
        for i in range(4):
            step=1 if i%2==0 else -1
            for m in methods[::step]:
                for k,im in batch[::step]:
                    f.write(canonical(dict(repeat=i,**call(k,im,m)))+b'\n')
    write(path/'timer.json',dict(request=digest(req),metadata=meta,
          measurements=sha(path/'measurements.jsonl'),time=elapsed(start)))


def main():
    assert __debug__ and os.uname().nodename=='gpu39'
    role=sys.argv[1]
    info=backend()
    assert role in ('quality','pixel','pilot','timer')
    if role=='pixel':
        from .pixels import score
    print('E002_REPLY '+json.dumps(info),flush=True)
    for line in sys.stdin:
        params=json.loads(line)
        path=Path(params['dir'])
        scratch=Path(params['scratch'])
        clock=t0()
        try:
            guard()
            req=read(path/'request.json')
            assert digest(['quality' if role=='pixel' else role,req])==path.parent.name
            if role=='pixel':
                score(path,scratch)
            elif role=='quality':
                quality(path,req,scratch)
            elif role=='pilot':
                pilot(path,req)
            else:
                timing(path,req)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            result=dict(ok=True,**info,**elapsed(clock))
        except BaseException:
            result=dict(ok=False,error=traceback.format_exc(),peak=torch.cuda.max_memory_allocated(),**info)
            traceback.print_exc()
        write(path/(role+'-worker.json'),result)
        print('E002_REPLY '+json.dumps(result),flush=True)
        if not result['ok']:
            return 1
    return 0


if __name__=='__main__':
    sys.exit(main())
