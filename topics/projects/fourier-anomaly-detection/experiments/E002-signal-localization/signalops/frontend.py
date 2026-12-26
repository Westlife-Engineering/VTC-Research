"""Isolated RGB worker. No manifest, class, ground truth or model output is opened here."""
from __future__ import annotations
import hashlib
import os
import time
import zlib
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from .catalog import diagnostics
from .provenance import BASE, ROOT, read, sha, canonical, write, digest, t0, elapsed
from .spectral import Spectral
from .relational import Relational, block_descriptors, direction_amplitudes
from .windows import gpu_select, image_score, ALL, PRIMARY

INTERP=Image.Resampling.BICUBIC


def backend():
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.cufft_plan_cache.max_size=128
    torch.manual_seed(42)
    torch.zeros(1,device='cuda')
    return dict(pid=os.getpid(),gpu=os.environ['CUDA_VISIBLE_DEVICES'], device=torch.cuda.get_device_name(),
                threads=torch.get_num_threads(), torch=torch.__version__,fft_cache=128,tf32=False)


def rgb_hash(pil):
    d=hashlib.sha256(f"{pil.width}x{pil.height}\n".encode('ascii'))
    d.update(pil.tobytes())
    return d.hexdigest()


def decoded(key):
    assert len(key['uid'])==64 and set(key['uid'])<=set('0123456789abcdef')
    ar=np.load(ROOT/'rgb'/(key['uid']+'.npy'),allow_pickle=False)
    pil=Image.fromarray(ar,mode='RGB')
    assert rgb_hash(pil)==key['rgb']
    return pil


def resize(pil,size):
    return pil if list(pil.size)==list(size) else pil.resize(tuple(size),INTERP)


def frame(pil):
    values=torch.from_numpy(np.array(pil,dtype=np.uint8)).to(device='cuda')
    return Spectral(values.permute(2,0,1).contiguous().float().div_(255), pil=pil)


def reference(req,want):
    """Allow only query-independent reference work outside a timed call."""
    if not any(s.startswith('R') for s in want):
        return None, {}, {}
    key=req['reference']
    pil=decoded(key)
    torch.cuda.synchronize()
    before=torch.cuda.memory_allocated()
    start=time.perf_counter()
    native_size=list(pil.size)
    eff=resize(pil,req['reference_size'])
    mapped=resize(eff,req['size'])
    r=frame(mapped)
    opts={}
    if 'R06' in want:
        opts['reference_blocks']=block_descriptors(r)
    if any(m.startswith('R05') for m in want):
        opts['reference_directions']=direction_amplitudes(r)
    if any(m.startswith('R04') for m in want):
        for w in (16,32,64,128):
            if any(s.startswith('R04') and (f'_w{w}' in s or (w==32 and '_w' not in s)) for s in want):
                r.power(w)
    if any(m.startswith(('R02','R03','R04','R05','R07','R08')) for m in want):
        _=r.y
    torch.cuda.synchronize()
    ms=1000*(time.perf_counter()-start)
    assert key['effective']==rgb_hash(eff)
    return r,opts,dict(uid=key['uid'],native=native_size,source=list(eff.size),target=list(mapped.size),
                       extra_deformation=(mapped is not eff),interpolations=int(eff is not pil)+int(mapped is not eff),
                       effective=key['effective'],mapped=rgb_hash(mapped),ms=ms,
                       cuda_bytes=torch.cuda.memory_allocated()-before,host_rgb_bytes=3*mapped.width*mapped.height)


def responses(pil,size,want,ref,options,hash_input=None):
    image=resize(pil,size)
    if hash_input is not None:
        assert rgb_hash(image)==hash_input
    q=frame(image)
    ops=Relational(q,ref,**options)
    out=q.maps(want)
    out.update(ops.maps(want))
    if set(out)!=want:
        raise ValueError(('missing/excess responses', sorted(want ^ set(out))))
    return out, {**q.meta, **ops.meta}, ops.matches


def compressed(file,a):
    start=file.tell()
    blob=zlib.compress(memoryview(np.ascontiguousarray(a)).cast('B'),level=1)
    file.write(blob)
    return [start,len(blob)]


def run_query(req,key,pil,want,ref,options,methods,aux,raw,coords,matches):
    maps,meta,nearest=responses(pil,req['size'],want,ref,options,key['effective'])
    assert pil.size==tuple(req['native'])
    out={}
    for m in methods:
        val=maps[m].contiguous()
        assert val.dtype==torch.float32 and val.shape==tuple(req['size'][::-1])
        variants=ALL if m in BASE and req['detailed'] else PRIMARY
        rec,counts=gpu_select(val,key['uid'],*pil.size,variants,True)
        rec['integrals']=compressed(coords,counts)
        buf=memoryview(val.cpu().numpy()).cast('B')
        rec['map_sha256']=hashlib.sha256(buf).hexdigest()
        raw[m].write(buf)
        out[m]=rec
    # A per-channel pre-map score and its own standard two windows accompany
    # the fused response. Auxiliary channels are not eligible for selection.
    channels={}
    for m in aux:
        val=maps[m]
        if m.endswith('_neighbors'):
            freq=torch.stack([(val==i).sum() for i in range(3)]).tolist()
            channels[m]=dict(counts=freq)
        else:
            rec,_=gpu_select(val,key['uid'],*pil.size,PRIMARY)
            channels[m]=rec
    if req.get('repeat'):
        if 'Q24' in out and req['arm']=='M':
            assert out['Q24']['score']>0
        for m in methods:
            values,_,_=responses(pil,req['size'],{m},ref,options)
            result,_=gpu_select(values[m],key['uid'],*pil.size,PRIMARY)
            target=out[m]
            assert result['windows'][0]==target['windows'][0] and result['score']==target['score'], (m, result, target)
            buf=memoryview(values[m].cpu().contiguous().numpy()).cast('B')
            assert hashlib.sha256(buf).hexdigest()==target['map_sha256'], m
        meta['repeat_exact']=len(methods)
    if nearest is not None:
        assert max(req['size'])<32767
        meta['R06']=dict(shape=list(nearest.shape),coords=compressed(matches,nearest.to(torch.int16).cpu().numpy()))
    return dict(uid=key['uid'],effective=key['effective'],meta=meta,methods=out,channels=channels,failed=False)


@torch.no_grad()
def quality(directory,req,scratch):
    clock=t0()
    torch.cuda.reset_peak_memory_stats()
    methods=req['methods']
    aux=diagnostics(methods) if req['detailed'] else []
    want=set(methods+aux)
    ref,options,info=reference(req,want)
    # All rows first receive a score from their current effective image.
    with ExitStack() as stack:
        def new(p):
            return stack.enter_context(p.open('xb'))
        records=new(directory/'pred.jsonl')
        coords=new(directory/'grid.z')
        matches=new(directory/'matches.z')
        stores={m:new(scratch/(m+'.f32')) for m in methods}
        for key in req['support']:
            pil=decoded(key)
            maps,meta,_=responses(pil,req['size'],set(methods),ref,options,key['effective'])
            scores=torch.stack([image_score(maps[m]) for m in methods]).cpu().numpy()
            if not np.isfinite(scores).all() or min(scores)<0:
                raise ValueError('invalid calibration score')
            records.write(canonical(dict(uid=key['uid'],effective=key['effective'],scores=dict(zip(methods,scores.tolist())),
                                         meta=meta,failed=False))+b'\n')
            del maps
        for i,key in enumerate(req['queries']):
            record=run_query(req,key,decoded(key),want,ref,options,methods,aux,stores,coords,matches)
            records.write(canonical(record)+b'\n')
            if (i+1)%32==0:
                print('RGB',directory.parent.name,i+1,len(req['queries']),flush=True)
    torch.cuda.synchronize()
    seal=dict(request=digest(req),reference=info,queries=len(req['queries']),support=len(req['support']),
              methods=methods,files={n:sha(directory/n) for n in ('pred.jsonl','grid.z','matches.z')},
              peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),time=elapsed(clock))
    write(directory/'seal.json',seal)
    return seal


def latency_once(pil,key,req,m,ref,options,threshold):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident=torch.cuda.memory_allocated()
    t=time.perf_counter_ns()
    maps,_,_=responses(pil,req['size'],{m},ref,options)
    result,_=gpu_select(maps[m],key['uid'],*pil.size,PRIMARY)
    opened=None if threshold is None else result['score']>threshold
    torch.cuda.synchronize()
    ms=(time.perf_counter_ns()-t)*1e-6
    return dict(uid=key['uid'],method=m,ms=ms,peak_bytes=torch.cuda.max_memory_allocated(),
                resident_bytes=resident,incremental_bytes=torch.cuda.max_memory_allocated()-resident,
                reserved=torch.cuda.max_memory_reserved(),opened=opened,**result)


@torch.no_grad()
def timing(directory,req):
    clock=t0()
    batch=[(k,decoded(k)) for k in req['queries']]
    metadata={}
    for m in req['methods']:
        ref,options,info=reference(req,{m})
        def call(k,pil):
            return latency_once(pil,k,req,m,ref,options,req['thresholds'][m])
        first=call(*batch[0])
        warm=[call(*batch[i%len(batch)])['ms'] for i in range(5)]
        metadata[m]=dict(reference=info,first=first,warmup_ms=warm)
        del ref,options
    with (directory/'measurements.jsonl').open('xb') as output:
        for j in range(4):
            methods=req['methods'][::1 if j%2==0 else -1]
            for m in methods:
                ref,options,_=reference(req,{m})
                for k,pil in batch[::1 if j%2==0 else -1]:
                    rec=latency_once(pil,k,req,m,ref,options,req['thresholds'][m])
                    output.write(canonical(dict(repeat=j,**rec))+b'\n')
                del ref,options
            print('round',directory.parent.name,j+1,flush=True)
    result=dict(request=digest(req),metadata=metadata,measurements=sha(directory/'measurements.jsonl'),time=elapsed(clock))
    write(directory/'timer.json',result)
    return result
