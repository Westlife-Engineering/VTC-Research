"""Anonymous RGB-only processes. GT never enters fitting, selection or timing."""
from __future__ import annotations
from contextlib import ExitStack
from pathlib import Path
import gc
import hashlib
import json
import sys
import time
import traceback

import torch

from signalops.frontend import backend, decoded, resize, rgb_hash, frame, compressed
from signalops.provenance import read, write, canonical, sha, digest, t0, elapsed
from signalops.relational import Relational
from signalops.spectral import Spectral
from signalops.windows import gpu_select, image_score, AREAS, PRIMARY

from . import bank
from .catalog import CONTROLS, EXTRA, OPS, permission


def tick():
    torch.cuda.synchronize()
    return time.perf_counter_ns()


def compute(name, query, model):
    if name in bank.INDEX:
        value, match = bank.predict(bank.INDEX[name][1],query,model)
        return {name:value.contiguous()}, {}, match
    if name in CONTROLS:
        rel = Relational(query, model)
        maps = query.maps({name})
        maps.update(rel.maps({name}))
        return maps, {**query.meta, **rel.meta}, None
    maps,meta = EXTRA[name].compute(name,query,model)
    return maps, meta, None


def fit(name, frames, uids, diagnostic):
    if name not in bank.INDEX:
        if name in ('R02','BlockPC'):
            _ = frames[0].y
        return (frames[0] if frames else None), {}, []
    k,kind = bank.INDEX[name]
    assert k == len(frames)
    feats = []
    for r in frames:
        feats.append(bank.features(kind,r))
        r._gabors.clear()
    model, info = bank.fit(kind,feats)
    loo = bank.leave_one_out(kind,frames,feats,uids) if diagnostic else []
    return model,info,loo


def reference(req, name, diagnostic=False):
    """Precompute from decoded references alone. The quality-only LOO is kept separate."""
    keys = req['reference']
    assert len(keys) == permission(name)
    if not keys:
        return None, dict(uids=[],ms=0,model_bytes=0,resident_delta=0,host_rgb=0), []
    uids = [k['uid'] for k in keys]
    pil = [decoded(key) for key in keys]
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    before = tick()
    effective = [resize(p,req['size']) for p in pil]
    frames = [frame(p) for p in effective]
    model,meta,_ = fit(name,frames,uids,False)
    ms = (tick()-before)*1e-6
    peak = torch.cuda.max_memory_allocated()-base
    assert all(rgb_hash(v)==key['effective'] for v,key in zip(effective,keys))
    runs = []
    if diagnostic and name in bank.INDEX:
        t = tick()
        second,info,runs = fit(name,frames,uids,True)
        assert info == meta and all(torch.equal(a,b) for a,b in zip(second,model))
        meta['diagnostic_ms'] = (tick()-t)*1e-6
        del second
    del effective,frames,pil
    if isinstance(model,tuple):
        model_bytes = sum(v.untyped_storage().nbytes() for v in model)
        host_rgb = 0
    else:
        model_bytes = sum(v.untyped_storage().nbytes() for v in vars(model).values() if torch.is_tensor(v))
        host_rgb = 3*model.pil.width*model.pil.height
    return model,dict(uids=uids,ms=ms,precompute_peak=peak,model_bytes=model_bytes,
                      host_rgb=host_rgb,resident_delta=torch.cuda.memory_allocated()-base,**meta),runs


def verify_maps(maps, names, size):
    assert set(maps) == set(names)
    ok = []
    for m in names:
        v = maps[m]
        assert v.shape == tuple(size[::-1]) and v.dtype == torch.float32 and v.is_cuda
        lo,hi = torch.aminmax(v)
        ok.append((lo>=0) & torch.isfinite(hi))
    assert bool(torch.stack(ok).all()), 'invalid response'


def forward(key, req, name, model):
    p = decoded(key)
    assert list(p.size)==req['native']
    im = resize(p,req['size'])
    assert rgb_hash(im) == key['effective']
    q = frame(im)
    t = tick()
    maps,diag,match = compute(name,q,model)
    solver_ms = (tick()-t)*1e-6
    verify_maps(maps,req['methods'],req['size'])
    canonical(diag)
    return maps,dict(diagnostics=diag,solver_ms=solver_ms),match


def query_record(req,key,model,raw,coords,matches):
    maps,meta,nearest = forward(key,req,req['op'],model)
    out = {}
    for m in req['methods']:
        val = maps[m].contiguous()
        rec,counts = gpu_select(val,key['uid'],*req['native'],AREAS,True)
        rec['integrals'] = compressed(coords,counts)
        buf = memoryview(val.cpu().numpy()).cast('B')
        rec['map_sha256'] = hashlib.sha256(buf).hexdigest()
        raw[m].write(buf)
        out[m] = rec
    if nearest is not None:
        assert nearest.dtype == torch.int32
        assert int(nearest.min())>=0 and int(nearest.max())<len(req['reference'])*nearest.numel()
        meta['nearest'] = dict(shape=list(nearest.shape),index=compressed(matches,nearest.cpu().numpy()))
    return dict(uid=key['uid'],effective=key['effective'],meta=meta,methods=out,failed=False)


@torch.no_grad()
def quality(directory,req,scratch):
    clock = t0()
    torch.cuda.reset_peak_memory_stats()
    methods,name = req['methods'],req['op']
    assert methods == OPS[name]['outputs']
    model,info,checks = reference(req,name,True)
    write(directory/'heldout.json',checks)
    with ExitStack() as stack:
        def fresh(p):
            return stack.enter_context(p.open('xb'))
        records = fresh(directory/'pred.jsonl')
        coords = fresh(directory/'grid.z')
        matches = fresh(directory/'matches.z')
        stores = {m:fresh(scratch/(m+'.f32')) for m in methods}
        for key in req['support']:
            maps,meta,_ = forward(key,req,name,model)
            scores = torch.stack([image_score(maps[m].contiguous()) for m in methods])
            assert bool(torch.isfinite(scores).all())
            records.write(canonical(dict(uid=key['uid'],effective=key['effective'],meta=meta,
                                         scores=dict(zip(methods,scores.tolist())),failed=False))+b'\n')
            del maps
        for key in req['queries']:
            row = query_record(req,key,model,stores,coords,matches)
            records.write(canonical(row)+b'\n')
    torch.cuda.synchronize()
    files = {n:sha(directory/n) for n in ('pred.jsonl','grid.z','matches.z','heldout.json')}
    seal = dict(request=digest(req), reference=info, queries=len(req['queries']),
                support=len(req['support']), methods=methods, files=files,
                peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),time=elapsed(clock))
    write(directory/'seal.json',seal)


def once(pil,key,req,m,model):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    t = time.perf_counter_ns()
    q = frame(resize(pil,req['size']))
    maps,_,_ = compute(m,q,model)
    answer,_ = gpu_select(maps[m],key['uid'],*pil.size,PRIMARY)
    opened = answer['score'] > req['thresholds'][m]
    ms = (tick()-t)*1e-6
    return dict(uid=key['uid'],method=m,ms=ms,peak_bytes=torch.cuda.max_memory_allocated(),
                resident_bytes=resident,incremental_bytes=torch.cuda.max_memory_allocated()-resident,
                reserved=torch.cuda.max_memory_reserved(),opened=opened,**answer)


@torch.no_grad()
def timing(directory,req):
    clock = t0()
    batch = [(key,decoded(key)) for key in req['queries']]
    for key,pil in batch:
        assert list(pil.size) == req['native'] and rgb_hash(resize(pil,req['size'])) == key['effective']
    metadata = {}
    for m in req['methods']:
        model,info,_ = reference(req,m)
        def call(k,pil):
            return once(pil,k,req,m,model)
        first = call(*batch[0])
        warm = [call(*batch[i%len(batch)])['ms'] for i in range(5)]
        metadata[m] = dict(reference=info,first=first,warmup_ms=warm)
        del model
    with (directory/'measurements.jsonl').open('xb') as output:
        for j in range(4):
            step = 1 if j%2==0 else -1
            for m in req['methods'][::step]:
                model,_,_ = reference(req,m)
                for key,pil in batch[::step]:
                    row = once(pil,key,req,m,model)
                    output.write(canonical(dict(repeat=j,**row))+b'\n')
                del model
    result = dict(request=digest(req),metadata=metadata,
                  measurements=sha(directory/'measurements.jsonl'),time=elapsed(clock))
    write(directory/'timer.json',result)


def main():
    role = sys.argv[1]
    t = time.perf_counter()
    info = backend()
    info['startup_ms'] = 1000*(time.perf_counter()-t)
    info['backend'] = 'torch/cuda, FP32, cudnn deterministic, cufft 128, single-thread host'
    print('E002_REPLY '+json.dumps(info),flush=True)
    for line in sys.stdin:
        params = json.loads(line)
        directory = Path(params['dir'])
        scratch = Path(params['scratch'])
        clock = t0()
        try:
            req = read(directory/'request.json')
            if role=='pilot':
                from .pilot import check
                check(directory,req)
            elif role=='quality':
                quality(directory,req,scratch)
            elif role=='timer':
                timing(directory,req)
            else:
                raise ValueError(role)
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            res = dict(ok=True,**info,**elapsed(clock))
        except BaseException:
            res = dict(ok=False,error=traceback.format_exc(),peak=torch.cuda.max_memory_allocated(),
                       **info,**elapsed(clock))
            traceback.print_exc()
        write(directory/(role+'-worker.json'),res)
        print('E002_REPLY '+json.dumps(res),flush=True)
        if not res['ok']:
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
