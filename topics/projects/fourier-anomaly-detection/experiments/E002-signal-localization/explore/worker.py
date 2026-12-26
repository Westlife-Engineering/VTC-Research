"""Blind services for the post-plan Fourier investigations. No labels, filenames or raw scores."""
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
from expansion import worker as original
from expansion.worker import tick,verify_maps

from . import context,bands,placement
from .catalog import BASE,METHODS,NORMAL,PACKS


def responses(names, query, model, *, audit=True):
    k = METHODS[names[0]]['k']
    assert all(METHODS[m]['k']==k for m in names)
    if names[0] in NORMAL:
        assert len(names)==1
        return original.compute(names[0],query,model)
    if k:
        assert set(names)<=context.SPECS.keys() and len(model)==k
        return *context.compute(names,query,model,audit=audit),None
    assert model is None
    if names[0] in BASE:
        want = set(names)
        rel = Relational(query,None)
        maps = query.maps(want)
        maps.update(rel.maps(want))
        return maps,{**query.meta,**rel.meta},None
    if names[0] in bands.SPECS:
        return *bands.compute(names,query,diagnostics=audit),None
    return *placement.compute(names,query,diagnostics=audit),None


def reference(req,names,diagnostic=False):
    m = names[0]
    assert METHODS[m]['k']==len(req['reference'])
    if m in NORMAL or not req['reference']:
        return original.reference(req,m,diagnostic)
    keys = req['reference']
    ids = [key['uid'] for key in keys]
    source = [decoded(key) for key in keys]
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = tick()
    images = [resize(p,req['size']) for p in source]
    features = [context.prepare(frame(p)) for p in images]
    ms = (tick()-start)*1e-6
    assert all(list(v)==req['size'][::-1] for v in torch.stack([r[0] for r in features]).tolist())
    info = dict(uids=ids,ms=ms,precompute_peak=torch.cuda.max_memory_allocated()-before,
                model_bytes=sum(t.untyped_storage().nbytes() for row in features for t in row),host_rgb=0,
                resident_delta=torch.cuda.memory_allocated()-before)
    assert all(rgb_hash(v)==key['effective'] for v,key in zip(images,keys))
    heldout = []
    if diagnostic:
        start = tick()
        for i,uid in enumerate(ids):
            maps,diag = context.compute(names,frame(images[i]),features[:i]+features[i+1:])
            verify_maps(maps,names,req['size'])
            scores = {m:dict(mean=float(v.mean()),top=float(image_score(v))) for m,v in maps.items()}
            heldout.append(dict(uid=uid,train=ids[:i]+ids[i+1:],values=scores,diagnostics=diag))
            del maps
        info['diagnostic_ms'] = (tick()-start)*1e-6
    return features,info,heldout


def forward(key, req, model):
    pil = decoded(key)
    assert list(pil.size)==req['native']
    image = resize(pil,req['size'])
    assert rgb_hash(image)==key['effective']
    q = frame(image)
    start = tick()
    maps,diag,match = responses(req['methods'],q,model)
    duration = (tick()-start)*1e-6
    assert match is None
    verify_maps(maps,req['methods'],req['size'])
    return maps,dict(diagnostics=diag,packet_ms=duration)


@torch.no_grad()
def quality(path,req,scratch):
    names = req['methods']
    assert PACKS[req['op']]==names
    if req['op'] in NORMAL:
        # The bank control has identically the same implementation and LOO as §2.6.
        return original.quality(path,req,scratch)
    clock = t0()
    torch.cuda.reset_peak_memory_stats()
    model,info,folds = reference(req,names,True)
    write(path/'heldout.json',folds)
    with ExitStack() as stack:
        def new(p):
            return stack.enter_context(p.open('xb'))
        pred = new(path/'pred.jsonl')
        coords = new(path/'grid.z')
        new(path/'matches.z')
        stores = {m:new(scratch/(m+'.f32')) for m in names}
        for role in ('support','queries'):
            for key in req[role]:
                maps,meta = forward(key,req,model)
                row = dict(uid=key['uid'],effective=key['effective'],failed=False,meta=meta)
                if role=='support':
                    scores = torch.stack([image_score(maps[m].contiguous()) for m in names]).tolist()
                    row['scores'] = dict(zip(names,scores))
                else:
                    values = {}
                    for m in names:
                        v = maps[m].contiguous()
                        item,counts = gpu_select(v,key['uid'],*req['native'],AREAS,True)
                        item['integrals'] = compressed(coords,counts)
                        view = memoryview(v.cpu().numpy()).cast('B')
                        item['map_sha256'] = hashlib.sha256(view).hexdigest()
                        stores[m].write(view)
                        values[m] = item
                    row['methods'] = values
                    del v,view
                pred.write(canonical(row)+b'\n')
                del maps
    torch.cuda.synchronize()
    files = {n:sha(path/n) for n in ('pred.jsonl','grid.z','matches.z','heldout.json')}
    seal = dict(request=digest(req),reference=info,queries=len(req['queries']),support=len(req['support']),
                methods=names,files=files,peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),time=elapsed(clock))
    write(path/'seal.json',seal)


def once(key,pil,req,m,model):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    start = time.perf_counter_ns()
    q = frame(resize(pil,req['size']))
    assert list(q.rgb.shape[-2:])==req['size'][::-1]
    maps,_,_ = responses([m],q,model,audit=False)
    answer,_ = gpu_select(maps[m],key['uid'],*pil.size,PRIMARY)
    opened = answer['score']>req['thresholds'][m]
    ms = (tick()-start)*1e-6
    return dict(uid=key['uid'],method=m,ms=ms,peak_bytes=torch.cuda.max_memory_allocated(),
                resident_bytes=resident,incremental_bytes=torch.cuda.max_memory_allocated()-resident,
                reserved=torch.cuda.max_memory_reserved(),opened=opened,**answer)


@torch.no_grad()
def timing(path,req):
    clock = t0()
    batch = [(key,decoded(key)) for key in req['queries']]
    for key,pil in batch:
        assert list(pil.size)==req['native'] and rgb_hash(resize(pil,req['size']))==key['effective']
    meta = {}
    for m in req['methods']:
        model,info,_ = reference(req,[m])
        first = once(*batch[0],req,m,model)
        warm = [once(*batch[i%len(batch)],req,m,model)['ms'] for i in range(5)]
        meta[m] = dict(reference=info,first=first,warmup_ms=warm)
        del model
    with (path/'measurements.jsonl').open('xb') as f:
        for j in range(4):
            step = 1 if j%2==0 else -1
            for m in req['methods'][::step]:
                model,_,_ = reference(req,[m])
                for key,pil in batch[::step]:
                    row = once(key,pil,req,m,model)
                    f.write(canonical(dict(repeat=j,**row))+b'\n')
                del model
    write(path/'timer.json',dict(request=digest(req),metadata=meta,
          measurements=sha(path/'measurements.jsonl'),time=elapsed(clock)))


@torch.no_grad()
def pilot(path,req):
    from expansion.pilot import texture,test_search
    names = req['methods']
    first = names[0]
    k = METHODS[first]['k']
    runs = []
    for w,h,constant in req['cases']:
        torch.cuda.reset_peak_memory_stats()
        refs = [texture(w,h,i+1,constant) for i in range(k)]
        ids = [digest(['pilot',i]) for i in range(k)]
        if first in context.SPECS:
            model = [context.prepare(v) for v in refs]
            if w==371:
                for i in range(k):
                    result,_ = context.compute(names,refs[i],model[:i]+model[i+1:])
                    verify_maps(result,names,[w,h])
                    del result
        else:
            model,_,_ = original.fit(first,refs,ids,False)
        del refs
        q = texture(w,h,0,constant)
        start = tick()
        maps,diag,_ = responses(names,q,model)
        ms = (tick()-start)*1e-6
        verify_maps(maps,names,[w,h])
        for m in names:
            single,_,_ = responses([m],Spectral(q.rgb.clone()),model,audit=False)
            assert torch.equal(single[m],maps[m]),(m,w,h,'shared versus isolated')
            if constant:
                assert not maps[m].any(),(m,'constant',float(maps[m].max()))
            del single
        windows,_ = gpu_select(maps[first],ids[0] if ids else digest(['pilot']),w,h,AREAS)
        runs.append(dict(size=[w,h],constant=constant,ms=ms,diag=diag,
                         windows=windows,peak=torch.cuda.max_memory_allocated()))
        del q,maps,model
    summary = dict(op=first,protocol=req['protocol'],cases=runs)
    if first.endswith('Near'):
        summary['exact'] = test_search()
    write(path/'pilot.json',summary)


def main():
    role = sys.argv[1]
    t = time.perf_counter()
    info = backend()
    info['startup_ms'] = 1000*(time.perf_counter()-t)
    print('E002_REPLY '+json.dumps(info),flush=True)
    for line in sys.stdin:
        params = json.loads(line)
        path = Path(params['dir'])
        clock = t0()
        try:
            req = read(path/'request.json')
            if role=='pilot':
                pilot(path,req)
            elif role=='quality':
                quality(path,req,Path(params['scratch']))
            elif role=='timer':
                timing(path,req)
            else:
                raise ValueError(role)
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            res = dict(ok=True,**info,**elapsed(clock))
        except BaseException:
            traceback.print_exc()
            res = dict(ok=False,error=traceback.format_exc(),peak=torch.cuda.max_memory_allocated(),
                       **info,**elapsed(clock))
        write(path/(role+'-worker.json'),res)
        print('E002_REPLY '+json.dumps(res),flush=True)
        if not res['ok']:
            return 1
    return 0


if __name__=='__main__':
    sys.exit(main())
