"""Anonymous single-query service. Window scores always come from the unmodified locator map."""
from __future__ import annotations
import hashlib
import sys
import time
from contextlib import ExitStack,contextmanager
import torch

from signalops.frontend import decoded, resize, rgb_hash, frame, compressed
from signalops.spectral import Spectral
from signalops.provenance import ROOT,write,canonical,sha,digest,t0,elapsed
from signalops.windows import gpu_select,AREAS,PRIMARY
from expansion.worker import tick,verify_maps
from explore import worker
from .catalog import METHODS,PACKS,LOCATION,SWAPS
from .operators import measurements


def evaluate(names,query):
    maps,scores,diag = measurements(names,query)
    assert set(maps)==set(scores)==set(names)
    assert all(torch.equal(maps[m],maps['Q11']) for m in LOCATION)
    assert all(scores[m]==scores['PhiD'] for m in SWAPS)
    assert all(0<=x<float('inf') for x in scores.values())
    return maps,scores,diag


@torch.no_grad()
def quality(path,req,scratch):
    names = req['methods']
    assert not req['reference'] and names==PACKS[req['op']]
    clock = t0()
    torch.cuda.reset_peak_memory_stats()
    _,info,folds = worker.reference(req,names,True)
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
                original = decoded(key)
                assert list(original.size)==req['native']
                image = resize(original,req['size'])
                assert rgb_hash(image)==key['effective']
                q = frame(image)
                start = tick()
                maps,scores,diag = evaluate(names,q)
                duration = (tick()-start)*1e-6
                verify_maps(maps,names,req['size'])
                meta = dict(diagnostics=diag,packet_ms=duration)
                row = dict(uid=key['uid'],effective=key['effective'],failed=False,meta=meta)
                if role=='support':
                    row['scores'] = scores
                else:
                    values = {}
                    for m in names:
                        v = maps[m].contiguous()
                        item,counts = gpu_select(v,key['uid'],*req['native'],AREAS,True)
                        item['integrals'] = compressed(coords,counts)
                        if m in LOCATION:
                            assert item['score']==scores['Q11']
                        item['locator_top'] = item['score']
                        item['score'] = scores[m]
                        view = memoryview(v.cpu().numpy()).cast('B')
                        item['map_sha256'] = hashlib.sha256(view).hexdigest()
                        stores[m].write(view)
                        values[m] = item
                        del v,view
                    row['methods'] = values
                pred.write(canonical(row)+b'\n')
                del maps,q
    torch.cuda.synchronize()
    files = {n:sha(path/n) for n in ('pred.jsonl','grid.z','matches.z','heldout.json')}
    write(path/'seal.json',dict(request=digest(req),reference=info,queries=len(req['queries']),
          support=len(req['support']),methods=names,files=files,peak=torch.cuda.max_memory_allocated(),
          reserved=torch.cuda.max_memory_reserved(),time=elapsed(clock)))


def once(key,pil,req,m,model):
    assert model is None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    start = time.perf_counter_ns()
    q = frame(resize(pil,req['size']))
    if m=='Q11':
        # Exactly one native top-k call in the original control.
        maps = q.maps({'Q11'})
        answer,_ = gpu_select(maps[m],key['uid'],*pil.size,PRIMARY)
    else:
        maps,scores,_ = measurements([m],q,diagnostics=False)
        answer,_ = gpu_select(maps[m],key['uid'],*pil.size,PRIMARY)
        answer['score'] = scores[m]
    opened = answer['score']>req['thresholds'][m]
    ms = (tick()-start)*1e-6
    return dict(uid=key['uid'],method=m,ms=ms,peak_bytes=torch.cuda.max_memory_allocated(),
                resident_bytes=resident,incremental_bytes=torch.cuda.max_memory_allocated()-resident,
                reserved=torch.cuda.max_memory_reserved(),opened=opened,**answer)


@torch.no_grad()
def pilot(path,req):
    from expansion.pilot import texture
    names = req['methods']
    runs = []
    for w,h,constant in req['cases']:
        torch.cuda.reset_peak_memory_stats()
        q = texture(w,h,0,constant)
        start = tick()
        maps,scores,diag = evaluate(names,q)
        ms = (tick()-start)*1e-6
        verify_maps(maps,names,[w,h])
        for m in names:
            single,values,_ = measurements([m],Spectral(q.rgb.clone()),diagnostics=False)
            assert torch.equal(single[m],maps[m]) and values[m]==scores[m],(m,w,h)
            del single
        if constant:
            assert not maps['Q11'].any() and scores['PhiD']==scores['PhiNegTop']==0
        windows,_ = gpu_select(maps['Q11'],digest(['pilot']),w,h,AREAS)
        assert windows['score']==scores['Q11']
        runs.append(dict(size=[w,h],constant=constant,ms=ms,diag=diag,scores=scores,
                         windows=windows,peak=torch.cuda.max_memory_allocated()))
        del q,maps
    write(path/'pilot.json',dict(op=req['op'],protocol=req['protocol'],cases=runs))


@contextmanager
def configured():
    settings = dict(PACKS=PACKS,METHODS=METHODS,quality=quality,pilot=pilot,once=once)
    original = {name:getattr(worker,name) for name in settings}
    try:
        for k,v in settings.items():
            setattr(worker,k,v)
        yield worker
    finally:
        for k,v in original.items():
            setattr(worker,k,v)


if __name__=='__main__':
    assert (ROOT/'stages/dispersion/lock.json').exists()
    assert not any((ROOT/'stages'/s).exists() for s in ('extension','frequency','mechanism','sifting','P3'))
    with configured() as service:
        sys.exit(service.main())
