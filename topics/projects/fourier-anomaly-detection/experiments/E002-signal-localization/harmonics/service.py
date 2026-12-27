"""Anonymous follow-up service. The only GT resolver is in the separate pixel process."""
from __future__ import annotations

from contextlib import contextmanager
import sys
import torch

from expansion import modes
from explore import worker as shared
from redistribution import local as concentration
from redistribution.service import backend, real_probe
from signalops.frontend import decoded, frame, resize, rgb_hash
from signalops.provenance import ROOT, digest, read, sha, write, t0, elapsed
from signalops.windows import image_score, gpu_select, AREAS
from signalops.spectral import EPS, Spectral, _zero_mean, mirror_pad
from . import blocks, local, scale
from .catalog import METHODS, DIRECT, NORMAL, PACKS, HELD

_parent_reference = shared.reference
_parent_responses = shared.responses
_parent_pilot = shared.pilot


def _main_log_gabor(query):
    """Same gains, numerator, denominator and directional reductions, without the diagnostic maps."""
    y = _zero_mean(query.y).contiguous()
    if y.abs().amax().item()==0:
        return torch.zeros_like(y)
    spectrum = torch.fft.fft2(mirror_pad(y,32,32,32,32),norm='ortho')
    fx,fy,_,radial = modes._log_bank(*spectrum.shape,y)
    main = torch.zeros_like(y)
    largest = torch.zeros_like(y)
    parts = []
    for angle in modes._ANGLES:
        numerator,total,_ = modes._oriented_pc(spectrum,fx,fy,radial,angle)
        parts.append(numerator)
        torch.maximum(largest,total,out=largest)
    largest.add_(EPS)
    for v in parts:
        torch.maximum(main,v.div_(largest).clamp_max_(1),out=main)
    return main.contiguous()


def responses(names,query,model,*,audit=True):
    m = names[0]
    if m in local.SPECS:
        assert model is None
        return *local.compute(names,query,audit=audit),None
    if m=='LogGabor':
        assert names==[m] and model is None
        if not audit:
            return {m:_main_log_gabor(query)},{},None
        maps,diag = modes.compute(m,query)
        return {m:maps[m]},diag,None
    if m in scale.SPECS:
        return *scale.compute(names,query,model,audit=audit),None
    if m in blocks.SPECS:
        return *blocks.compute(names,query,model,audit=audit),None
    return _parent_responses(names,query,model,audit=audit)


@torch.no_grad()
def reference(req,names,diagnostic=False):
    bis = names[0] in blocks.SPECS
    if not bis and names[0] not in scale.SPECS:
        return _parent_reference(req,names,diagnostic)
    engine = blocks if bis else scale
    assert set(names)<=engine.SPECS.keys() and len(req['reference'])==16
    keys = req['reference']
    ids = [v['uid'] for v in keys]
    assert len(set(ids))==len(ids)
    source = [decoded(k) for k in keys]
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = shared.tick()
    images = [resize(im,req['size']) for im in source]
    extract = blocks.prepare if bis else scale.features
    refs = [extract(frame(im)) for im in images]
    table = None if bis else scale.distances(refs)
    model = blocks.fit(refs) if bis else scale.fit(refs,table)
    ms = (shared.tick()-start)*1e-6
    peak = torch.cuda.max_memory_allocated()-before
    assert all(rgb_hash(im)==k['effective'] for im,k in zip(images,keys,strict=True))
    info = dict(uids=ids,ms=ms,precompute_peak=peak,model_bytes=sum(t.untyped_storage().nbytes()
                for t in model if torch.is_tensor(t)),host_rgb=0)
    folds = []
    if diagnostic:
        start = shared.tick()
        for i,uid in enumerate(ids):
            # The per-image distances that remain are functions of the corresponding pair alone.
            reduced = blocks.fit(refs[:i]+refs[i+1:]) if bis else scale.fit(refs,table,i)
            maps,diag = engine.compute(names,frame(images[i]),reduced)
            shared.verify_maps(maps,names,req['size'])
            scores = {m:dict(mean=float(v.mean()),top=float(image_score(v))) for m,v in maps.items()}
            folds.append(dict(uid=uid,train=ids[:i]+ids[i+1:],values=scores,diagnostics=diag))
            del maps,reduced
        info['diagnostic_ms'] = (shared.tick()-start)*1e-6
    del table,refs
    info['resident_delta'] = torch.cuda.memory_allocated()-before
    return model,info,folds


@torch.no_grad()
def pilot(path,req):
    if req['op']!='K16NearScale':
        return _parent_pilot(path,req)
    from expansion.pilot import texture
    names = req['methods']
    cases = []
    for w,h,constant in req['cases']:
        torch.cuda.reset_peak_memory_stats()
        refs = [scale.features(texture(w,h,i+1,constant)) for i in range(16)]
        table = scale.distances(refs)
        model = scale.fit(refs,table)
        if w==371:
            smaller = refs[:5]+refs[6:]
            direct = scale.fit(smaller,scale.distances(smaller))
            assert all(torch.equal(x,y) for x,y in zip(direct,scale.fit(refs,table,5),strict=True))
            del direct,smaller
        del refs,table
        q = texture(w,h,0,constant)
        start = shared.tick()
        maps,diag,_ = responses(names,q,model)
        ms = (shared.tick()-start)*1e-6
        shared.verify_maps(maps,names,[w,h])
        for m in names:
            isolated,_,_ = responses([m],Spectral(q.rgb.clone()),model,audit=False)
            assert torch.equal(isolated[m],maps[m])
            if constant:
                assert not maps[m].any()
            del isolated
        windows,_ = gpu_select(maps[names[0]],digest(['pilot',0]),w,h,AREAS)
        cases.append(dict(size=[w,h],constant=constant,ms=ms,diag=diag,
                          windows=windows,peak=torch.cuda.max_memory_allocated()))
        del maps,model,q
    write(path/'pilot.json',dict(op=names[0],protocol=req['protocol'],cases=cases))


@torch.no_grad()
def holdout(path,req):
    assert req['op'] in HELD and req['methods']==PACKS[req['op']]
    assert not req['queries'] and not req['support'] and req==read(path/'request.json')
    start = t0()
    model,info,folds = reference(req,req['methods'],True)
    del model
    write(path/'heldout.json',folds)
    write(path/'seal.json',dict(request=digest(req),reference=info,methods=req['methods'],queries=0,support=0,
        files={'heldout.json':sha(path/'heldout.json')},time=elapsed(start),
        peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()))


@contextmanager
def configured(role):
    """Replace only the globals read by the existing pilot, timing and quality loops."""
    fields = dict(PACKS=PACKS,METHODS=METHODS,BASE=DIRECT,NORMAL=NORMAL,context=blocks,bands=concentration,
                  backend=backend,reference=reference,responses=responses,
                  pilot={'probe':real_probe,'holdout':holdout}.get(role,pilot))
    old = {k:getattr(shared,k) for k in fields}
    try:
        for k,v in fields.items():
            setattr(shared,k,v)
        yield
    finally:
        for k,v in old.items():
            setattr(shared,k,v)


def main():
    assert __debug__ and not (ROOT/'stages/P3').exists() and (ROOT/'stages/harmonics/lock.json').is_file()
    role = sys.argv[1]
    if role=='pixel':
        from redistribution import pixel
        from redistribution.prepare import identities
        from signalops import frontend,pixels
        frontend.backend = backend
        pixels.identities = identities
        return pixel.main()
    assert role in ('pilot','holdout','probe','quality','timer')
    with configured(role):
        if role in ('holdout','probe'):
            sys.argv[1]='pilot'
        return shared.main()


if __name__=='__main__':
    sys.exit(main())
