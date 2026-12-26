"""Per-process services. The RGB-only branch never imports GT or joins a roster."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import torch

from signalops.frontend import backend as init, decoded, frame, resize, rgb_hash
from signalops.provenance import ROOT, digest, read, write
from signalops.windows import AREAS, gpu_select
from .hardware import backend_state


def backend():
    info = init()
    return dict(info,**{'precision':backend_state()})


@torch.no_grad()
def real_probe(path, req):
    """On ordered probe images compare the shared and isolated production paths."""
    from explore import worker
    names = req['methods']
    assert worker.PACKS[req['op']]==names and not req['support'] and len(req['queries'])==2
    torch.cuda.reset_peak_memory_stats()
    model,meta,_ = worker.reference(req,names)
    cases = []
    for key in req['queries']:
        pil = decoded(key)
        image = resize(pil,req['size'])
        assert rgb_hash(image)==key['effective'] and list(pil.size)==req['native']
        maps,diag,_ = worker.responses(names,frame(image),model)
        worker.verify_maps(maps,names,req['size'])
        values = {}
        for m in names:
            isolated,_,_ = worker.responses([m],frame(image),model,audit=False)
            worker.verify_maps(isolated,[m],req['size'])
            assert torch.equal(isolated[m],maps[m]), (m,key['uid'],'shared/isolated mismatch')
            selected,_ = gpu_select(maps[m],key['uid'],*req['native'],AREAS)
            duplicate,_ = gpu_select(isolated[m],key['uid'],*req['native'],AREAS)
            assert selected==duplicate
            content = memoryview(maps[m].contiguous().cpu().numpy())
            values[m] = dict(**selected,map_sha256=hashlib.sha256(content).hexdigest())
            del isolated
        cases.append(dict(uid=key['uid'],effective=key['effective'],values=values))
        del maps
    write(path/'probe.json',dict(request=digest(req),reference=meta,cases=cases,
                                 peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()))


def main():
    assert __debug__ and not (ROOT/'stages/P3').exists()
    assert (ROOT/'stages/redistribution/lock.json').is_file()
    role = sys.argv[1]
    if role=='pixel':
        # This service alone attaches the private C1/scene resolver to the original AP code.
        from . import pixel
        from .prepare import identities
        from signalops import frontend, pixels
        frontend.backend = backend
        pixels.identities = identities
        return pixel.main()
    from .worker import configured
    with configured() as worker:
        worker.backend = backend
        if role in ('holdout','probe'):
            if role=='holdout':
                from .loo import run_holdout
                worker.pilot = run_holdout
            else:
                worker.pilot = real_probe
            # Reuse the anonymous request loop, retaining the true role on the parent receipt.
            sys.argv[1] = 'pilot'
        assert sys.argv[1] in ('pilot','timer','quality')
        return worker.main()


if __name__=='__main__':
    sys.exit(main())
