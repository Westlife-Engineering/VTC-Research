"""Local worst subpatch, then whole-support nearest neighbour (G7).

The selected subpatch is the locally worst one. It is not necessarily the
subpatch with the largest distance from *all* normal patches.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

import torch
from . import inc_routes as base
from .config import digest
from .features import TAPS
from .signals import topk_stable


def signal(x, name):
    family,level=name[:-2],int(name[-2:])
    if family not in ("g","gap") or level not in (16,24):
        raise ValueError(name)
    i=TAPS.index(level)
    local=x["dev"][i].float().view(-1)
    nearest=x["top5_cos"][i,:,0].float().view(-1)
    assert local.shape==nearest.shape==(576,)
    absolute=1.-nearest
    gap=local-absolute
    if not torch.isfinite(gap).all() or float(gap.min())<-.0001:
        raise ValueError("check local/whole matching")
    return absolute if family=="g" else gap


def route(arm,x,z,seed):
    mode,ref,*mod=arm.split(".")
    if mode not in ("g16","g24","gap16","gap24"):
        return base.route(arm,x,z,seed)
    if mod or ref not in ("pool","avg64","full"):
        raise ValueError(arm)
    dev=signal(x,mode)
    vi=torch.tensor(sorted(topk_stable(dev,24)),device=x["z"].device)
    q=x["z"].index_select(0,vi)
    r,ri,meta=base.reference(ref,z,x["z"],vi)
    assert r.dtype==q.dtype==z.dtype==torch.bfloat16
    assert torch.isfinite(q).all() and torch.isfinite(r).all()
    assert bool((vi.diff()>0).all()) and bool((ri.diff()>0).all())
    return r,ri,q,vi,dict(query_mode=mode,query_cells=vi.tolist(),ref_mode=ref,ref_anchors=ri.tolist(),
        reference=meta,expression=None,reference_stats=base.descriptor(r),query_stats=base.descriptor(q),
        query_deviation=dev[vi].tolist())


def direct():
    from . import inc_direct
    parser=argparse.ArgumentParser()
    for name in ("source","cache","cohort"):
        parser.add_argument("--"+name,type=Path,required=name!="cache")
    parser.add_argument("--support",default="R1",choices=["R1","R2"])
    parser.add_argument("--out",required=True,type=Path)
    a=parser.parse_args(sys.argv[2:])
    from .inc_score import load
    from .runlog import write_json
    old=inc_direct.scores
    try:
        inc_direct.scores=lambda x:{k:inc_direct.at(signal(x,k)) for k in ("g16","g24","gap16","gap24")}
        inc_direct.evaluate(a.source,a.cache,load(a.cohort),["qwen"],a.support,a.out)
        proof=a.out/"audit.json"
        meta=load(proof)
        write_json(proof,dict(meta,search=digest(__file__),support=a.support))
    finally:
        inc_direct.scores=old


def main():
    from . import inc_native
    if sys.argv[1:2]==["direct"]:
        return direct()
    saved=inc_native.routes
    try:
        inc_native.routes=sys.modules[__name__]
        inc_native.run(inc_native.arguments())
    finally:
        inc_native.routes=saved


if __name__=="__main__":
    main()
