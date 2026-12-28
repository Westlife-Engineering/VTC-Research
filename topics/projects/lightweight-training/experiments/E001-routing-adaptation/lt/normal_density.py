"""N1: remove bounded shifts along a normal reference's two spatial derivatives."""
from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import time

import torch

from .routes_geometry import _input
from .routes_map import _cell, summarize

PLAN="69365ac62f1821fccb587027b27ad1b3dabb7218b589467d8a81070ad685f503"
ARMS=("wide","tangent","shift","channel","roll","innovation")


def derivatives(r):
    """Merged-cell raster and then local 2x2 raster, in both directions."""
    if r.ndim!=2 or r.shape[0]!=1024:
        raise ValueError("expected reference h16 with 1024 subpatches")
    grid=r.reshape(16,16,2,2,-1).transpose(1,2).reshape(32,32,-1)
    dy,dx=torch.gradient(grid,dim=(0,1),edge_order=1)
    def tangent(d):
        a=d.reshape(16,2,16,2,-1).transpose(1,2).reshape_as(r)
        return a-(a*r).sum(-1,keepdim=True)*r
    return tangent(dx),tangent(dy)


def displacement(u,x,y):
    """Solve for local displacement, then clip radially. No iterative fit."""
    a,b,c=(x*x).sum(1),(x*y).sum(1),(y*y).sum(1)
    p,q=(u*x).sum(1),(u*y).sum(1)
    trace=a+c
    det=a*c-b*b
    # Relative rank criterion avoids inverting a numerically singular 2x2 Gram matrix.
    full=det>16*torch.finfo(u.dtype).eps*trace.square()
    denom=torch.where(full,det,trace).clamp_min(torch.finfo(u.dtype).tiny)
    tx=torch.where(full,c*p-b*q,p)/denom
    ty=torch.where(full,a*q-b*p,q)/denom
    norm=(tx.square()+ty.square()).sqrt().clamp_min(1.)
    return tx/norm,ty/norm


def gain(u,x,y):
    a,b=displacement(u,x,y)
    fitted=x*a[:,None]+y*b[:,None]
    return ((u-.5*fitted)*fitted).sum(-1).clamp_min(0.)


def _estimate(routes,controls=False):
    q,r=_input(routes)
    best,j=(q@r.T).max(1)
    gap=1-best
    x,y=derivatives(r)
    u=q-r[j]
    reduction=gain(u,x[j],y[j])
    def adjust(v):
        return _cell((gap-v).clamp_min(0.))
    tangent=adjust(reduction)
    if not controls:
        return tangent
    from .routes_geometry_residual import innovation_evidence
    fields=dict(wide=_cell(gap),tangent=tangent,
                shift=adjust(gain(u,x.roll(512,0)[j],y.roll(512,0)[j])),
                channel=adjust(gain(u,x.roll(x.shape[1]//2,1)[j],y.roll(y.shape[1]//2,1)[j])),
                roll=adjust(reduction.roll(512,0)),innovation=innovation_evidence(routes)[1])
    # Diagnostic only. The scored maps are fixed before computing any rarity.
    sim=r@r.T
    sim.view(256,4,256,4).diagonal(dim1=0,dim2=2).fill_(-torch.inf)
    rarity=1-sim.amax(1)
    peak=gap.argmax()
    index=j[peak]
    return fields,dict(peak=int(peak),anchor=int(index),gap=float(gap[peak]),
                       reduction=float(reduction[peak]),rare=float(rarity[index]),
                       high=bool(rarity[index]>=torch.quantile(rarity,.75)))


@torch.no_grad()
def tangent_evidence(routes):
    """One 448 support. Return the mean of the two largest scores and the 256-cell field."""
    with torch.autocast(device_type=routes.z.device.type,enabled=False):
        result=_estimate(routes)
    return summarize(result),result


@torch.no_grad()
def tangent_slot(routes,k):
    from .routes import _top
    if k not in (16,64):
        raise ValueError("expected 16 or 64 query tokens")
    scores=tangent_evidence(routes)[1].tolist()
    ids=sorted(_top(scores,k))
    idx=torch.tensor(ids,device=routes.z.device,dtype=torch.long)
    return dict(idx=idx,z=routes.z[idx],sources=[[i] for i in ids],
                meta=dict(name="tangent",hw=list(routes.hw),k=k,selected_tangent=[scores[i] for i in ids]))


def cpu():
    if (not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES")!="" or
            not set(os.sched_getaffinity(0))<=set(range(8,12))):
        raise RuntimeError("use CPU 8-11 only, with assertions enabled")


@torch.no_grad()
def extract(out):
    from .locks import digest
    from .routes import Routes
    from .routes_map import spatial_evidence
    from .routes_map_extract import load,panel,SHA
    cpu()
    assert digest(out/"plan.md")==PLAN
    rows=panel()
    refs=lru_cache(maxsize=120)(load)
    start=time.monotonic()
    with (out/"maps.jsonl").open("x") as stream:
        for i,row in enumerate(rows):
            q,qkey,qsha=load(row["view_id"],row["image_sha256"])
            r,rkey,rsha=refs(row["support_view_ids"][0],row["support_sha256s"][0])
            pair=Routes(q,[r])
            maps,diag=_estimate(pair,True)
            assert tuple(maps)==ARMS and all(x.shape==(256,) and torch.isfinite(x).all() for x in maps.values())
            if i%32==0:
                assert torch.equal(maps["wide"],spatial_evidence(pair,"wide")[1])
                assert torch.equal(maps["tangent"],tangent_evidence(pair)[1])
                print(i,round(time.monotonic()-start,2),flush=True)
            item=dict(view=row["view_id"],group=row["group_id"],query=qkey,qsha=qsha,ref=rkey,
                      rsha=rsha,diag=diag,maps={k:v.tolist() for k,v in maps.items()})
            print(json.dumps(item,allow_nan=False,separators=(",",":")),file=stream)
    lock=dict(maps=digest(out/"maps.jsonl"),plan=PLAN,source=digest(Path(__file__)),
              manifest=SHA,count=len(rows),refs=refs.cache_info().currsize)
    print(lock,round(time.monotonic()-start,2),flush=True)
    with (out/"locked.json").open("x") as stream:
        print(json.dumps(lock),file=stream)


if __name__=="__main__":
    import sys
    extract(Path(sys.argv[1]))
