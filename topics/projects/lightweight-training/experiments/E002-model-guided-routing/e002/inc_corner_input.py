"""N8. A fixed derangement of the four 112x112 corner windows.

All images are real images at the original geometry. Intervention is at the
BF16 pixel input. We also reconstruct every input from the composite RGB.
No mask, timestamp or answer affects assignment or the resulting pixels.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from . import inc_gain_input as base
from .config import digest
from .inc_cascade import X_MANIFEST
from .inc_outside import guarded
from .runlog import write_json

CELLS=("00","V","N","P")
CORNERS=tuple(i for i in range(576) if min(i//24,23-i//24)<4 and min(i%24,23-i%24)<4)
assert len(CORNERS)==64


def mix(original,donor):
    """Raster cells, four consecutive child patches per cell."""
    assert original.shape==donor.shape==(2304,1176)
    assert original.dtype==donor.dtype==torch.bfloat16 and original.device==donor.device
    a=original.reshape(576,4,-1).clone()
    rows=list(CORNERS)
    a[rows]=donor.reshape_as(a)[rows]
    return a.reshape_as(original)


def combined(a,b):
    assert a.shape==b.shape==(672,672,3) and a.dtype==b.dtype==np.uint8
    c=a.copy()
    for y in (0,560):
        for x in (0,560):
            c[y:y+112,x:x+112]=b[y:y+112,x:x+112]
    return c


def jump(x):
    # Each new internal edge is 112 pixels long. At the inside vertex
    # there are two distinct adjacencies. Count each exactly once.
    delta=[]
    for array in (x,x.transpose(1,0,2)):
        for y in (0,560):
            for t in (112,560):
                delta.append(np.abs(array[y:y+112,t].astype(np.int16)-array[y:y+112,t-1]))
    assert len(delta)==8
    return float(np.mean(delta))


def allocation(by):
    groups=defaultdict(list)
    for k,z in by.items():
        groups[z["product"],z["camera"]].append(k)
    assert len(groups)==90
    for _,keys in sorted(groups.items()):
        keys.sort()
        assert len(keys)==4
        for i,k in enumerate(keys):
            p=by[k]
            n=by[keys[(i+1)%4]]
            b=by[keys[(i-1)%4]]
            assert len({z[side]["group_id"] for z in (p,n,b) for side in ("visible","normal")})==6
            assert n["support"]==b["support"]==p["support"]
            for role in ("normal","visible"):
                view=p[role]["view_id"]
                yield p,role,dict(zip(CELLS,(view,n["visible"]["view_id"],n["normal"]["view_id"],
                                       b["normal"]["view_id"]),strict=True))


def build(root,by,items,source):
    # Cache one camera at a time to keep the working set bounded.
    cache={}
    key=None
    for i,(p,role,donors) in enumerate(allocation(by)):
        current=p["product"],p["camera"]
        if key!=current:
            key=current
            cache.clear()
        for v in donors.values():
            if v in cache:
                continue
            x=base.image(root/"dataset/data"/items[v]["image"],source[v])
            px,_=base.render(x,"0")
            assert base.smooth.tensor_sha(px)==source[v]["sha0"]
            cache[v]=x,px
        clear=int(all(guarded(items[v]["coverage"])[0][list(CORNERS)].all()
                      for v in (p["visible"]["view_id"],donors["V"])))
        view=donors["00"]
        x,px=cache[view]
        for cell,v in donors.items():
            d,dx=cache[v]
            y=combined(x,d)
            mixed=mix(px,dx)
            check,_=base.render(y,"0")
            assert torch.equal(mixed,check)
            sha=base.smooth.tensor_sha(mixed)
            assert cell!="00" or sha==source[view]["sha0"]
            yield dict(pair_id=p["pair_id"],role=role,view_id=view,cell=cell,donor=v,
                       sha=sha,seam=jump(y),clear=clear,rgb=base.tone.pixel_hash(y),
                       changed=int(np.any(mixed.view(576,-1).view(torch.int16).numpy()!=
                                          px.view(576,-1).view(torch.int16).numpy(),axis=1).sum()))
        if (i+1)%180==0:
            print(i+1,flush=True)


def index(root):
    d=root/"summary/corner-input"
    info=json.loads((d/"audit.json").read_bytes())
    assert info["module"]==digest(__file__) and info["manifest"]==X_MANIFEST and info["n"]==360
    assert info["helper"]==digest(base.__file__)
    path=base.audited(d/"views.jsonl",info["sha"]["views.jsonl"],{})
    rows=list(map(json.loads,path.open()))
    out={(z["view_id"],z["cell"]):z for z in rows}
    assert len(out)==len(rows)==2880
    return out


def run(root,out):
    root=root.resolve(strict=True)
    out=out.resolve()
    assert __debug__ and out.parent==root/"summary" and not out.exists()
    proof={}
    manifest,by,items,expected=base.prepare(root,proof)
    assert manifest==X_MANIFEST
    src=base.index(root)
    for k in ("audit.json","views.jsonl"):
        base.audited(root/"summary/gain-input"/k,None,proof)
    assert {k:z["sha0"] for k,z in src.items()}==expected
    rows=list(build(root,by,items,src))
    assert len(rows)==len({(z["view_id"],z["cell"]) for z in rows})==2880
    assert all((z["cell"]=="00" and z["changed"]==0) or
               (z["cell"]!="00" and 0<=z["changed"]<=64) for z in rows)
    out.mkdir()
    path=out/"views.jsonl"
    with path.open("x") as f:
        for z in rows:
            print(json.dumps(z,sort_keys=True,allow_nan=False),file=f)
    info=dict(manifest=manifest,n=len(by),source=str(root/"dataset"),command=shlex.join(sys.orig_argv),
              module=digest(__file__),helper=digest(base.__file__),inputs=proof,sha={path.name:digest(path)},
              cells=CELLS,counts={c:sum(z["cell"]==c for z in rows) for c in CELLS},
              clear_pairs=len({z["pair_id"] for z in rows if z["clear"]}),
              unchanged=sum(z["cell"]!="00" and z["changed"]==0 for z in rows),
              notes="Clear requires recipient and successor visible masks to clear the four corners by a cell. "
                    "P is the predecessor normal. Jump uses eight RGB seams on the 672-square image.")
    write_json(out/"audit.json",info)
    print({k:info[k] for k in ("n","counts","clear_pairs","unchanged")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
