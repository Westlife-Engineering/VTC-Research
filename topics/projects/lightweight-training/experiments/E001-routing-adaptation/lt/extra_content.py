"""K7: hold the K4 trajectory and the 16 core vectors fixed, change 48 other inputs."""
from functools import lru_cache

import numpy as np
import torch

from . import key_depth
from .host import make_slots, tensor_hash
from .score_io import check

VERSION="extra-content-v1"
MODES=("normal","permute")
ARMS=("core4","open4","early4","late4")
SEED=20261228


def parent_config(c):
    base=c["key_depth"]
    mode=c["extra_content"]
    w=c["content_weight"]
    check(c["content_version"]==VERSION and mode in MODES and w in ("wide","full")
          and c["adapter"]==f"k7_{w}_{mode}" and c["label"]==f"K7-{w}-{base}-{mode}"
          and c["stop"] is None and c["routes"]==[base+"__"+m for m in ARMS],
          "K7 method")
    check(not any(c.get(t) for t in ("grid_amplify","coordinate_cue","uniform_gate",
              "conditioning","receiver","core_context","context_template","vision_subset",
              "context_transfer","split_signal","binding_signal","order","pair_orders")),
          "K7 stand-alone")
    # Delegate only mask scheduling to K4. The externally visible adapter and evidence
    # retain the K7 names, including when a shared layout is created more than once.
    spec=dict(c,adapter="k4_"+w)
    key_depth.validate(spec)
    return spec


@lru_cache(maxsize=1)
def permutation():
    """One seeded cycle on the sorted 48 positions, without a fixed point."""
    cycle=np.random.Generator(np.random.PCG64(SEED)).permutation(48)
    out=np.empty_like(cycle)
    out[cycle]=np.roll(cycle,-1)
    return tuple(map(int,out))


def replace(q,core,normal,mode):
    idx,z=q["idx"],q["z"]
    inner=core["idx"]
    check(mode in MODES and len(idx)==64 and len(inner)==16 and torch.all(idx.diff()>0)
          and torch.all(inner.diff()>0) and 0<=idx[0] and idx[-1]<256
          and q["sources"]==[[i] for i in idx.tolist()]
          and z.shape==(64,3584) and normal.shape==(256,3584)
          and z.dtype==normal.dtype==torch.bfloat16 and z.device==normal.device,
          "K7 original content")
    keep=torch.isin(idx,inner)
    check(torch.equal(idx[keep],inner) and torch.equal(z[keep],core["z"]),"K7 core is a subset")
    extra=idx[~keep]
    pos=(~keep).nonzero(as_tuple=True)[0]
    out=z.clone()
    if mode=="normal":
        source="support0"
        donors=extra
        out[pos]=normal[donors]
    else:
        source="query"
        shift=pos[list(permutation())]
        donors=idx[shift]
        out[pos]=z[shift]
        check(torch.all(extra!=donors) and torch.equal(donors.sort().values,extra),"K7 alignment")
    origin=idx.clone()
    origin[pos]=donors
    check(torch.equal(out[keep],z[keep]) and torch.equal(origin[keep],inner),"K7 core changed")
    info=dict(mode=mode,core=inner.tolist(),extra=extra.tolist(),donor_idx=donors.tolist(),
              extra_source=source,original=tensor_hash(z))
    return dict(q,z=out,sources=[[i] for i in origin.tolist()],meta=dict(q["meta"],extra_content=info))


@torch.no_grad()
def slots(routes,name,k,c):
    parent_config(c)
    check(name==c["key_depth"] and k==64 and routes.hw==(16,16) and len(routes.refs)==1,
          "K7 images and budget")
    ref,q=make_slots(routes,name,k,c["ref_k"])
    return [ref,replace(q,routes.route(name,16),routes.refs[0]["z"],c["extra_content"])]


class Row(key_depth.Row):
    def __init__(self,c,host,routes,row):
        super().__init__(parent_config(c),host,routes,row)
        self.content=c["extra_content"]

    def run(self,name,slots,packed):
        info=slots[-1]["meta"]["extra_content"]
        check(info["mode"]==self.content and info["core"]==self.core["idx"].tolist(),
              "K7 layout")
        return super().run(name,slots,packed)
