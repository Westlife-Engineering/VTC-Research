"""Z10. A fixed-length change in the position subspace after selection.

No anomaly or quadrant readout. Rotation leaves the two fitted probe coordinates
and the activation norm fixed in FP64. BF16 residuals are recorded separately.
"""
from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F

from . import coordinate_edit as z4
from .host import make_slots, tensor_hash
from .score_io import check

A2 = "d53e7877a51ce3116d6dcaab6c411813f9c10b0649734aa8e9e85f9f8c200ab3"
MODES = ("identity","native","permute","random","center","mean","turn","reverse")
NAMES = tuple("grid_"+m for m in MODES)
SEED = 20261228


def config():
    return dict(version="grid-amplify-v1",coordinate=z4.config(),seed=SEED,
                chord="half-slope-frobenius",permutation="single-cycle-pcg64",
                degenerate="hold")


def validate(c):
    check(c["grid_amplify"]==config() and c["action"]=="eval" and c["require_cache"]
          and c["start"]==0 and c["stop"] is None and c["stride"]==1 and c["side"]==448
          and c["taps"]==[16] and c["k"] in (16,64) and c["slots"]==[0] and c["ref_k"]==[16]
          and c["panels"]==["dev1","dev2"] and c["micro_eval"]==4 and c["deterministic"]
          and c["fields"]==["vis","type","loc","binding"] and c["init_sha256"]==A2
          and c["arch"]=="m512" and c["adapter"]=="z10_"+str(c["k"]),"Z10 frozen deployment")
    check(not any(c.get(t) for t in (
        "control","key_access","key_share","key_depth","prefix_distance","bridge","tile_views",
        "tile_factor","resolution","route_k","map_factor","reference_factor","rank_transport",
        "math_lm","pixel_mirror","scan_order","mass_base","spatial","pool","selector","distractors",
        "coordinate_edit","coordinate_cue","vision_position","order","swap","w2","split_signal",
        "binding_signal","context_field_cache","context_transfer","context_template","feature",
        "readout","quadrant_flip","conditioning","core_context","receiver")),"Z10 isolated")
    check(0<len(c["routes"])==len(set(c["routes"])) and set(c["routes"])<=set(NAMES),
          "Z10 method names")


@lru_cache(maxsize=2)
def donors(n):
    """Single cycle on sorted indices. Uses the same map for every image of this length."""
    check(n in (16,64),"Z10 budget")
    p=np.random.Generator(np.random.PCG64(SEED+n)).permutation(n)
    out=np.empty_like(p)
    out[p]=np.roll(p,-1)
    return tuple(map(int,out))


def directions(idx,mode):
    check(mode in MODES and len(idx) in (16,64),"Z10 method")
    xy=torch.stack((idx%16,idx//16),-1).double()/8-15/16
    if mode=="identity":
        return torch.zeros_like(xy)
    if mode=="center":
        return xy-xy.mean(0)
    if mode=="mean":
        return xy.mean(0).expand_as(xy)
    if mode=="permute":
        return xy[list(donors(len(idx)))]
    if mode=="turn":
        return torch.stack((-xy[:,1],xy[:,0]),-1)
    if mode=="reverse":
        return -xy
    return xy


def rotate(u,xy,w,dual,basis,chord):
    """Parallel transport of the perturbation is unnecessary. Each site uses its own tangent."""
    norm=z4.norm
    project=lambda a:(a@w)@dual.T
    parallel=project(u)
    radius=norm(u-parallel)
    check(2*radius.min()>chord and chord>0,"infeasible chord")
    unit=(u-parallel)/radius
    d=xy@basis.T
    perp=d-project(d)
    tangent=perp-(perp*unit).sum(-1,keepdim=True)*unit
    active=norm(tangent)>1e-12
    diameter=active.double()*chord
    cosine=1-.5*(diameter/radius).square()
    sine=(1-cosine.square()).clamp_min(0).sqrt()
    v=parallel+radius*(cosine*unit+sine*F.normalize(tangent,dim=-1))
    v=torch.where(active,v,u)
    check((norm(v)-1).abs().max()<1e-9 and ((v-u)@w).abs().max()<1e-9
          and (norm(v-u)-diameter).abs().max()<1e-9,"Z10 rotation")
    return v,active


@torch.no_grad()
def edit(z,idx,mode):
    check(z.shape==(len(idx),3584) and z.dtype==torch.bfloat16 and z.device==idx.device
          and idx.dtype==torch.long and idx.ndim==1 and len(idx) in (16,64)
          and torch.all(idx.diff()>0) and 0<=idx[0] and idx[-1]<256,"Z10 selected input")
    with torch.autocast(device_type=z.device.type,enabled=False):
        w,dual,slope,_,random,_=z4.system(z.device)
        xy=directions(idx,mode)
        n=z4.norm(z.double())
        u=z.double()/n
        chord=torch.linalg.vector_norm(slope)/2
        v,active=rotate(u,xy,w,dual,random if mode=="random" else slope,chord)
        out=torch.where(active,(v*n).to(z.dtype),z)
        actual=F.normalize(out.double(),dim=-1)
        audit=torch.cat((xy,z4.norm(v-u),z4.norm(actual-u),z4.norm(out.double())/n-1,
                         (actual-u)@w),dim=1)
        check(audit.isfinite().all() and audit[:,4].abs().max()<.005,"Z10 norm")
        return out,dict(mode=mode,original=tensor_hash(z),chord=chord.item(),
                        held=int((~active).sum()),measurements=audit.tolist())


@torch.no_grad()
def slots(routes,name,k,c):
    validate(c)
    check(name in c["routes"] and k==c["k"] and routes.hw==(16,16)
          and len(routes.refs)==1,"Z10 execution")
    result=make_slots(routes,"wide",k,c["ref_k"])
    q=result[-1]
    q["z"],q["meta"]["grid_amplify"]=edit(q["z"],q["idx"],name.removeprefix("grid_"))
    return result
