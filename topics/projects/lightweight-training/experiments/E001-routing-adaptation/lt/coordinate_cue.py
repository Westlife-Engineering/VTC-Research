"""Z8. Project a training-only quadrant readout onto the native position directions of Z4."""
import math

import torch
from torch.nn import functional as F

from . import coordinate_edit as z4
from . import quadrant_signal as w1
from .host import make_slots, tensor_hash
from .score_io import check
from .spatial_readout import load_head, readout

VERSION="coordinate-cue-v1"
MODES=("identity","kernel","reverse","random","both","read","matched","grid")
NAMES=tuple("cue_"+s for s in MODES)
A2="d53e7877a51ce3116d6dcaab6c411813f9c10b0649734aa8e9e85f9f8c200ab3"


def config():
    return dict(version=VERSION,coordinate=z4.config(),signal=w1.config("w1_shape_q_local"),
                offset="axis-contrast-4sqrt2")


def validate(c):
    check(c.get("coordinate_cue")==config() and c["action"]=="eval" and c["require_cache"] and
          c["start"]==0 and c["stop"] is None and c["stride"]==1 and c["side"]==448 and
          c["taps"]==[16] and c["k"] in (16,64) and c["slots"]==[0] and c["ref_k"]==[16] and
          c["panels"]==["dev1","dev2"] and c["micro_eval"]==4 and c["deterministic"] and
          c["fields"]==["vis","type","loc","binding"] and c["init_sha256"]==A2 and
          c["arch"]=="m512" and c["adapter"]=="z8_"+str(c["k"]),"Z8 requires A2-original 192 B4")
    check(not any(c.get(k) for k in ("control","key_access","key_share","key_depth","prefix_distance",
              "bridge","tile_views","tile_factor","resolution","route_k","map_factor","reference_factor",
              "rank_transport","math_lm","pixel_mirror","scan_order","mass_base","spatial","pool",
              "selector","distractors","coordinate_edit","vision_position","order","swap","w2",
              "split_signal","binding_signal","context_field_cache","context_transfer","context_template",
              "feature","readout","quadrant_flip")),"Z8 independent arm")
    check(len(set(c["routes"]))==len(c["routes"])>0 and set(c["routes"])<=set(NAMES),
          "invalid Z8 routes")


def offset(preference,device):
    p=torch.as_tensor(preference,device=device,dtype=torch.float64)
    check(p.shape==(4,) and p.isfinite().all() and abs(p.sum())<1e-5 and
          (p.norm()==0 or abs(p.norm()-2)<1e-5),"Z8 centered normalized preference")
    axis=p.new_tensor([[-1,-1],[1,-1],[-1,1],[1,1]])
    return p@axis/(4*math.sqrt(2))


def grid_direction(u,idx,aligned,w,dual,slope):
    """Control that uses the recipient site's own position at the cue edit's distance."""
    project=lambda x:(x@w)@dual.T
    norm=z4.norm
    left=project(u)
    radius=norm(u-left)
    base=(u-left)/radius
    xy=torch.stack((idx%16, idx//16),-1).double()/8.-15./16.
    v=xy@slope.T
    v=v-project(v)
    v=F.normalize(v-(v*base).sum(-1,keepdim=True)*base,dim=-1)
    c=1-.5*(norm(aligned-u)/radius).square()
    s=torch.sqrt((1-c.square()).clamp_min(0))
    out=left+radius*(c*base+s*v)
    check((norm(out)-1).abs().max()<1e-9 and ((out-u)@w).abs().max()<1e-9 and
          (norm(aligned-u)-norm(out-u)).abs().max()<1e-8,"Z8 grid control")
    return out


@torch.no_grad()
def edit(z,idx,preference,mode):
    """Return BF16 activations and actual dosage. No textual or labelled input."""
    check(mode in MODES and len(idx) in (16,64) and z.shape==(len(idx),3584) and
          z.dtype==torch.bfloat16 and idx.device==z.device and idx.dtype==torch.long and
          idx.ndim==1 and (idx[1:]>idx[:-1]).all() and idx[0]>=0 and idx[-1]<256,
          "Z8 selected input")
    w,dual,slope,bias,random,_=z4.system(z.device)
    with torch.autocast(device_type=z.device.type,enabled=False):
        delta=offset(preference,z.device)
        xy=delta.expand(len(z),-1)
        n=z4.norm(z.double())
        u=z.double()/n
        if mode=="identity" or delta.norm()<1e-9:
            v=u
            target=torch.zeros_like(xy)
            out=z
        else:
            active="kernel" if mode in ("grid","reverse") else mode
            v,target=z4.change(u,xy,active,w,dual,slope,random)
            if mode=="reverse":
                # Reflect the kernel edit about the original kernel direction.
                # Recomputing 'both' with negative xy would change its diameter.
                parallel=(u@w)@dual.T
                axis=F.normalize(u-parallel,dim=-1)
                tangent=v-parallel-(v*axis).sum(-1,keepdim=True)*axis
                v=v-2*tangent
                check((z4.norm(v)-1).abs().max()<1e-9 and ((v-u)@w).abs().max()<1e-9,
                      "Z8 reflected kernel")
            if mode=="grid":
                v=grid_direction(u,idx,v,w,dual,slope)
            out=(v*n).to(z.dtype)
        probe=lambda a:F.normalize(a.float(),dim=-1).double()@w+bias
        before=probe(z)
        after=probe(out)
        measured=torch.cat([target,before,after,z4.norm(v-u),
                            z4.norm(F.normalize(out.double(),dim=-1)-u),z4.norm(out.double())/n-1],dim=-1)
        check(measured.isfinite().all() and measured[:,-1].abs().max()<.005,"Z8 dose")
        return out,dict(mode=mode,original=tensor_hash(z),offset=delta.tolist(),
                        measurements=measured.tolist(),max_error=(after-before-target).abs().max().item())


@torch.no_grad()
def slots(routes,name,k,c):
    validate(c)
    check(name in c["routes"] and k==c["k"] and routes.hw==(16,16) and len(routes.refs)==1,
          "wrong active Z8 route")
    out=make_slots(routes,"wide",k,c["ref_k"])
    q=out[-1]
    head=load_head(w1.PATH,w1.SHA,k,"shape_q")
    scores,_=readout(routes,q,"shape_q",head)
    preference=w1.normalized(scores)
    q["z"],info=edit(q["z"],q["idx"],preference,name.removeprefix("cue_"))
    q["meta"]["coordinate_cue"]=dict(**info,preference=preference.tolist(),scores=list(map(float,scores)))
    return out
