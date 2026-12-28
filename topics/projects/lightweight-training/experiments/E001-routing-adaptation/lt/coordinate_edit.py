"""Z4. Factor a fixed spatial displacement into the linear readout and its kernel.
All edits act after frozen selection and before the inspection adapter. No labels or text.
"""
from functools import lru_cache
import numpy as np
import torch

from .coordinate_probe import coordinates
from .coordinate_probe_heads import load_head
from .host import make_slots, tensor_hash
from .locks import ROOT
from .score_io import check

FILE=ROOT/"scores/coordinate-probe-f8f9ee3b-045b-4292-8fa3-01811ec38cd2/coordinate_heads.npz"
SHA="a8c3d4b379ea47d86195f7448bfffad4972c3844b6a618d16f3ea1b33dc4777a"
MODES=("read","matched","both","kernel","random")
TARGETS={"WW":("horizontal","vertical","fold"),"TW":("restore","reverse")}
SEED=20261228


def config():
    return dict(head=str(FILE),sha256=SHA,extract="z",training="route",version="coordinate-edit-v1",
                seed=SEED,scale="slope_G",grid=16)


def names(source):
    return ["pos_original"]+["pos_"+a+"_"+m for a in TARGETS[source] for m in MODES]


def validate(c):
    check(c["coordinate_edit"]==config() and c["tile_views"] in TARGETS,"unsupported intervention")
    check(c["action"]=="eval" and c["require_cache"] and c["arch"]=="m512" and
          c["slots"]==[0] and c["side"]==448 and c["taps"]==[16] and c["micro_eval"]==4 and
          c["k"]==64 and c["ref_k"]==[16] and c["fields"]==["vis","type","loc","binding"] and
          c["panels"]==["dev1","dev2"] and c.get("feature") in (None,"map") and
          c["start"]==0 and c["stop"] is None and c["stride"]==1,"invalid coordinate protocol")
    check(c["adapter"]=="z4_"+c["tile_views"].lower()+"_"+("e1_map" if c.get("feature") else "m512")
          and 1<=len(c["routes"])==len(set(c["routes"])) and
          set(c["routes"])<=set(names(c["tile_views"])),"coordinate arms")
    check(not any(c.get(k) for k in ("control","resolution","w2","swap","scan_order","key_access",
              "rank_transport","reference_factor","map_factor","route_k","pool","prefix_distance",
              "bridge","tile_factor","mass_base","pixel_mirror","spatial","distractors","selector")),
          "combined control")


def displacements(g,l):
    check(g.shape==l.shape and g.shape[-1]==2,"expected xy")
    return dict(horizontal=g*g.new_tensor([-2,0]),vertical=g*g.new_tensor([0,-2]),
                fold=l-g,restore=g-l,reverse=l-g)


@lru_cache(maxsize=8)
def system(device):
    data=load_head(FILE,SHA)
    def cast(x):
        return torch.as_tensor(x,dtype=torch.float64,device=device)
    w,d,s,b=(cast(data[k]) for k in ("weight","dual","slope_G","bias"))
    grid=coordinates(16)
    random=cast(np.random.default_rng(SEED).normal(size=(len(w),2)))
    random=random/torch.linalg.vector_norm(random,dim=0)
    return w,d,s,b,random,displacements(cast(grid["G"]),cast(grid["L"]))


def norm(x):
    return torch.linalg.vector_norm(x,dim=-1,keepdim=True)


def change(u,xy,mode,w,dual,slope,random):
    """Return unit norm targets. Endpoint pairs have identical L2 distance before quantization."""
    check(mode in MODES and u.dtype==torch.float64 and u.ndim==2 and u.shape[0]==len(xy),"Z4 edit")
    def project(x):
        return (x@w)@dual.T
    parallel=project(u)
    orig=u-parallel
    radius=norm(orig)
    n=orig/radius
    delta=xy@slope.T
    displacement=project(delta)
    new=parallel+displacement
    def tangent(dx):
        perp=dx-project(dx)
        return perp-(perp*n).sum(-1,keepdim=True)*n
    latent=tangent(delta)
    both=new+latent+torch.sqrt(1.-norm(new).square()-norm(latent).square())*n
    read=new+torch.sqrt(1.-norm(new).square())*n
    if mode=="read":
        answer=read
    elif mode=="both":
        answer=both
    else:
        # Rotate only within ker(W.T), preserving both probe coordinates and the vector norm.
        direction=tangent(xy@random.T) if mode=="random" else latent
        diameter=norm((read if mode=="matched" else both)-u)
        cosine=1.-.5*(diameter/radius).square()
        sine=torch.sqrt(torch.clamp(1.-cosine.square(),min=0.))
        answer=parallel+radius*(cosine*n+sine*direction/norm(direction))
    target=xy@(slope.T@w) if mode in ("read","both") else torch.zeros_like(xy)
    check(bool(((norm(answer)-1.).abs()<1e-9).all() and
               (((answer-u)@w-target).abs()<1e-9).all()),"infeasible coordinate target")
    return answer,target


@torch.no_grad()
def transform(z,idx,name):
    check(z.shape==(64,3584) and z.dtype==torch.bfloat16 and idx.shape==(64,),"Z4 grid")
    w,dual,slope,bias,random,deltas=system(z.device)
    with torch.autocast(device_type=z.device.type,enabled=False):
        p=z.double()
        original_norm=norm(p)
        u=p/original_norm
        if name=="pos_original":
            out=z
            exact=u
            target=torch.zeros((len(idx),2),device=z.device,dtype=torch.float64)
        else:
            prefix,target_name,mode=name.split("_")
            check(prefix=="pos","Z4 route")
            exact,target=change(u,deltas[target_name][idx],mode,w,dual,slope,random)
            out=(original_norm*exact).to(z.dtype)
        t=out.double()
        v=t/norm(t)
        def probe(x):
            return torch.nn.functional.normalize(x.float(),dim=-1).double()@w+bias
        initial=probe(z)
        final=probe(out)
        err=(final-initial-target).abs()
        summary=torch.cat((target,initial,final,norm(exact-u),norm(v-u),
                           norm(t)/original_norm-1.),dim=1)
        check(bool(summary.isfinite().all()),"Z4 non-finite dose")
        return out,dict(original=tensor_hash(z),measurements=summary.tolist(),
                        max_error=err.max().item(),name=name)


def slots(routes,name,k,c):
    from .evidence import add_evidence
    validate(c)
    check(k==64 and name in c["routes"] and len(routes.refs)==1,"Z4 route mismatch")
    s=make_slots(routes,"wide",k,[16])
    q=s[-1]
    if c.get("feature"):
        add_evidence(routes,q,"map")
    q["z"],q["meta"]["coordinate_edit"]=transform(q["z"],q["idx"],name)
    return s
