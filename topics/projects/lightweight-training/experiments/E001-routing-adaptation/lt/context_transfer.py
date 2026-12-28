"""Z6. Estimate a change of vision context using one normal support encoded two ways."""
from functools import lru_cache

import torch
from torch.nn import functional as F

from .score_io import check
from .tile_views import TileHost
from .routes import Routes
from .host import make_slots
from .evidence import add_evidence

VERSION="reference-context-v1"
MODES=("identity","aligned","reverse","quadrant","within","mean","spatial","random")
NAMES=tuple("transfer_"+s for s in MODES)


@lru_cache(maxsize=2)
def random_field(width,device):
    rng=torch.Generator(device="cpu").manual_seed(601228)
    return torch.randn(256,width,generator=rng,dtype=torch.float32,device="cpu").to(device)


@torch.no_grad()
def edit(query_tile_z,ref_whole_z,ref_tile_z,mode):
    """Edit in float64 before explicit FP32 to BF16 rounding. All active arms match the aligned angle per site."""
    q,a,b=query_tile_z,ref_whole_z,ref_tile_z
    check(mode in MODES and q.ndim==2 and len(q)==256 and q.shape==a.shape==b.shape and
          q.device==a.device==b.device and q.dtype==a.dtype==b.dtype==torch.bfloat16,
          "Z6 expects registered BF16 grids")
    if mode=="identity":
        return q
    norms=torch.stack([t.double().norm(dim=1,keepdim=True) for t in (q,a,b)])
    check((norms>0).all() and torch.isfinite(norms).all(),"Z6 invalid grid")
    u=q.double()/norms[0]
    d=a.double()/norms[1]-b.double()/norms[2]
    target=u+d
    check((target.norm(dim=1)>1e-6).all(),"Z6 degenerate target")
    target=F.normalize(target,dim=-1)
    if mode=="aligned":
        return (norms[0]*target).float().to(q.dtype)
    cos=(target*u).sum(-1,keepdim=True)
    sin=(target-cos*u).norm(dim=-1,keepdim=True)
    if mode=="reverse":
        v=-d
    elif mode in ("quadrant","within"):
        v=d[torch.arange(256,device=q.device)^(136 if mode=="quadrant" else 68)]
    elif mode=="random":
        v=random_field(q.shape[-1],q.device).double()
    else:
        mean=d.mean(0,keepdim=True)
        v=mean if mode=="mean" else d-mean
    tangent=v-(v*u).sum(-1,keepdim=True)*u
    check(((tangent.norm(dim=1,keepdim=True)>1e-6)|(sin<1e-6)).all(),
          "Z6 undefined matched direction")
    out=cos*u+sin*F.normalize(tangent,dim=-1)
    return (norms[0]*out).float().to(q.dtype)


def validate(c):
    check(c.get("context_transfer")==VERSION and c["action"]=="eval" and c["require_cache"] and
          c["start"]==0 and c["stop"] is None and c["stride"]==1 and c["side"]==448 and
          c["taps"]==[16] and c["k"]==64 and c["slots"]==[0] and c["ref_k"]==[16] and
          c["panels"]==["dev1","dev2"] and c["micro_eval"]==4 and
          c["fields"]==["vis","type","loc","binding"] and c.get("feature") in (None,"map")
          and c["arch"]=="m512" and c["adapter"]=="z6_"+("e1_map" if c.get("feature") else "m512"),
          "Z6 needs fixed TW, first support, B4 at K64")
    check(not any(c.get(k) for k in ("control","key_access","key_share","prefix_distance","bridge",
              "tile_views","tile_factor","resolution","route_k","map_factor","reference_factor",
              "rank_transport","math_lm","pixel_mirror","scan_order","mass_base","spatial","pool",
              "selector","distractors","coordinate_edit","vision_position","order","swap","w2",
              "signal_split")), "Z6 intervention collision")
    check(len(set(c["routes"]))==len(c["routes"])>0 and set(c["routes"])<=set(NAMES),
          "invalid Z6 routes")


class ContextHost(TileHost):
    def __init__(self,host):
        super().__init__(host,"TW")

    def trace(self,row):
        base=super().trace(row)
        double=TileHost(self.host,"TT").trace(row)
        check(base["query"]==double["query"],"Z6 query mismatch")
        return dict(version=VERSION,language_grid=base["language_grid"],query=base["query"],
                    reference=base["reference"],auxiliary=double["reference"])

    def images(self,row,slots=(0,),*,cache=True,must_hit=True):
        check(tuple(slots)==(0,) and cache and must_hit,"Z6 never builds caches")
        ref,query=self._images(row)
        check(query[3]=="tile" and ref[3]=="whole","wrong Z6 path")
        routes=Routes(self._features(*query,True),[self._features(*ref,True)])
        routes.auxiliary=self._features(*ref[:3],"tile",True)["z"]
        return routes


@torch.no_grad()
def slots(routes,name,k,c):
    validate(c)
    check(name in c["routes"] and k==64 and routes.hw==(16,16) and len(routes.refs)==1,
          "wrong active Z6 route")
    mode=name.removeprefix("transfer_")
    out=make_slots(routes,"wide",k,c["ref_k"])
    slot=out[-1]
    idx=slot["idx"]
    check(len(idx)==k and idx.tolist()==sorted(set(idx.tolist())),"Z6 index order")
    if c.get("feature"):
        add_evidence(routes,slot,"map")
    before=slot["z"]
    after=edit(routes.z,routes.refs[0]["z"],routes.auxiliary,mode)[idx]
    cos=F.cosine_similarity(before.float(),after.float(),dim=1)
    ratio=after.float().norm(dim=1)/before.float().norm(dim=1)
    check(torch.isfinite(cos).all() and (ratio-1).abs().max()<0.005,"Z6 edit norm error")
    slot["z"]=after
    slot["meta"]["context_transfer"]=dict(mode=mode,cos=cos.tolist(),norm_ratio=ratio.tolist())
    return out
