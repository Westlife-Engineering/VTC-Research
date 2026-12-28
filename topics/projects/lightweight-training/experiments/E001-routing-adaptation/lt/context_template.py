"""Z7. A train-only context template excludes the support product at inference."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from . import context_field as field
from .context_transfer import MODES, random_field
from .evidence import add_evidence
from .host import make_slots
from .locks import ROOT, digest
from .score_io import check
from .tile_views import TileHost

VERSION="training-context-v1"
NAMES=tuple("template_"+s for s in MODES)


@torch.no_grad()
def edit(query_tile_z,template,mode):
    """Use the excluded-product field itself for both the intervention and angular controls."""
    q=query_tile_z
    check(mode in MODES and q.ndim==2 and len(q)==256 and q.dtype==torch.bfloat16 and
          q.device==template.device and q.shape==template.shape and template.dtype==torch.float32,
          "Z7 expects one FP32 template with the same grid as the query")
    if mode=="identity":
        return q
    n=q.double().norm(dim=1,keepdim=True)
    u=q.double()/n
    d=template.double()
    goal=u+d
    check((n>0).all() and torch.isfinite(goal).all() and (goal.norm(dim=-1)>1e-6).all(),
          "degenerate Z7 grid")
    goal=F.normalize(goal,dim=-1)
    if mode=="aligned":
        return (n*goal).float().to(q.dtype)
    if mode=="reverse":
        v=-d
    elif mode in ("quadrant","within"):
        v=d[torch.arange(256,device=q.device)^(136 if mode=="quadrant" else 68)]
    elif mode=="random":
        v=random_field(q.shape[-1],q.device).double()
    else:
        mean=d.mean(0,keepdim=True)
        v=mean if mode=="mean" else d-mean
    cos=(goal*u).sum(dim=-1,keepdim=True)
    sin=(goal-cos*u).norm(dim=-1,keepdim=True)
    t=v-(u*v).sum(dim=-1,keepdim=True)*u
    check(((t.norm(dim=-1,keepdim=True)>1e-6)|(sin<1e-6)).all(),"degenerate Z7 tangent")
    return (n*(cos*u+sin*F.normalize(t,dim=-1))).float().to(q.dtype)


def validate(c):
    check(c.get("context_template")==VERSION and c["action"]=="eval" and c["require_cache"] and
          c["start"]==0 and c["stop"] is None and c["stride"]==1 and c["side"]==448 and
          c["taps"]==[16] and c["k"]==64 and c["slots"]==[0] and c["ref_k"]==[16] and
          c["panels"]==["dev1","dev2"] and c["micro_eval"]==4 and
          c["fields"]==["vis","type","loc","binding"] and c.get("feature") in (None,"map")
          and c["arch"]=="m512" and c["adapter"]=="z7_"+("e1_map" if c.get("feature") else "m512"),
          "Z7 needs fixed TW, first support, B4 at K64")
    check(not any(c.get(k) for k in ("control","key_access","key_share","prefix_distance","bridge",
              "tile_views","tile_factor","resolution","route_k","map_factor","reference_factor",
              "rank_transport","math_lm","pixel_mirror","scan_order","mass_base","spatial","pool",
              "selector","distractors","coordinate_edit","vision_position","order","swap","w2",
              "split_signal","binding_signal","context_field_cache","context_transfer")),
          "Z7 intervention collision")
    check(len(set(c["routes"]))==len(c["routes"])>0 and set(c["routes"])<=set(NAMES),
          "invalid Z7 routes")


def load_templates(c):
    file=Path(c["template_file"])
    s=file.parent/"summary.json"
    check(file.name=="x.pt" and file.parent.parent==ROOT/"scores" and
          digest(file)==c["template_sha256"] and digest(s)==c["template_summary_sha256"],
          "Z7 field digest mismatch")
    meta=json.loads(s.read_bytes())
    check(meta["plan"]==field.PLAN and meta["manifest"]==field.SHA and
          meta["selected"]==field.SELECTED_SHA and meta["outputs"]=={"x.pt":c["template_sha256"]}
          and len(meta["inputs"])==120 and meta["run"]["run"] in c["parents"],"Z7 field provenance")
    state=torch.load(file,map_location="cpu",weights_only=True)
    z=state["template"]
    check(state["manifest"]==field.SHA and state["selected"]==field.SELECTED_SHA and
          len(z)==24 and set(z)=={v["product"] for v in meta["inputs"]},"Z7 excluded products")
    for key,v in z.items():
        check(v.shape==(256,3584) and v.dtype==torch.float32 and v.isfinite().all()
              and field.signature(v)==meta["tensors"][key] and
              list(map(list,field.halves(z,key)))==meta["halves"][key],"Z7 template selection")
    return z,meta["tensors"]


class TemplateHost(TileHost):
    def __init__(self,host,c):
        super().__init__(host,"TW")
        self.templates,self.identifiers=load_templates(c)
        self.bank={p:t.to(host.device) for p,t in self.templates.items()}

    def trace(self,row):
        base=super().trace(row)
        p=base["reference"]["view_id"].split("/")[0]
        check(p==row["category"] and p in self.identifiers,"Z7 support identity")
        return dict(version=VERSION,excluded=p,digest=self.identifiers[p],base=base)

    def images(self,row,slots=(0,),*,cache=True,must_hit=True):
        check(cache and must_hit,"Z7 read-only")
        routes=super().images(row,slots,cache=cache,must_hit=must_hit)
        product=self.trace(row)["excluded"]
        routes.template=self.bank[product]
        routes.template_sha256=self.identifiers[product]
        return routes


@torch.no_grad()
def slots(routes,name,k,c):
    validate(c)
    check(name in c["routes"] and k==64 and routes.hw==(16,16) and len(routes.refs)==1,
          "wrong active Z7 route")
    mode=name.removeprefix("template_")
    out=make_slots(routes,"wide",k,c["ref_k"])
    slot=out[-1]
    idx=slot["idx"]
    check(len(idx)==k and idx.tolist()==sorted(set(idx.tolist())),"Z7 index order")
    if c.get("feature"):
        add_evidence(routes,slot,"map")
    before=slot["z"]
    after=edit(routes.z,routes.template,mode)[idx]
    cos=F.cosine_similarity(before.float(),after.float(),dim=1)
    ratio=after.float().norm(dim=1)/before.float().norm(dim=1)
    check(torch.isfinite(cos).all() and (ratio-1).abs().max()<0.005,"Z7 edit norm error")
    slot["z"]=after
    slot["meta"]["context_template"]=dict(mode=mode,cos=cos.tolist(),norm_ratio=ratio.tolist(),
                                         template_sha256=routes.template_sha256)
    return out
