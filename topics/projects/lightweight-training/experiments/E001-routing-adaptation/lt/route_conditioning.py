"""A4: zero-initialized feature-wise modulation for three known routing methods."""
from collections import Counter
import hashlib
import math

import torch
from torch import nn

from .host import make_slots

VERSION = "route-film-v1"
PANEL = "a2_stratified_3072"
SHA = "a1409ac7f8ff274676df7fdf3fd8017bf319c65a9e6288c78e57c17d1a54dee1"
NAMES = ("wide","div","pool")
MODES = ("true","shuffle","shared")
OFF = -1


def validate(c):
    assert c["conditioning"]==VERSION and c["code_policy"] in MODES
    assert c["arch"]=="m512" and c["side"]==448 and c["slots"]==[0] and c["ref_k"]==[16]
    assert c["deterministic"] and c["seed"]==42 and c["require_cache"] and c["taps"]==[16]
    assert c["k"] in (16,64) and (c["start"],c["stop"],c["stride"])==(0,None,1)
    assert not (set(c)&{"feature","mass_base","spatial","auxiliary","teacher","train_mass",
                        "tile_views","resolution","pool","receiver","route_k","training_code"})
    if c["action"]=="train":
        assert c["panels"]==[PANEL] and list(c["manifests"].values())==[SHA] and "init" not in c
        assert c["fields"]==["vis","type","loc"] and c["objects_per_step"]==8 and c["lr"]==1e-4
        assert c["routes"]==list(NAMES) and c["epochs"]==1
    else:
        assert c["action"]=="eval" and c["panels"]==["dev1","dev2"] and c.get("init")
        assert c["fields"]==["vis","type","loc","binding"] and c["micro_eval"]==4
        assert c["routes"]==deploy(c["code_policy"])


def deploy(mode):
    if mode not in MODES:
        raise ValueError(mode)
    # Global was absent, so compare neutral conditioning with the wide code.
    return [f"{r}__{p}" for r in NAMES for p in (("true","off") if mode=="shared" else
                                                  ("true","plus","minus","off"))]+["global__off","global__wide"]


def assign(order,mode):
    """Balance the placebo codes globally and nearly balance within each true route."""
    assert mode in MODES and len(order)%3==0
    for i,item in enumerate(order):
        assert item["route"]==NAMES[i%3] and "training_code" not in item
    if mode=="shuffle":
        for j in range(3):
            def key(i):
                return hashlib.sha256(f"a4/42/{order[i]['view_id']}".encode()).digest()
            for r,i in enumerate(sorted(range(j,len(order),3),key=key)):
                order[i]["training_code"]=(r+j)%3
    else:
        for i,item in enumerate(order):
            item["training_code"]=i%3 if mode=="true" else 0
    if mode!="shared":
        assert Counter(v["training_code"] for v in order)=={i:len(order)//3 for i in range(3)}


def decode(name,mode):
    if name not in deploy(mode):
        raise ValueError(name)
    r,p = name.split("__")
    if p=="off":
        return r,OFF
    if r=="global" or mode=="shared":
        return r,0
    return r,(NAMES.index(r)+{"true":0,"plus":1,"minus":2}[p])%3


def code_vector(code):
    if code==OFF:
        return (0.,0.,0.)
    if code not in (0,1,2):
        raise ValueError(code)
    return tuple((2 if i==code else -1)/math.sqrt(6) for i in range(3))


def slots(routes,name,k,c):
    if c["action"]=="train":
        route,code = name,c["training_code"]
        assert route in NAMES and code in range(3)
    else:
        route,code = decode(name,c["code_policy"])
    base = make_slots(routes,route,k,[16])
    last = base[-1]
    assert len(last["idx"])==k and "extra" not in last
    x = torch.tensor(code_vector(code),device=last["z"].device,dtype=torch.float32)
    last["extra"]=x.expand(k,-1)
    last["meta"]["route_code"]=code
    return base


class Conditioned(nn.Module):
    """Preserve the m512 initial weights and its residual arithmetic at gamma=beta=0."""
    def __init__(self,base,mode,k):
        super().__init__()
        assert base.name=="m512" and mode in MODES and k in (16,64)
        self.name = f"{VERSION}-{mode}-{k}"
        self.down,self.up,self.middle = base.down,base.up,base.middle
        self.table = nn.Parameter(self.up.weight.new_zeros(3,1024))

    def forward(self,z,code):
        assert z.ndim==2 and z.shape[1]==3584 and code.shape==(len(z),3)
        assert code.dtype==torch.float32 and not code.requires_grad
        raw = z.float()
        scale,shift = (code[0] @ self.table).chunk(2)
        h = self.middle(self.down(raw).unsqueeze(0)).squeeze(0)
        return (raw+self.up(h*(1.+scale)+shift)).to(z.dtype)
