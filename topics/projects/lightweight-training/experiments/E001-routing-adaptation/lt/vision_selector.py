"""Frozen VisionSelector-7B head, applied to the query's merger sequence only.

See records/VISION-SELECTOR.md for the training data, pins and differences from the full release.
The official mean over keys is evaluated after the matrix product, with no softmax or reassociation.
"""
from functools import lru_cache
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from safetensors import safe_open

from .locks import ROOT, MODEL, REVISION, digest, verify

RELEASE="JulietChoo/VisionSelector-Qwen2.5-VL-7B"
PIN="14fcfd71d53b56024efe0d4caf8f261c77ab1dd3"
COMMIT="0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1"
REPO=ROOT/"upstream"/("VisionSelector-"+COMMIT)
UPSTREAM=REPO/"qwen-evaluation"/"token_compression"/"selector_scorer.py"
SRC_HASH="393fcf7c504a6ffeaed6f2073269d9786c529d6a4c513ff648052c58c90abb14"
DIR=ROOT/"assets"/RELEASE.split("/")[1]/PIN
PART="model-00001-of-00004.safetensors"
PART_HASH="4adecadd7a21f2dd48972685ceb313d472655b8b417bc629c694e22f6bb09103"
INDEX="model.safetensors.index.json"
INDEX_HASH="39f4d9225d0cd8ad8de7534cfaabe77582be97ce915d83327b12ca36969a48f5"
PREFIX="visual.importance_scorer."
HEAD=DIR/"scorer.safetensors"
LOCK=DIR/"scorer.json"
SHAPES={a+"_proj."+b:shape for a in ("q","k") for b,shape in (("weight",(1792,3584)),("bias",(1792,)))}


def validate(weights):
    assert set(weights)==set(SHAPES)
    for name,shape in SHAPES.items():
        p=weights[name]
        assert p.shape==shape and p.dtype in (torch.bfloat16,torch.float32,torch.float16)
        assert not p.requires_grad and bool(p.isfinite().all())
    assert len({x.dtype for x in weights.values()})==1


def extract():
    """Read only the public safetensors file. Check the underlying tower against this workspace."""
    assert not torch.cuda.is_available()
    verify()
    assert digest(DIR/INDEX)==INDEX_HASH and digest(DIR/PART)==PART_HASH
    assert digest(UPSTREAM)==SRC_HASH
    src=json.loads((DIR/INDEX).read_bytes())["weight_map"]
    base=json.loads((MODEL/INDEX).read_bytes())["weight_map"]
    assert set(src)==set(base)|{PREFIX+k for k in SHAPES}
    keys=sorted(k for k in base if k.startswith("visual."))
    assert len(keys)==390 and {src[k] for k in keys}=={PART}
    bfile,={base[k] for k in keys}
    unmatched=[]
    with safe_open(str(DIR/PART),framework="pt",device="cpu") as s, \
            safe_open(str(MODEL/bfile),framework="pt",device="cpu") as b:
        assert set(s.keys())=={k for k,v in src.items() if v==PART}
        weights={k:s.get_tensor(PREFIX+k).clone() for k in SHAPES}
        validate(weights)
        for k in keys:
            x,y=s.get_tensor(k),b.get_tensor(k)
            if x.dtype!=y.dtype or not torch.equal(x,y):
                unmatched.append(dict(name=k,source=str(x.dtype),base=str(y.dtype),
                                      max_abs=float((x.float()-y.float()).abs().max())))
    if not HEAD.exists():
        save_file(weights,str(HEAD))
    head=load_file(str(HEAD))
    assert set(head)==set(weights) and all(torch.equal(head[k],p) for k,p in weights.items())
    result=dict(release=RELEASE,pin=PIN,commit=COMMIT,scorer_source=SRC_HASH,shard=PART_HASH,
                index=INDEX_HASH,sha256=digest(HEAD),vision_weights=len(keys),different=unmatched,
                host=REVISION,dtype=str(weights['k_proj.weight'].dtype),parameters=sum(x.numel() for x in weights.values()))
    if not LOCK.exists():
        with LOCK.open("x") as f:
            print(json.dumps(result,indent=2,sort_keys=True),file=f)
    assert json.loads(LOCK.read_bytes())==result
    print(digest(LOCK),result["sha256"],result["dtype"],result["parameters"],len(unmatched))
    assert not unmatched, "visual tower differs, review transfer scope"


def config():
    s=json.loads(LOCK.read_bytes())
    assert s["release"]==RELEASE and s["pin"]==PIN and s["commit"]==COMMIT
    assert s["host"]==REVISION and s["shard"]==PART_HASH and s["index"]==INDEX_HASH
    assert s["vision_weights"]==390 and not s["different"] and s["scorer_source"]==SRC_HASH
    return dict(checkpoint=str(HEAD),sha256=s["sha256"],receipt=digest(LOCK),revision=PIN,
                commit=COMMIT,apply="query",precision="bf16")


@lru_cache(maxsize=2)
def load(device,sha):
    assert digest(HEAD)==sha
    params=load_file(str(HEAD))
    validate(params)
    return {k:v.to(device=device,dtype=torch.bfloat16) for k,v in params.items()}


@torch.no_grad()
def scores(z,weights):
    assert z.ndim==2 and z.shape[1]==3584 and z.dtype==torch.bfloat16
    x=z[None]
    def project(name):
        return F.linear(x,weights[name+"_proj.weight"],weights[name+"_proj.bias"])
    q,k=project("q"),project("k")
    sim=torch.matmul(q,k.transpose(-1,-2))/math.sqrt(q.shape[-1])
    return sim.mean(dim=-1)[0]


@torch.no_grad()
def select(z,values,k):
    assert values.shape==(len(z),) and 0<k<len(z) and bool(values.isfinite().all())
    idx=values.topk(k).indices.sort().values
    cutoff=values[idx].amin()
    meta=dict(name="selector",hw=[16,16],k=k,cutoff=float(cutoff),strict=int((values>cutoff).sum()),
              tied=int((values==cutoff).sum()),scores=values.tolist())
    return dict(idx=idx,z=z[idx],sources=[[i] for i in idx.tolist()],meta=meta)


@lru_cache(maxsize=1)
def implementation(device,sha):
    """Isolate the checked upstream scorer in VS0 only. No backend or class patches."""
    from importlib.util import spec_from_file_location, module_from_spec
    assert digest(UPSTREAM)==SRC_HASH and device.type=="cuda"
    spec=spec_from_file_location("release",UPSTREAM)
    src=module_from_spec(spec)
    spec.loader.exec_module(src)
    with torch.random.fork_rng(devices=[]):
        reference=src.TransformerScorer(in_features=3584,hidden_dim=1792)
    reference.to(device=device,dtype=torch.bfloat16).requires_grad_(False).eval()
    reference.load_state_dict(load(device,sha),strict=True)
    return reference


def slots(routes,k,c):
    from .host import make_slots
    assert c["selector"]==config() and c["slots"]==[0] and c["ref_k"]==[16]
    assert c["taps"] in ([16],[8,16,24]) and c["side"]==448 and routes.n==256 and k in (16,64)
    assert c["action"] in ("train","eval") and c["require_cache"] and not c.get("pool")
    output=make_slots(routes,"full",k,c["ref_k"])
    params=load(routes.z.device,c["selector"]["sha256"])
    output[-1]=select(routes.z,scores(routes.z,params),k)
    if c.get("selector_check"):
        assert c["action"]=="eval" and c["stop"]==8 and c["panels"]==["dev1"]
        with torch.no_grad():
            official=implementation(routes.z.device,c["selector"]["sha256"])
            s=official(routes.z[None].detach()).squeeze(0)
            want=s.topk(max(1,int(len(s)*(k/256)))).indices.sort().values
        assert s.tolist()==output[-1]["meta"]["scores"] and torch.equal(want,output[-1]["idx"])
        assert torch.equal(routes.z[want],output[-1]["z"])
        output[-1]["meta"]["official_check"]=True
    return output


if __name__=="__main__":
    extract()
