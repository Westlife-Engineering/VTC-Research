"""Frozen E006 signal extraction, preparation, and all-row projection.

The quality path may share one immutable tower output. The timer always requests
a fresh RGB preparation and a new instance of Fields for each arm.
"""
from __future__ import annotations
import hashlib
import importlib
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from bank import P61, MERGER, AP192, BankRouter
from bank.assets import HostBank, MODEL_REVISION, legacy_constants, legacy_indexes, FIELDS, TAPS
from bank.router import (_nearest, _patches, _residual_gram, _similarities, _upload)
from bank.policy import fit
from e007.features import normalize, unit_rows, patch_scores
from e007.vision import masked_forward
from ivt.model import Host, Prompt
from ivt.route import Arm
from ivt.spec import PROMPT

from control import R,sha,get,digest,put
from runio import sha_tensor
import minimal

native=importlib.import_module("bank.native")
native.RUN_ROOT=R
FULL="Full"
TAP=(8,16,24)
DIM=3584
FULL_GRID=(24,24)
BANK_METHODS=(P61,MERGER,AP192)


def prewarm():
    return native.native()._name, minimal.native()._name


def as_bf16(p):
    return p.dtype==torch.bfloat16 and p.device.type=="cuda"


class Product:
    """Frozen and deduplicated host-side reference tensors for one product."""
    def __init__(self,name,fields,*,pin=True):
        self.name=name
        self.raw={}
        folder=R/"bank"/name
        rec=get(folder/"verified.json")
        expected=legacy_indexes()[0]["banks"][name]
        assert rec["keyset"]==expected["keyset"] and rec["revision"]==MODEL_REVISION
        self.receipt=rec
        self.n=expected["n"]
        self.ids=[r["id"] for r in rec["refs"]]
        assert self.n==len(set(self.ids))
        self.normal_sha=legacy_constants()[name]["normal_sha"]
        assert sha(folder/"normal.npy")==self.normal_sha==get(R/"bank/certified.json")["products"][name]
        self.normal=np.load(folder/"normal.npy",allow_pickle=False)
        assert self.normal.shape==(self.n,4,576)
        self.dist=np.partition(self.normal[:,0],-2,axis=1)[:,-2].copy()
        self.stats={P61:fit(self.normal),MERGER:fit(self.normal[:,:1]),AP192:{}}
        self.folder=folder
        self.pinned=pin
        self.source_sha=rec["files"]["bank.safetensors"]["sha"]
        with safe_open(folder/"bank.safetensors",framework="pt",device="cpu") as f:
            for key in sorted(set(fields)):
                x=f.get_tensor(key)
                meta=expected["fields"][key]
                assert x.nbytes==meta["bytes"] and sha_tensor(x)==meta["sha"]
                self.raw[key]=x.pin_memory() if pin else x.clone()
        self._routers={}

    def legacy(self,method):
        if method not in self._routers:
            sub={k:self.raw[k] for k in FIELDS[method]}
            obj=HostBank(FULL_GRID,sub,self.stats[method],MODEL_REVISION,self.source_sha,self.n,self.normal_sha)
            self._routers[method]=BankRouter(method,obj)
        return self._routers[method]

    def legacy_pick(self,p,method,k=192,trace=True):
        return self.legacy(method).route(p.query,shape=p.shape,k=k,blocks=p.blocks,
                                         inverse_window=p.inverse,trace=trace)


def prepare(host,image,taps=(),*,edge=672,check=False):
    """Decode outside the boundary. All inputs use the same direct square bicubic resize."""
    taps=tuple(taps)
    if not taps:
        return host.prepare(image,PROMPT,edge=edge,check=check)
    if taps in ((16,),TAP):
        method=P61 if taps==TAP else AP192
        return host.prepare(image,PROMPT,Arm(method,3),edge=edge,check=check)
    assert set(taps)<=set(TAP)
    captured={};handles=[]
    try:
        for n in taps:
            def save(module,args,out,layer=n):
                captured[layer]=out
            handles.append(host.vi.blocks[n-1].register_forward_hook(save))
        p=host.prepare(image,PROMPT,edge=edge,check=check)
    finally:
        for handle in handles:
            handle.remove()
    p.blocks=captured; p.inverse=host.inverse(p.shape)
    return p


def audit_preparation(host,p,image):
    """Use the historical S2Prune entry to independently compare the real LM input."""
    original=host.q.prepare_input(host.model,host.processor,PROMPT,image,576)
    for x,y in ((original.input_ids,p.inputs),(original.input_embeds,p.hidden),
                (original.attention_mask,p.mask),(original.position_ids,p.pos),
                (original.visual_tokens,p.query)):
        assert torch.equal(x,y) and x.dtype==y.dtype
    assert p.inputs.shape==(1,613) and p.grid==[[1,48,48]]
    assert p.query.shape==(576,DIM) and as_bf16(p.query)
    assert torch.equal(p.hidden[0,p.qpos],p.query)
    assert host.options(p,["Yes","No"])==[9454,2753]


def prompt_signature(p):
    return dict(visual_hash=sha_tensor(p.query),position_hash_full=sha_tensor(p.pos),
                ids_hash=sha_tensor(p.inputs),mask_hash=sha_tensor(p.mask),n=len(p.query),
                text_rows=p.mask.size(1)-len(p.query),grid=list(p.shape))


@torch.inference_mode()
def score(host,p,keep,*,audit=False):
    """The clock ends outside this call once both probabilities are observable on host."""
    x,mask,pos=host.compact(p,keep,check=audit)
    cache=host.q._new_dynamic_cache(host.lm.config)
    state=masked_forward(host.q,host.lm,x,pos,mask,cache,0,28)
    all_logits=host.model.lm_head(host.lm.norm(state))
    first=all_logits[0,-1]
    ans=torch.log_softmax(first.float(),dim=-1)
    yes,no=float(ans[9454]),float(ans[2753])
    if audit:
        indices=torch.arange(len(p.query),device=p.query.device) if keep is None else keep
        assert all_logits.shape==(1,37+len(indices),152064) and as_bf16(all_logits)
        assert torch.isfinite(first).all() and len(cache.key_cache)==len(cache.value_cache)==28
        assert all(k.shape==v.shape==(1,4,37+len(indices),128)
                   for k,v in zip(cache.key_cache,cache.value_cache,strict=True))
        live=torch.ones(p.mask.size(1),dtype=torch.bool,device=p.mask.device)
        live[p.qpos]=False
        live[p.qpos[indices]]=True
        assert torch.equal(p.pos[:,:,live],pos) and torch.equal(p.hidden[:,live],x)
        assert torch.equal(p.mask[:,live],mask)
        assert (indices.diff()>0).all()
        baseline=host.answer(p,keep,"all",limit=1,check=True)
        assert torch.equal(first,baseline[1]) and torch.equal(pos,baseline[2])
        truth=host.result(p,keep,baseline,[9454,2753])
        assert truth["s"]==yes-no and truth["yes"]==yes and truth["no"]==no
    return yes-no,yes,no,pos


class Fields:
    """Lazy, per-image intermediates. No labels, controller decision, path or mask input."""
    def __init__(self,p,bank,stored=None):
        self.p=p; self.bank=bank
        self.device=p.query.device
        self.saved={} if stored is None else stored
        self._normal=None
        self._sim_parts=None
        self._query=None
        self._gram=None
        self._residual=None
        self.transferred=0
        self.loaded=set()
        self._local=None
        self._res_indices=None
        self._maps=None

    @property
    def query(self):
        if self._query is None:
            self._query=normalize(self.p.query)
        return self._query

    @property
    def gram(self):
        if self._gram is None:
            self._gram=(self.query @ self.query.T).cpu().numpy()
        return self._gram

    def upload(self,key):
        self.loaded.add(key)
        source=self.bank.raw[key]
        self.transferred+=source.nbytes
        return _upload(source,self.device)

    @property
    def normal(self):
        if self._normal is None:
            self._normal=unit_rows(self.upload("merger"))
        return self._normal

    @property
    def a(self):
        if "a" not in self.saved:
            a,self._sim_parts=_similarities(self.query,self.normal)
            self.saved["a"]=a
        return self.saved["a"]

    @property
    def indices(self):
        if "nn" not in self.saved:
            _=self.a
            if self._sim_parts is None:
                a,self._sim_parts=_similarities(self.query,self.normal)
                assert torch.equal(a,self.a)
            self.saved["nn"]=_nearest(self._sim_parts).contiguous()
            self._sim_parts=None
        return self.saved["nn"]

    @property
    def residual(self):
        if self._residual is None:
            self._residual=_residual_gram(self.query,self.normal,self.indices).cpu().numpy()
        return self._residual

    def layer(self,n,template=False):
        key=f"layer{n}"
        if key not in self.saved or (template and "similarity" not in self.saved):
            patches=_patches(self.p.blocks[n],576,self.device,self.p.inverse)
            refs=normalize(self.upload(key))
            a,s=patch_scores(patches,refs,576,template=template)
            self.saved[key]=a
            if template:
                self.saved["similarity"]=s
        return self.saved[key]

    def materialize(self):
        _=self.a,self.indices
        for n in TAP:
            self.layer(n,template=(n==16))
        return self

    @property
    def maps(self):
        if self._maps is None:
            self._maps=torch.stack([self.a]+[self.layer(n) for n in TAP]).cpu().numpy()
        return self._maps

    @property
    def local(self):
        if self._local is None:
            from e007.select import rank_scale
            window=self.upload("window3")
            z=((self.a-window[0])/window[1].clamp_min(1.e-6)).cpu().numpy()
            orig=self.a.cpu().numpy()
            self._local=rank_scale(z,np.sort(orig,kind="stable"),orig)[0]
        return self._local


def cache_path(key):
    path=hashlib.sha256(key.encode("utf-8")).hexdigest()
    return R/"cache/prompts"/path[:2]/(path+".safetensors")


def save_cache(sid,p,field):
    assert p.shape==FULL_GRID and set(field.saved)=={"a","nn","layer8","layer16","layer24","similarity"}
    path=cache_path(sid)
    path.parent.mkdir(parents=True,exist_ok=True)
    values={k:getattr(p,k) for k in ("inputs","mask","pos","query","qpos")}
    values.update(field.saved)
    if path.exists():
        with safe_open(path,framework="pt",device="cpu") as f:
            assert f.metadata()["id"]==sid
            for key,x in values.items():
                assert torch.equal(x.cpu(),f.get_tensor(key)),key
    else:
        tmp=path.with_suffix(".temp")
        save_file({k:x.detach().contiguous().cpu() for k,x in values.items()},str(tmp),
                  metadata={"id":sid,"bank":field.bank.source_sha,"model":MODEL_REVISION})
        tmp.replace(path)
    return sha(path)


def read_cache(host,bank,sid,expected):
    path=cache_path(sid)
    assert sha(path)==expected
    with safe_open(path,framework="pt",device="cpu") as f:
        assert f.metadata()=={"id":sid,"bank":bank.source_sha,"model":MODEL_REVISION}
        t={key:f.get_tensor(key).to(host.device) for key in f.keys()}
    q=t.pop("query"); qpos=t.pop("qpos"); ids=t.pop("inputs")
    hidden=host.model.get_input_embeddings()(ids)
    hidden[0,qpos]=q
    p=Prompt(ids,t.pop("mask"),t.pop("pos"),hidden,q,FULL_GRID,qpos,0,{},None,[[1,48,48]],"")
    assert q.shape==(576,DIM) and as_bf16(q) and ids.shape==(1,613)
    return p,Fields(p,bank,t)
