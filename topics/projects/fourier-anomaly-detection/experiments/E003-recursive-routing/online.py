"""Single-request implementation. No sample IDs, stored queries or prediction access."""
from __future__ import annotations
from collections import defaultdict
import importlib
import os
import torch
from frontend import (Fields, Product, FULL, TAP, BANK_METHODS, FIELDS, prepare,
                      score, prompt_signature, prewarm)
from route_arms import CORE, RANKS, needs, pick, canonical
from timing_schedule import SIZES,edge
from runio import sha_tensor
from control import digest


def payload(product,arm,fields):
    real={k:product.raw[k].nbytes for k in fields}
    assert all(product.raw[k].is_pinned() for k in fields)
    overhead=0
    if arm in RANKS:
        overhead=product.dist.nbytes
    elif arm in BANK_METHODS:
        overhead=sum(x.nbytes for pair in product.stats[arm].values() for x in pair)
    return dict(tensors=real,tensor_bytes=sum(real.values()),statistic_bytes=overhead,
                resident_bytes=sum(real.values())+overhead,source=product.source_sha,
                normal=product.normal_sha,references=product.n,pinned=True)


class Online:
    """Load each CPU tensor once when shared. Report deployment bytes per arm separately."""
    def __init__(self,arms,products,k=192,extensions=None):
        prewarm()
        assert "shuffle" not in arms and k in (72,192)
        self.k=k
        self.taps={}; self.source={}; self.ext={}
        self.meta={a:{} for a in arms}
        self.resident={}
        fields={}
        raw=set()
        for a in arms:
            edge(a)
            if a in SIZES:
                tap,required=(),()
            elif a in CORE:
                tap,required=needs(a)
            else:
                mod=importlib.import_module(extensions[a])
                self.ext[a]=mod
                tap,required=mod.needs(a)
            self.taps[a]=tap
            fields[a]=required
            if a not in self.ext or not hasattr(self.ext[a],"preload") or hasattr(self.ext[a],"bind"):
                raw.update(required)
        self.products={}
        total=0
        for key in sorted(set(products)):
            shared=Product(key,raw) if raw else None
            if shared:
                total+=sum(x.nbytes for x in shared.raw.values())
                total+=shared.normal.nbytes+shared.dist.nbytes
                total+=sum(x.nbytes for stats in shared.stats.values() for pair in stats.values() for x in pair)
                self.products[key]=shared
            for a in arms:
                if a in self.ext and hasattr(self.ext[a],"bind"):
                    h=self.ext[a].bind(shared,a)
                    total+=getattr(h,"new_statistic_bytes",0)
                    self.source[key,a]=h
                    self.meta[a][key]=dict(h.metadata)
                elif a in self.ext and hasattr(self.ext[a],"preload"):
                    h=self.ext[a].preload(key,a,pin=True)
                    self.source[key,a]=h
                    self.meta[a][key]=dict(h.metadata)
                    total+=h.resident_bytes
                elif fields[a]:
                    self.source[key,a]=shared
                    if a in BANK_METHODS:
                        shared.legacy(a)
                    self.meta[a][key]=payload(shared,a,fields[a])
                else:
                    self.source[key,a]=None
                    self.meta[a][key]=dict(resident_bytes=0,tensor_bytes=0,statistic_bytes=0)
        for a in arms:
            self.resident[a]=sum(d["resident_bytes"] for d in self.meta[a].values())
        self.execution_payload_bytes=total

    def request(self,host,rgb,product,arm):
        """Called inside the RGB to host score interval. No deliberate trace or warm cache."""
        source=self.source[product,arm]
        if arm in self.ext and self.ext[arm].__name__=="overlap_path":
            p,order,info=source.route(host,rgb,self.k)
            keep=canonical(order,p,self.k)
            return p,keep,info,score(host,p,keep)
        p=prepare(host,rgb,self.taps[arm],edge=edge(arm))
        if arm in SIZES:
            keep=None
            info=dict(action=arm,branch="single",x=None,steps=0,bank_bytes=0)
        elif arm in BANK_METHODS:
            keep,info=source.legacy_pick(p,arm,self.k,trace=False)
        else:
            if arm in self.ext and hasattr(source,"pick"):
                order,info=source.pick(p,self.k)
            else:
                field=Fields(p,source)
                if arm in CORE:
                    order,info=pick(field,arm,self.k)
                else:
                    order,info=self.ext[arm].pick(field,arm,self.k)
                info["bank_bytes"]=field.transferred
                del field
            keep=canonical(order,p,self.k)
        answer=score(host,p,keep)
        return p,keep,info,answer

    def describe(self,response,product,arm):
        """Only used after both host scores are available and CUDA has synchronized."""
        p,keep,info,(diff,yes,no,pos)=response
        selected=[] if keep is None else keep.tolist()
        assert (arm in SIZES)==(keep is None)
        assert tuple(p.shape)==(edge(arm)//28,)*2
        assert not info.get("search_reused",False)
        assert p.hidden.shape[1]==len(p.query)+37
        assert pos.shape[-1]==37+(len(selected) or len(p.query))
        assert selected==sorted(set(selected)) and (not selected or len(selected)==self.k)
        if info.get("branch") is None:
            info["branch"]="single"
        assert 0<=info["bank_bytes"]<=self.meta[arm][product]["tensor_bytes"]
        return dict(score=diff,yes=yes,no=no,selected=selected,k=len(selected) or len(p.query),
                    position_hash=sha_tensor(pos),**prompt_signature(p),**info)
