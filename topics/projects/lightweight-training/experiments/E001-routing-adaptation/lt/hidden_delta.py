"""K8. Distill the within-image effect of opening extra causal keys, on matched coordinates."""
from __future__ import annotations

from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from . import hidden_reference as ref
from .host import tensor_hash
from .locks import ROOT,digest
from .objectives import scales
from .score_io import check
from .worker import SINGLES,note,put,task_ce

VERSION="hidden-delta-v1"
TARGETS=("task","delta","null","permute","reverse","common","spatial","direct")
BETA=.30
SEED=20261228


def validate(c):
    from .core_context import validate as core_validate
    core_validate(c)
    check(c["action"]=="train" and c["core_context"]=="cross" and c["hidden_delta"] in TARGETS
          and c["delta_version"]==VERSION and c["label"]=="K8-"+c["hidden_delta"]
          and c["init_sha256"]==ref.SOURCE and c["require_cache"] and c["deterministic"]
          and c["panels"]==["tune"] and list(c["manifests"].values())==[ref.TUNE]
          and c["fields"]==list(SINGLES) and c["seed"]==42 and c["start"]==0 and c["stop"] is None
          and c["stride"]==1 and c["lr"]==.001 and c["save_steps"]==[24,48]
          and c["objects_per_step"]==8 and c.get("epochs",1)==1 and not c.get("resume")
          and not c.get("conditioning") and not c.get("math_lm"),"K8 scope")


@lru_cache(maxsize=1)
def permutation():
    rng=random.Random(SEED)
    a=list(range(16))
    while True:
        rng.shuffle(a)
        if all(i!=j for i,j in enumerate(a)):
            return tuple(a)


def reference(c,rows,order):
    """Refuse changed metadata or unbound targets, including a silent within-shard permutation."""
    d=ROOT/"runs"/c["reference_id"]
    check(d.parent==ROOT/"runs" and d.name in c["parents"] and not d.is_symlink()
          and digest(d/"evidence.json")==c["reference_evidence"],"unbound K8 reference")
    read=lambda f:json.loads((d/f).read_bytes())
    receipt=read("evidence.json")
    for file in ("hidden.jsonl.gz","config.json","layer14.pt","result.json","exit.json"):
        check(receipt[file]["sha256"]==digest(d/file),"K8 file "+file)
    cfg=read("config.json")
    ref.validate(cfg)
    result=read("result.json")
    check(read("exit.json")["status"]=="passed" and result["complete"] and result["processed"]==384
          and result["cache_hits"]==768 and result["cache_writes"]==0
          and all(cfg[k]==c[k] for k in ("init","init_sha256","model_revision","dataset_revision",
                  "manifests","env_hash","attention","precision","fields","taps","side","slots","ref_k")),
          "K8 reference mismatch")
    with gzip.open(d/"hidden.jsonl.gz","rt") as f:
        meta=[json.loads(x) for x in f]
    bank=torch.load(d/"layer14.pt",weights_only=True,map_location="cpu",mmap=True)
    t=bank["hidden"]
    check(bank["version"]==ref.VERSION and bank["block"]==ref.TARGET and bank["modes"]==ref.MODES
          and t.shape==(384,3,3,16,3584) and t.dtype==torch.bfloat16 and not t.requires_grad
          and len(rows)==len(order)==len(meta)==384,"K8 activation bank")
    total=0.
    for i,(r,it,m,h) in enumerate(zip(rows,order,meta,t,strict=True)):
        check(i==it["i"] and r["role"]==r["support_role"]=="train" and r["group_id"]==m["group"]
              and it["view_id"]==r["view_id"]==m["view"] and it["supports"]==[m["support"]]
              and it["qids"]==m["qids"] and it["k"]==16 and it["route"]=="wide",
              "K8 object or question order")
        diag=m["blocks"][str(ref.TARGET)]
        check(tensor_hash(h)==diag["sha256"] and math.isfinite(diag["effect"]),"K8 object integrity")
        total+=diag["effect"]
    check(total>0 and math.isfinite(total),"K8 target has no energy")
    return t,meta,total/384


def target(delta,mode,drift):
    if mode=="delta":
        return delta
    if mode in ("task","null"):
        return torch.zeros_like(delta)
    if mode=="permute":
        return delta[:,permutation(),:]
    if mode=="reverse":
        return -delta
    if mode=="common":
        return delta.mean(dim=1,keepdim=True).expand_as(delta)
    if mode=="spatial":
        return delta-delta.mean(dim=1,keepdim=True)
    check(mode=="direct","unknown K8 objective")
    return delta+drift


def energy(x):
    return x.square().sum(-1).mean()


def losses(student,teacher,mode,scale):
    """Only the short physical sequence may receive gradients."""
    check(teacher.ndim==4 and not teacher.requires_grad and teacher.shape==(3,*student.shape)
          and scale>0 and math.isfinite(scale),"K8 objective shapes")
    short,core,opened=ref.normalized(teacher).unbind()
    d=opened-core
    u=ref.normalized(student)-short
    goal=target(d,mode,core-short)
    penalty=energy(u-goal)/scale
    main=energy(u-d)/scale
    with torch.no_grad():
        stats=dict(penalty=float(penalty),primary=float(main),energy=float(energy(d)),
                   goal=float(energy(goal)),movement=float(energy(u)),
                   dot=float((d*u).sum(-1).mean()),target_dot=float((goal*u).sum(-1).mean()),
                   exact=int((student==teacher[0]).all(dim=-1).sum()))
    return penalty,main,stats


class Objective:
    def __init__(self,c,t,meta,scale):
        self.data=t
        self.meta=meta
        self.scale=scale
        self.mode=c["hidden_delta"]
        self.weight=None

    def forward(self,host,item,examples,slots,probe=False):
        i=item["i"]
        m=self.meta[i]
        packed=[p for p,q in examples]
        loc=m["short_pack"]
        anchor=slots[-1]
        check([len(p[0]) for p in packed]==loc["lengths"] and [q["question_id"] for p,q in examples]==m["qids"]
              and all([list(s) for s in p[3]]==loc["spans"] for p in packed)
              and [tensor_hash(p[1]) for p in packed]==loc["positions"]
              and anchor["idx"].tolist()==m["short"][-1]["idx"]
              and tensor_hash(anchor["z"])==m["short"][-1]["feature_sha256"]
              and tensor_hash(slots[0]["z"])==m["short"][0]["feature_sha256"],
              "K8 matching base, reference, positions and questions")
        if probe:
            check([tensor_hash(p[0]) for p in packed]==loc["embedded"],"K8 zero update input drift")
        indexes=torch.arange(*loc["spans"][-1],device=host.device)
        with ref.capture(host.lm.layers,indexes) as hidden:
            logits=host.logits(packed)
        h=hidden[ref.TARGET]
        check(h.requires_grad,"K8 detached student")
        penalty,main,stats=losses(h,self.data[i].to(h.device),self.mode,self.scale)
        if probe:
            return logits,penalty,stats,main
        return logits,penalty,stats


def probe_batch(host,m,rows,items,c,objective):
    from .learn import inputs
    check(len(items)==8,"K8 probe batch")
    weight=m.up.weight
    gs={name:torch.zeros_like(weight) for name in ("task","delta","active")}
    trace=[]
    for it in items:
        row=rows[it["i"]]
        r=host.images(row,[0],must_hit=True)
        slots=inputs(r,"wide",16,c,m)
        examples=[(host.pack(slots,q,m),q) for q in (row["questions"][k] for k in SINGLES)]
        logits,active,stats,main=objective.forward(host,it,examples,slots,probe=True)
        loss=task_ce(logits,examples).mean()
        for k,v in (("task",loss),("delta",main),("active",active)):
            gs[k].add_(torch.autograd.grad(v/8,weight,retain_graph=k!="active")[0])
        trace.append(dict(i=it["i"],ce=float(loss.detach()),**stats))
        del loss,active,main,v,examples,logits,slots
    check(all(p.grad is None for p in m.parameters()),"K8 probe wrote gradients")
    norms={k:float(g.norm()) for k,g in gs.items()}
    check(norms["task"]>0 and norms["delta"]>0 and all(math.isfinite(x) for x in norms.values()),
          "K8 unusable gradients")
    cos={k:float(F.cosine_similarity(g.flatten(),gs["task"].flatten(),dim=0)) if norms[k] else None
         for k,g in gs.items() if k!="task"}
    return dict(norms=norms,cos=cos,trace=trace)


def prepare(host,m,rows,order,c,out,stream_hash):
    from .learn import model_hash
    validate(c)
    initial=model_hash(m)
    check(sum(p.numel() for p in m.parameters() if p.requires_grad)==458752
          and all(not p.requires_grad for p in m.base.parameters()),"K8 update scope")
    objective=Objective(c,*reference(c,rows,order))
    history=[probe_batch(host,m,rows,order[j:j+8],c,objective) for j in (0,8,16)]
    scale=scales(history,BETA,names=("delta",))
    objective.weight=0. if objective.mode=="task" else scale["all_weights"]["delta"]
    check(initial==model_hash(m),"K8 initial weights changed")
    put(out,"delta.json",dict(version=VERSION,code=digest(__file__),initial=initial,exposure=stream_hash,
        mode=objective.mode,permutation=list(permutation()),reference=c["reference_id"],
        evidence=c["reference_evidence"],energy=objective.scale,probe=history,
        weight=objective.weight,**scale))
    note(delta=objective.mode,energy=objective.scale,weight=objective.weight,
         probes=len(history),norms=scale["grad_medians"])
    return objective,digest(out/"delta.json")
