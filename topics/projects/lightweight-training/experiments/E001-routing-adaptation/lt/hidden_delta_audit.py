"""K8 CPU audit. Recompute teacher targets and check replay before testing any contrast."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import math
import os
import random
from pathlib import Path
import statistics
import sys

import numpy as np
from tokenizers import Tokenizer
import torch

from . import core_context_audit as k6, hidden_reference_audit as ref
from .control_score import digest, load_panels, read, run_predictions, stable
from .locks import ROOT
from .score_io import FIELDS, check
from .swap_brief import EXP, receipt

K6 = ROOT/"runs/20261228T050317Z-gpu41-6852ae5cef9e4c95b159dc3a554364ed"
BANK = ROOT/"runs/20261228T053341Z-gpu41-a0de8917bdb946f881dd4f993287df3f"
REF_AUDIT = ROOT/"scores/hidden-reference-audit-6901c1d4-65da-44e4-8d9e-8a3366c617b4/summary.json"
REF_SHA = "e41abf18b67ce25f02c5466b52844c6cd042190b9add5617f5a3e1fe1a7576f4"
CODE = "a3531241305b08e64e4722f76a46e812b478a35b4b2e00564163bb564abbab2e"
PLAN = "9e8ad8e49979f5f7b847060f1c252ed3587a87b193b2782467f32edac6006f2a"
VERSION = "hidden-delta-v1"
MODES = ("task","delta","null","permute","reverse","common","spatial","direct")
STEPS = (0,24,48)
GRADS = ("ce","grad","up","down")
STATS = ("energy","movement","dot","goal","penalty","primary","exact","target_dot")
TRAIN = {"K8-"+m:m for m in MODES}
EVAL = {f"K8-{p}-{m}":(p,m) for m in MODES for p in ("dev","gain")}
OLD = {f"K6-{p}-cross":(p,"cross") for p in ("dev","gain")}
k1 = k6.k1


def near(a,b):
    return math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=3e-5,abs_tol=3e-8)


def job_map(dirs,expected,action):
    jobs={}
    for d in dirs:
        check(d==ROOT/"runs"/d.name and not d.is_symlink(),"noncanonical run")
        card=read(EXP/"results/runs"/(d.name+".json"))
        label=card["label"]
        check(card["action"]==action and card["status"]=="passed" and card["artifact_uri"]==str(d)
              and label in expected and label not in jobs,"unaccepted, duplicate or unexpected run")
        jobs[label]=d
    check(jobs.keys()==expected.keys(),"incomplete jobs")
    return jobs


def actual_sources(root):
    for module,h in dict(hidden_delta=CODE,hidden_reference=ref.STATIC["hidden_reference"],
                         host=ref.STATIC["host"],routes=ref.STATIC["routes"],core_context=k6.CODE,
                         objectives="2bb5af2ab1808761f114c0507b70d41c2905b88be61ad4d902e1513aeff0a7e8").items():
        check(digest(root/f"lt/{module}.py")==h,"operator "+module)
    # Other experiments can add branches to dispatch without changing this training loop.
    for module,names,h in (
        ("learn",("train","model_hash","save","stream"),
         "b5055a9ee3a573ed30e6b35560fe1802ed6e4ef5bbf94e972dea57b31d617cbe"),
        ("worker",("restore","snapshot","task_ce","optimizer"),
         "cdf53dcf28e0c5e9434ec05de52d12e88e22d041adfefaf888d60b1c1bc01d3a")):
        tree=ast.parse((root/f"lt/{module}.py").read_text())
        code="".join(ast.dump(n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names)
        check(sha256(code.encode()).hexdigest()==h,"training implementation "+module)


def states(d,ledger,stream):
    """Bind both projection matrices, the frozen base and the AdamW moments."""
    result={}
    for step in STEPS:
        proof=k6.state_proof(d,"cross",ledger,ref.WEIGHT,step,stream)
        data=torch.load(d/f"step-{step:05d}.pt",map_location="cpu",weights_only=False)
        opt,sch=data["opt"],data["scheduler"]
        group,=opt["param_groups"]
        check(group["params"]==[0,1] and group["betas"]==(.9,.999) and group["eps"]==1e-8
              and sch["last_epoch"]==step and sch["_last_lr"]==[.001],"AdamW schedule")
        moments={}
        for i,n in enumerate(("down","up")):
            x=data["weights"][n+".weight"]
            proof[n]=ref.signature(x)
            if step:
                s=opt["state"][i]
                for key in ("exp_avg","exp_avg_sq"):
                    t=s[key]
                    check(t.shape==x.shape and t.dtype==x.dtype and torch.isfinite(t).all()
                          and t.count_nonzero()>0 and (key!="exp_avg_sq" or t.min()>=0),"AdamW moment")
                    moments[n+"."+key]=ref.signature(t)
        result[step]=dict(**proof,moments=moments)
    for n in ("down","up"):
        check(len({p[n] for p in result.values()})==3,"unchanged projection "+n)
    return result


def targets(h,perm,no_access=0):
    """FP64 independent reconstruction, including the length/implementation residual."""
    check(len(perm)==16 and sorted(perm)==list(range(16)) and all(i!=v for i,v in enumerate(perm)),
          "not a proper derangement")
    x=h.double()
    s,c,o=(x/x.norm(dim=-1,keepdim=True)).unbind()
    d=o-c
    avg=d.mean(1,keepdim=True)
    energy=lambda t:float(t.square().sum(-1).mean())
    goals=dict(delta=d,permute=d[:,perm],common=avg.expand_as(d),spatial=d-avg,direct=o-s)
    # The causal blind positions form a prefix. Their earlier core writes vanish as well.
    check(0<=no_access<=16 and not d[:,:no_access].count_nonzero(),"blind prefix changed")
    totals={k:energy(v) for k,v in goals.items()}
    blind={"blind_"+k:float(v[:,:no_access].square().sum())/(3*16) for k,v in goals.items()}
    blind.update(blind_reverse=blind["blind_delta"],blind_task=0.,blind_null=0.)
    return dict(task=0.,null=0.,reverse=totals["delta"],drift=energy(c-s),**totals,**blind)


def setup():
    check(digest(REF_AUDIT)==REF_SHA and digest(EXP/"configs/k8-train.json")==PLAN,"reference/plan")
    prior=read(REF_AUDIT)
    for f,h in prior["outputs"].items():
        check(digest(REF_AUDIT.parent/f)==h,"reference table "+f)
    tensor,proof=ref.registered(BANK)
    check(prior["run"]==proof and not prior["preflight"],"activation audit identity")
    rows,old,_,meta=ref.inputs()
    c,ledger,ev=receipt(K6,"train")
    locks=defaultdict(dict)
    locks["model"]["wide"]=read(BANK/"config.json")
    tok=Tokenizer.from_file(str(k1.fo.TOKENIZER))
    baseline=k6.training("cross",K6,k6.train_parent(c),rows,locks,tok)
    base_stream=baseline["hashes"]["stream.json"]
    baseline["states"]=states(K6,ledger,base_stream)
    updates=[ref.rs.parse(z) for z in (K6/"updates.jsonl").read_bytes().splitlines()]
    with gzip.open(BANK/"hidden.jsonl.gz") as f:
        teachers=[ref.rs.parse(z) for z in f]
    rng=random.Random(20261228)
    perm=list(range(16))
    while any(i==v for i,v in enumerate(perm)):
        rng.shuffle(perm)
    table=[]
    for i,(row,k,r,h) in enumerate(zip(rows,old,teachers,tensor,strict=True)):
        vid=row["view_id"]
        check(r["view"]==vid and r["group"]==row["group_id"] and r["support"]==k["supports"][0]
              and r["qids"]==k["qids"] and r["short"]==locks["warm"][vid]
              and r["short_pack"]["lengths"]==k["lengths"] and r["short_pack"]["spans"][-1]==[41,57]
              and r["long"][-1]["idx"]==sorted(r["short"][-1]["idx"]+locks["train_images"][vid]["keys"]),
              "unmatched source or write locations")
        diag=r["blocks"]["13"]
        stats=ref.verify_block(diag,r["core_in_long"],h)
        t=targets(h,perm,stats["no_access"])
        check(near(t["delta"],diag["effect"]) and near(t["drift"],diag["length_drift"])
              and near(t["common"]+t["spatial"],t["delta"]) and near(t["permute"],t["delta"])
              and stats["questions_identical"],"objective energy or B3")
        table.append(dict(i=i,no_access=stats["no_access"],**t))
    scale=sum(r["blocks"]["13"]["effect"] for r in teachers)/384
    check(sum(t["no_access"] for t in table)==88 and scale>0,"causal support or energy")
    meta.update(reference=proof,ref_audit=str(REF_AUDIT),ref_summary=REF_SHA,k6=baseline,
                permutation=perm,energy=scale,training_plan=PLAN,
                mean_targets={k:statistics.mean(x[k] for x in table) for k in t},
                blind_fraction={k:(sum(x["blind_"+k] for x in table)/sum(x[k] for x in table)
                                   if k not in ("task","null") else None) for k in MODES})
    return meta,dict(targets=table),dict(rows=rows,old=old,updates=updates,locks=locks,tok=tok)


def check_stats(s,t,mode,scale):
    """Verify the observable parts of the squared errors without assuming student states were saved."""
    e,u,p,g,loss,main,n,a=[s[k] for k in STATS]
    check(all(math.isfinite(v) and v>=0 for v in (e,u,g,loss,main)) and e>0 and u<=4.0001
          and type(n) is int and 0<=n<=48 and (n<48 or u<=1e-10)
          and near(e,t["delta"]) and near(g,t[mode]) and abs(p)<=math.sqrt(u*e)+1e-6
          and near(scale*main+2*p,u+e),"hidden diagnostic")
    check(math.isfinite(a) and abs(a)<=math.sqrt(u*g)+1e-6,"target inner product outside Cauchy bound")
    check(near(scale*loss+2*a,u+g),"penalty vs target inner product")
    if mode in ("common","spatial","direct"):
        residual={"common":"spatial","spatial":"common","direct":"drift"}[mode]
        check(abs(p-a)<=math.sqrt(u*t[residual])+1e-6,"incompatible D and goal inner products")
    if mode in ("task","null","delta","reverse"):
        sign={"delta":1,"reverse":-1}.get(mode,0)
        check(near(a,sign*p),"incorrect penalty direction")
    if mode=="direct":
        check(abs(math.sqrt(main*scale)-math.sqrt(loss*scale))<=math.sqrt(t["drift"])+1e-5,
              "direct target and drift")
    return {k:s[k] for k in STATS}


def coefficient(probes):
    check(len(probes)==3,"three gradient batches required")
    for item in probes:
        g,a=item["norms"],item["cos"]
        check(set(g)=={"task","delta","active"} and set(a)=={"active","delta"}
              and all(math.isfinite(x) and x>=0 for x in g.values()) and min(g["task"],g["delta"])>0,
              "probe gradient norms")
        for k,v in a.items():
            check((v is None if g[k]==0 else v is not None and abs(v)<=1.00001),"gradient cosine")
    med={k:statistics.median(p["norms"][k] for p in probes) for k in ("task","delta")}
    return med,min(1.,.30*med["task"]/(med["delta"]+1e-8))


def probe(m,p,meta,tables,shared):
    old=meta["k6"]
    med,coef=coefficient(p["probe"])
    weight=0. if m=="task" else coef
    check(p["version"]==VERSION and p["mode"]==m and p["initial"]==old["states"][0]["weights"]
          and p["exposure"]==old["hashes"]["stream.json"] and p["code"]==CODE
          and p["reference"]==BANK.name and p["evidence"]==meta["reference"]["evidence"]
          and p["permutation"]==meta["permutation"] and p["energy"]==meta["energy"]
          and med==p["grad_medians"] and p["beta"]==.30 and p["all_weights"]==dict(delta=coef)
          and weight==p["weight"],"probe provenance or coefficient")
    stable(shared,"coefficient",coef,"unmatched coefficient")
    for j,b in enumerate(p["probe"]):
        g,a=b["norms"],b["cos"]
        stable(shared,("base",j),(g["task"],g["delta"],a["delta"]),"different probe gradients")
        if m=="delta":
            check(g["active"]==g["delta"] and a["active"]==a["delta"],"delta on different graph")
        check(len(b["trace"])==8,"probe coverage")
        for r,i in zip(b["trace"],range(8*j,8*j+8),strict=True):
            check(r["i"]==i and math.isfinite(r["ce"]) and r["ce"]>=0,"probe order")
            check_stats(r,tables["targets"][i],m,p["energy"])
            stable(shared,("image",i),[r[k] for k in ("ce","energy","primary","movement","dot","exact")],
                   "unequal initial states")
        tables.setdefault("probe",[]).append(dict(mode=m,batch=j+1,weight=weight,task=g["task"],
            delta=g["delta"],active=g["active"],cos_delta=a["delta"],cos_active=a["active"],
            relative_active=weight*g["active"]/g["task"],exact=sum(r["exact"] for r in b["trace"]),
            motion=statistics.mean(r["movement"] for r in b["trace"])))
    return weight


def replay(new,old,updates,baseline,current,states_old):
    """Localize first numerical mismatch. Ignore clocks, peak bytes and stream envelope."""
    differences={}
    for name,fn in (("ce",lambda x:x["ce"]),("slots",lambda x:x["slots"])):
        ii=[i for i,(a,b) in enumerate(zip(new,old,strict=True)) if fn(a)!=fn(b)]
        differences[name]=dict(n=len(ii),first_index=ii[0] if ii else None)
    for key in GRADS:
        gap=[abs(a[key]-b[key]) for a,b in zip(updates,baseline,strict=True)]
        differences["update_"+key]=dict(max_abs=max(gap),first_step=next((i+1 for i,v in enumerate(gap) if v),None))
    different=[(s,k) for s in STEPS for k in ("weights","moments") if current[s][k]!=states_old[s][k]]
    ok=not different and all(v.get("max_abs",v.get("n"))==0 for v in differences.values())
    return dict(ok=ok,differences=differences,checkpoint_mismatches=different)


def step_check(step,u,batch,weight):
    ce=statistics.mean(x for b in batch for x in b["ce"])
    penalty=statistics.mean(b["hidden"]["penalty"] for b in batch)
    check(len(batch)==8 and u["step"]==step and u["lr"]==.001 and u["hidden_weight"]==weight
          and near(ce,u["ce"]) and near(penalty,u["penalty"])
          and near(ce+weight*penalty,u["objective"]),"CE or objective aggregation")
    check(u["up"]>0 and (u["down"]==0 if step==1 else u["down"]>0)
          and near(math.hypot(u["down"],u["up"]),u["grad"]),"projection gradients")


def train_job(d,m,meta,tables,ctx,shared):
    c,ledger,proof=receipt(d,"train")
    card=read(EXP/"results/runs"/(d.name+".json"))
    root=Path(c["source_dir"])
    check(root.is_relative_to(ROOT/"provenance") and card["snapshot_uri"]==str(root)
          and card["working_tree_hash"]==c["source_hash"]==digest(root/"sha256.json")
          and card["parent_run_ids"]==c["parents"] and card["acceptance"]["complete"]
          and card["acceptance"]["rc"]==0 and proof["config"]==read(d/"request.json")["config_sha256"],
          "training receipt")
    for rel,h in read(root/"sha256.json").items():
        if rel.startswith("lt/") and rel.endswith(".py"):
            check(digest(root/rel)==h,"training snapshot "+rel)
    actual_sources(root)
    k6.cc.validate(c)
    k6.common(c,ctx["locks"])
    check(set(c)==set(read(K6/"config.json"))|{"hidden_delta","delta_version","reference_id","reference_evidence"}
          and k6.rank.planned(EXP,"k8-train",c)==PLAN and c["label"]==proof["label"]=="K8-"+m
          and c["reference_id"]==BANK.name and c["reference_evidence"]==meta["reference"]["evidence"]
          and c["manifests"]=={str(ref.MANIFEST):ref.TUNE} and c["init_sha256"]==ref.INIT
          and (c["start"],c["stop"],c["stride"])==(0,None,1) and not c.get("resume")
          and c.get("epochs",1)==1 and not c.get("math_lm"),"unmatched objective configuration")
    hashes={f:digest(d/f) for f in ("stream.json","inputs.jsonl.gz","updates.jsonl","delta.json",
                                     "result.json","request.json","config.json","exit.json")}
    old=meta["k6"]
    check(all(ledger[k]["sha256"]==v for k,v in hashes.items())
          and old["hashes"]["stream.json"]==hashes["stream.json"],"training evidence or objects")
    p,z=read(d/"delta.json"),read(d/"result.json")
    weight=probe(m,p,meta,tables,shared)
    accepted=card["acceptance"]
    check(z["complete"] and z["step"]==z["total_steps"]==48 and z["initial_step"]==z["teacher_calls"]==0
          and z["arch"]=="m512+core-context-v2+cross" and z["trainable"]==458752
          and z["training_routes"]=={"wide":384} and z["items"]==384 and z["probe_items"]==24
          and z["cache_hits"]==816 and z["cache_writes"]==0 and z["hidden_delta"]==m
          and z["hidden_weight"]==weight and z["stream"]==accepted["stream"]==hashes["delta.json"],
          "training result or cache accounting")
    ck=states(d,ledger,z["stream"])
    if m=="task":
        meta["task_replay"]=dict(ok=False,initial=ck[0]["weights"],expected=p["initial"])
    check(ck[0]["weights"]==p["initial"] and ck[48]["weights"]==accepted["model_hash"]==z["model_hash"],
          "start/end state")
    with gzip.open(d/"inputs.jsonl.gz") as f:
        logs=[ref.rs.parse(line) for line in f]
    updates=[ref.rs.parse(line) for line in (d/"updates.jsonl").read_bytes().splitlines()]
    check(len(logs)==384 and len(updates)==48,"training coverage")
    if m=="task":
        meta["task_replay"]=replay(logs,ctx["old"],updates,ctx["updates"],ck,old["states"])
        check(meta["task_replay"]["ok"],"task diverged from K6-cross, see task_replay")
    for i,(item,prev,t) in enumerate(zip(logs,ctx["old"],tables["targets"],strict=True)):
        fixed={k:v for k,v in prev.items() if k not in ("ce","slots")}
        check(set(item)==set(prev)|{"hidden"} and all(item[k]==v for k,v in fixed.items())
              and len(item["ce"])==3 and all(math.isfinite(x) and x>=0 for x in item["ce"]),"item order")
        refslot,q=item["slots"]
        vid=item["view_id"]
        k6.side(q,ctx["locks"]["train_images"][vid],"cross","aligned")
        check([refslot,k6.strip_slot(q,"aligned")]==ctx["locks"]["warm"][vid],"write locations")
        s=check_stats(item["hidden"],t,m,p["energy"])
        if i<8:
            r=p["probe"][0]["trace"][i]
            check(near(statistics.mean(item["ce"]),r["ce"]) and all(r[k]==v for k,v in s.items())
                  and item["slots"]==prev["slots"],"step zero does not reproduce probe or K6")
        else:
            check(q["extra_sha256"]!=k6.ZERO,"inactive training update")
    for j,u in enumerate(updates):
        batch=logs[j*8:j*8+8]
        step_check(j+1,u,batch,weight)
        stats={k:statistics.mean(x["hidden"][k] for x in batch) for k in STATS}
        tables.setdefault("steps",[]).append(dict(mode=m,step=j+1,**{k:u[k] for k in GRADS},
            objective=u["objective"],weight=weight,**stats))
    check(near(z["mean_ce"],statistics.mean(x["ce"] for x in updates)) and
          near(z["mean_objective"],statistics.mean(x["objective"] for x in updates)),"training means")
    avg={k:statistics.mean(x["hidden"][k] for x in logs) for k in STATS}
    err=max(abs(v["target_dot"]-.5*(v["movement"]+v["goal"]-p["energy"]*v["penalty"]))
            for v in (x["hidden"] for x in logs))
    g=p["probe"][0]["norms"]
    predicted=math.sqrt(max(0.,g["task"]**2+(weight*g["active"])**2+
                            2*weight*g["active"]*g["task"]*(p["probe"][0]["cos"]["active"] or 0.)))
    tables.setdefault("training",[]).append(dict(mode=m,weight=weight,ce=z["mean_ce"],
        objective=z["mean_objective"],target_dot_max_error=err,**avg,ratio=(avg["movement"]/meta["energy"]),
        predicted_up=predicted,first_up=updates[0]["up"],first_down=updates[0]["down"],final=ck[48]["weights"]))
    return dict(**proof,hashes=hashes,source=c["source_hash"],states=ck,weight=weight)


def variants(phase,m):
    if phase=="gain":
        return k6.GAIN
    return k6.CONTROLS if m in ("cross","delta","task") else ("aligned","off")


def eval_job(d,label,phase,m,training,panels,arms,locks,ctx,meta):
    c,res,accepted,ledger,proof=k6.evidence(d,"eval",label)
    k1.protocol(ROOT,d,"wide",16,"wide")
    k6.common(c,locks)
    controls=variants(phase,m)
    adapter=("k6_" if m=="cross" else "k8_")+m
    check(c["adapter"]==adapter and c["core_context"]=="cross" and not c.get("hidden_delta")
          and c["routes"]==["wide__"+x for x in controls] and c.get("mass_base")==("wide" if phase=="gain" else None)
          and c["parents"]==[training["run"]] and Path(c["init"])==ROOT/"runs"/training["run"]/"step-00048.pt"
          and c["init_sha256"]==training["states"][48]["checkpoint"]
          and accepted["weights"]==res["weights"]==training["states"][48]["weights"],"deployment weights")
    run=run_predictions(d,panels,1,set(),{},{},meta["files"])
    check(all(ledger[f]["sha256"]==h for f,h in run["hashes"].items()),"prediction receipt")
    stable(locks["impl"],"template",run["protocol"]["template_sha256"],"B4 template")
    meta.setdefault("runs",[]).append(dict(label=label,proof=proof,**run))
    tok=ctx["tok"]
    correct=defaultdict(Counter)
    cached=lru_cache(maxsize=120)(k6.load)
    log=sha256()
    images=locks["images"]
    with gzip.open(d/"layouts.jsonl.gz") as stream,(d/"pred.jsonl").open("rb") as pred:
        for r in sum(panels.values(),[]):
            v=r["view_id"]
            for arm in controls:
                t=ref.rs.parse(next(stream))
                a,q=t["slots"]
                if v not in images:
                    check(m=="cross" and arm=="aligned","missing K6 anchor")
                    images[v]=k6.image_proof(r,q,a,cached,log)
                # The physical policy is cross for every objective. Keep fingerprints per trained state.
                side=locks["by_model"].setdefault(m,{})
                k6.layout(r,t,"cross",arm,images,dict(locks,side=side))
                for f,pos in zip(FIELDS,t["positions"],strict=True):
                    p=ref.rs.parse(next(pred))
                    question=r["questions"][f]
                    qid=question["question_id"]
                    if qid not in locks["expected"]:
                        locks["expected"][qid]=k1.fo.positions(k1.fo.tokens(tok,question["prompt"],1),
                                                             t["slots"],16)
                    check(p["question_id"]==qid and p["field"]==f and p["adapter"]==adapter
                          and p["route"]==t["route"] and p["layout_id"]==t["id"]
                          and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"]
                          and (pos,p["length"])==locks["expected"][qid],"B4 order or M-RoPE")
                    correct[t["route"]][f]+=int(p["pred"]==question["answer"])
                    arms.setdefault(m+"_"+arm,{})[qid]=p
        check(not stream.read() and not pred.read() and correct==res["correct"],"deployment coverage")
    if m=="cross" and phase=="dev":
        meta["deployment_cache"]=k6.cache_meta(images,log)


def deployment(dirs,k6dirs,ctx,training,meta):
    jobs={**job_map(k6dirs,OLD,"eval"),**job_map(dirs,EVAL,"eval")}
    locks=ctx["locks"]
    panels=load_panels(ROOT/"manifests",k1.DEVS,1,meta["files"])
    rows=sum(panels.values(),[])
    ids=lambda data:{k for r in data for k in (r["group_id"],r["support_group_ids"][0])}
    check(len({r["group_id"] for r in rows})==len(rows)==384 and ids(rows).isdisjoint(ids(ctx["rows"])),
          "development split or panel size")
    arms={}
    for key in ("ref","idx","feature","pos","off","donors"):
        locks.setdefault(key,{})
    for label,(phase,m) in {**OLD,**EVAL}.items():
        trained=meta["k6"] if m=="cross" else training[m]
        eval_job(jobs[label],label,phase,m,trained,panels,arms,locks,ctx,meta)
        print(label,"verified",flush=True)
    check(len(arms)==54 and all(len(a)==1536 for a in arms.values()),"deployment coverage")
    side=locks["by_model"]
    check(side["task"]==side["cross"] and len(locks["off"])==len(locks["donors"])==384,
          "K6/task write fingerprints or common off path")
    changed={}
    for m,slots in side.items():
        for a in variants("dev",m):
            if a=="off":
                continue
            before="off" if a=="aligned" else "aligned"
            z=[]
            for r in rows:
                u,v=(slots[r["view_id"],"cross",control] for control in (before,a))
                z.append((u[0]["attention_sha256"]!=v[0]["attention_sha256"],u[1]!=v[1],u[2]!=v[2]))
            if a=="aligned":
                check(all(extra for _,extra,_ in z) and any(adapted for _,_,adapted in z),
                      "no observable aligned write")
            changed[m+"_"+a]=dict(before=before,**dict(zip(("attention","extra","adapted"),map(sum,zip(*z)))))
    meta.update(activation=changed,panel=dict(groups=384,names=list(k1.DEVS)),arms=[
        dict(arm=k,kq=16,kr=[16],greedy_conflicts=0) for k in arms])
    return panels,arms


def contrasts():
    pairs={}
    for m in (*MODES,"cross"):
        for control in ("aligned","zero","tail4"):
            if m!="delta":
                pairs["delta_minus_"+m+"_"+control]=(m+"_"+control,"delta_"+control)
        pairs[m+"_gain"]=(m+"_zero",m+"_tail4")
        pairs[m+"_on"]=(m+"_off",m+"_aligned")
    for control in ("shuffle","position","reverse"):
        for m in ("task","delta"):
            pairs[m+"_aligned_minus_"+control]=(m+"_"+control,m+"_aligned")
        pairs["delta_minus_task_"+control]=("task_"+control,"delta_"+control)
    return pairs


def endpoints(arms):
    pairs=[]
    for m in (*MODES,"cross"):
        pairs.extend([(m+"_aligned",m+"_native","native"),(m+"_native",m+"_zero","numeric")])
        if m!="cross":
            pairs.append(("cross_off",m+"_off","off"))
    pairs.extend(("cross_"+a,"task_"+a,"replay") for a in (*k6.CONTROLS,*k6.GAIN))
    for a,b,kind in pairs:
        check(arms[a].keys()==arms[b].keys(),"endpoint coverage")
        for f in FIELDS:
            qs=[qid for qid,r in arms[a].items() if r["field"]==f]
            x,y=[[arms[k][q] for q in qs] for k in (a,b)]
            diff=np.abs(np.array([r["logits"] for r in x])-np.array([r["logits"] for r in y]))
            yield dict(before=a,after=b,boundary=kind,field=f,n=len(qs),max_abs=float(diff.max()),
                       changed=int((diff.max(1)>0).sum()),
                       first_changed=sum(v["first_id"]!=w["first_id"] for v,w in zip(x,y,strict=True)))


def paired(cube,products,groups,draws,seed,pairs,metrics,meta):
    """Joint draws across arms retain the development workpiece as one unit."""
    keys=list(cube)
    x=np.stack(list(cube.values()),axis=-1).astype(float)
    check(x.shape==(len(groups),len(metrics),len(keys)) and len(groups)==len(set(groups))
          and set(np.unique(x))<={0.,1.},"binary matched outcomes")
    def boot(labels):
        y=k1.bootstrap(x.reshape(len(groups),-1),labels,draws,seed)
        check(y is not None,"not enough clusters")
        return y.reshape(draws,len(metrics),len(keys))
    prod,item=boot(products),boot(groups)
    for name,(a,b) in pairs.items():
        i,j=keys.index(a),keys.index(b)
        diff=x[:,:,j]-x[:,:,i]
        low,high=np.percentile(prod[:,:,j]-prod[:,:,i],[2.5,97.5],axis=0)
        il,ih=np.percentile(item[:,:,j]-item[:,:,i],[2.5,97.5],axis=0)
        for k,metric in enumerate(metrics):
            yield dict(**meta,effect=name,metric=metric,left=a,right=b,n=len(groups),
                products=len(set(products)),before=int(x[:,k,i].sum()),after=int(x[:,k,j].sum()),
                up=int((diff[:,k]>0).sum()),down=int((diff[:,k]<0).sum()),net=int(diff[:,k].sum()),
                delta=diff[:,k].mean(),lo=low[k],hi=high[k],item_lo=il[k],item_hi=ih[k])


def summarize(panels,arms,draws,seed):
    effects=[]
    counts=[]
    for panel,rows in {**panels,"pooled":sum(panels.values(),[])}.items():
        for subset in ("visible","normal","invisible"):
            part=[r for r in rows if r["visibility"]==subset]
            metrics=["vis_alarm","type_alarm","loc_alarm","singles"]
            if subset=="visible":
                metrics+=["loc_hit","type_hit","loc_strict","type_strict","joint_strict"]
            cube={}
            for arm,pred in arms.items():
                values=[]
                invalid=0
                for r in part:
                    v=k1.metrics(r,pred)
                    if subset=="visible":
                        v["joint_strict"]=v["loc_strict"] and v["type_strict"]
                    values.append([v[k] for k in metrics])
                    invalid+=sum(pred[q["question_id"]]["pred"] not in q["letters"]
                                 for q in (r["questions"][f] for f in FIELDS[:3]))
                cube[arm]=np.array(values)
                counts.append(dict(panel=panel,arm=arm,subset=subset,n=len(part),invalid=invalid,
                    **{k:int(sum(t)) for k,t in zip(metrics,zip(*values),strict=True)}))
            effects.extend(paired(cube,[r["category"] for r in part],[r["group_id"] for r in part],
                draws,seed,contrasts(),metrics,dict(panel=panel,subset=subset)))
    primary=[v for v in effects if v["subset"]=="visible" and v["effect"] in
             ("delta_minus_task_aligned","delta_minus_null_aligned","delta_minus_permute_aligned")
             and v["metric"] in ("loc_hit","loc_strict","type_strict","joint_strict","singles")]
    return dict(counts=counts,effects=effects,primary=primary)


def run(args):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.sched_getaffinity(0)<=set(range(28,32))
          and torch.get_num_threads()<=2 and args.out.parent.resolve()==(ROOT/"scores").resolve()
          and not args.out.exists() and not args.out.is_symlink() and args.seed>=0 and args.bootstrap>0
          and bool(args.runs)==bool(args.k6_runs),"CPU, paths, draws or K6 controls")
    meta,tables,ctx=setup()
    meta.update(command=[sys.executable,"-B","-m","lt.hidden_delta_audit",*sys.argv[1:]],
        cpus=sorted(os.sched_getaffinity(0)),threads=torch.get_num_threads(),preflight=args.preflight,
        scripts={m:digest(EXP/f"lt/{m}.py") for m in ("hidden_delta_audit","hidden_reference_audit",
            "core_context_audit","key_access_audit","control_score","score","score_compare","score_io")})
    if args.preflight:
        actual_sources(EXP)
        k1.save(args.out,tables,meta)
        return
    try:
        jobs=args.train
        if args.runs:
            known=job_map(args.runs,EVAL,"eval")
            parents={}
            for label,d in known.items():
                c,_,_=receipt(d,"eval")
                _,m=EVAL[label]
                stable(parents,m,Path(c["init"]).parent,"same checkpoint for both deployments")
            jobs=parents.values()
        train=job_map(jobs,TRAIN,"train")
        shared={}
        training=meta["training"]={}
        for label,m in TRAIN.items():
            training[m]=train_job(train[label],m,meta,tables,ctx,shared)
            print(label,"verified",flush=True)
        if args.runs:
            panels,arms=deployment(args.runs,args.k6_runs,ctx,training,meta)
            tables["endpoints"]=list(endpoints(arms))
            check(not any(x["changed"] or x["first_changed"] for x in tables["endpoints"]
                          if x["boundary"]!="numeric"),"K6, native or off replay failed")
            meta.update(seed=args.seed,bootstrap=args.bootstrap,pairs=contrasts())
            tables.update(summarize(panels,arms,args.bootstrap,args.seed))
    except Exception as exc:
        args.out.mkdir()
        (args.out/"failure.json").write_text(json.dumps(dict(status="failed",reason=str(exc),
            replay=meta.get("task_replay"),endpoints=tables.get("endpoints"),command=meta["command"]),indent=2))
        raise
    k1.save(args.out,tables,meta)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--train",type=Path,nargs=8)
    mode.add_argument("--runs",type=Path,nargs=16)
    cli.add_argument("--k6-runs",type=Path,nargs=2)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--seed",type=int,default=20261228)
    cli.add_argument("--bootstrap",type=int,default=2000)
    args=cli.parse_args()
    run(args)
    print("passed",args.out,digest(args.out/"summary.json"),flush=True)
