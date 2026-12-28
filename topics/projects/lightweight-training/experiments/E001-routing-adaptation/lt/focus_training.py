"""L3. Paired training x deployment effects for the same 64 wide inspection tokens."""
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
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch

from . import core_context_audit as core, field_order as fo, focus_audit as l2
from . import key_access_audit as k1, network_rank as rank
from .control_score import digest, load_panels, read, stable
from .host import tensor_hash
from .locks import ROOT
from .routes import Routes, route
from .routes_map_extract import load
from .score_io import FIELDS, NONE, check
from .swap_brief import receipt

EXP = Path(__file__).resolve().parents[1]
PLAN = "8cc84e4650b7dd13628dd03e65e72793eb7606ff18748e72c13b05fe7935fe01"
BASE = ROOT/"runs/20261227T212246Z-gpu41-d5fbef1f31d0492d8b1e05675fb380bc/step-00096.pt"
HISTORY = dict(mlp="20261227T231101Z-gpu41-386ea99e912c4ef4890e9606c528db7a",
               map="20261227T231101Z-gpu41-303e1942b6ee409c8a497524973f96ae")
METHODS = ("mlp","map")
POLICIES = ("zero","focus1","roll1","reverse1")
ROUTES = ["wide__"+p for p in POLICIES]
LR = dict(mlp=.0001,map=.001)
PARAMS = dict(mlp=3674112,map=463488)
JOBS = {f"L3-dev-{m}-{p}":(m,p) for m in METHODS for p in POLICIES}
CELLS = tuple((t,d) for t in POLICIES for d in POLICIES)
PRIMARY = ("loc_hit","loc_strict","AUROC")
LABELS = ("none","true","wrong","invalid")


def registration(d, action):
    check(d==ROOT/"runs"/d.name and not d.is_symlink(),"run location")
    card=read(EXP/"results/runs"/(d.name+".json"))
    check(card["run_id"]==d.name and card["status"]=="passed" and card["action"]==action
          and card["artifact_uri"]==str(d) and card["acceptance"]["complete"]
          and card["acceptance"]["rc"]==0,"missing or unaccepted registration")
    return card


def grid(dirs):
    found={}
    for d in dirs:
        name=registration(d,"eval")["label"]
        check(name in JOBS and name not in found,"unexpected or repeated L3 run")
        found[name]=d
    check(found.keys()==JOBS.keys(),"incomplete L3")
    return found


def plan(c,key):
    path="configs/"+key+".json"
    src=Path(c["source_dir"])
    h=digest(EXP/path)
    check(h==read(src/"sha256.json")[path]==digest(src/path),"plan mismatch")
    spec=read(src/path)
    j,=[v for v in spec["jobs"] if v["label"]==c["label"]]
    expected={**spec.get("common",{}),**j}
    parents=list(expected.get("parents",[]))
    parent=Path(expected["init"]).parent.name
    if parent not in parents:
        parents.append(parent)
    check(all(c[f]==v for f,v in expected.items() if f!="parents") and c["parents"]==parents,
          "resolved job mismatch")
    if key=="l3":
        check(h==PLAN,"training plan drift")
    if key=="l2":
        check(h==l2.SHA,"L2 history mismatch")
    return h


def functions(src):
    targets={"learn":("stream","train","frozen_init","inputs","evaluate"),
             "worker":("optimizer","task_ce","restore","snapshot"),
             "evidence":("Comparison","add_evidence")}
    result={}
    for module,keys in targets.items():
        tree=ast.parse((src/"lt"/(module+".py")).read_text())
        for name in keys:
            node,=[n for n in tree.body if getattr(n,"name",None)==name]
            result[name]=sha256(ast.dump(node).encode()).hexdigest()
    return result


def job(d,label,m,action,key,locks):
    card=registration(d,action)
    c,ledger,proof=receipt(d,action)
    res=read(d/"result.json")
    src=Path(c["source_dir"])
    check(label==card["label"]==c["label"] and c["action"]==action and c["panels"]==card["split"]
          and c["parents"]==card["parent_run_ids"] and str(src)==card["snapshot_uri"]
          and digest(src/"sha256.json")==card["working_tree_hash"]==c["source_hash"]
          and read(d/"request.json")["config_sha256"]==proof["config"],"L3 job mismatch")
    for file in ("result.json","config.json","exit.json","request.json"):
        check(ledger[file]["sha256"]==digest(d/file),"receipt "+file)
    code=read(src/"sha256.json")
    for file,h in code.items():
        if file.startswith("lt/") and file.endswith(".py"):
            check(digest(src/file)==h,"source drift "+file)
    check(code["lt/mass.py"]==l2.MASS,"operator changed")
    proof.update(source=c["source_hash"],plan=plan(c,key),result=ledger["result.json"]["sha256"])
    if key!="l2":
        stable(locks["impl"],"definitions",rank.definitions(c,True),"adapter or host")
        stable(locks["impl"],"functions",functions(src),"learning or deployment")
    check(c["arch"]=="m512" and c.get("feature")==("map" if m=="map" else None)
          and c["side"]==448 and c["taps"]==[16] and c["k"]==64 and c["slots"]==[0] and c["ref_k"]==[16]
          and c["model_revision"]==rank.vs.rs.MODEL and c["dataset_revision"]==rank.vs.rs.DATA
          and c["attention"]=="sdpa" and c["precision"]=="BF16 host / FP32 adapter"
          and c["seed"]==42 and c["deterministic"] and c["require_cache"]
          and (c["start"],c["stop"],c["stride"])==(0,None,1)
          and not any(c.get(f) for f in ("resume","math_lm","spatial","route_k","control","contrast","pool",
                  "auxiliary","menu","binding_signal","scan_order","budgets","project","pixel_mirror"))
          and res["complete"] and res["cache_hits"]==768 and res["cache_writes"]==0 and res["items"]==384,
          "L3 protocol")
    stable(locks["impl"],"environment",c["env_hash"],"environment")
    return c,res,card["acceptance"],ledger,proof


def state(s,m,step,stream,base):
    w=s["weights"]
    sizes={"down.weight":(512,3584),"down.bias":(512,),"up.weight":(3584,512),"up.bias":(3584,)}
    if m=="map":
        sizes={"base."+k:v for k,v in sizes.items()}
        sizes.update({"down.weight":(128,8),"down.bias":(128,),"up.weight":(3584,128),"up.bias":(3584,)})
        check(core.weights({k[5:]:v for k,v in w.items() if k.startswith("base.")})==base
              and bool(w["up.weight"].count_nonzero())==bool(step)
              and (step or not w["up.bias"].count_nonzero()),"frozen base or residual")
    h=core.weights(w)
    check(s["arch"]==("m512+map" if m=="map" else "m512") and s["step"]==step and s["stream"]==stream
          and w.keys()==sizes.keys() and all(v.shape==sizes[k] and v.dtype==torch.float32 for k,v in w.items())
          and sum(v.numel() for k,v in w.items() if not k.startswith("base."))==PARAMS[m]
          and (m=="map" or (h!=base)==bool(step)),"weight shape or starting point")
    group,=s["opt"]["param_groups"]
    st=s["opt"]["state"]
    check(group["lr"]==LR[m] and group["weight_decay"]==0 and group["params"]==list(range(4))
          and set(st)==(set(range(4)) if step else set())
          and all(float(v["step"])==step and torch.isfinite(v["exp_avg"]).all()
                  and torch.isfinite(v["exp_avg_sq"]).all() for v in st.values())
          and s["scheduler"]["last_epoch"]==step,"optimizer schedule")
    return h


def slot(slots,vid,m,training,policy,locks):
    ref,q=slots
    meta=q["meta"]
    plain={k:q[k] for k in ("idx","sources","feature_sha256")}
    plain["meta"]={k:meta[k] for k in ("name","hw","k")}
    rank.vs.validate_slot(ref,"pool",16,vid,{},None)
    rank.vs.validate_slot(plain,"wide",64,vid,{},None)
    stable(locks["images"],vid,(ref,plain),"support, selection, or features")
    spec=meta["multiplicity"]
    mass=spec["query"]
    check(spec==dict(policy=policy,scope="all" if policy=="zero" else "tail",reference=1.,query=mass)
          and len(mass)==64 and np.isfinite(mass).all() and min(mass)>=.5 and abs(np.mean(mass)-1.)<1e-5,
          "query coefficient")
    stable(locks["bias"],(vid,policy),mass,"model-dependent weight")
    if m=="map":
        check(set(q)==set(plain)|{"extra_sha256","adapted_sha256"}
              and set(meta)==set(plain["meta"])|{"multiplicity","evidence","control","selected_wide"}
              and meta["evidence"]=="map" and meta["control"]=="aligned"
              and len(bytes.fromhex(q["extra_sha256"]))==len(bytes.fromhex(q["adapted_sha256"]))==32
              and len(meta["selected_wide"])==64 and np.isfinite(meta["selected_wide"]).all(),"map layout")
        stable(locks["map"],vid,(meta["selected_wide"],q["extra_sha256"]),"map changed")
        stable(locks["adapted"],(vid,training),q["adapted_sha256"],"projection changed before bias")
    else:
        check(set(q)==set(plain) and set(meta)==set(plain["meta"])|{"multiplicity"},"extra MLP features")


def coefficients(mass,d,full,idx):
    """Keep the recorded GPU tie order. Recheck normalization from the independent CPU cache."""
    z,f,r,v=[np.asarray(mass[p],float) for p in POLICIES]
    reverse=np.empty_like(f)
    reverse[np.argsort(d,kind="stable")]=np.sort(f)[::-1]
    check(np.array_equal(z,np.ones(64)) and np.array_equal(r,np.roll(f,32))
          and np.array_equal(v,reverse),"bias permutation")
    med=np.sort(full)[127]
    scale=max(np.sort(abs(full-med))[127],1e-4)*1.4826
    rel=np.clip((np.asarray(d)-med)/scale,-4.,12.)
    expected=.5+32*np.exp(rel)/np.exp(rel).sum()
    err=float(np.max(abs(full[idx]-d)))
    relative=float(np.max(abs(f/expected-1)))
    gap=float(np.delete(full,idx).max()-full[idx].min())
    check(err<5e-6 and relative<.005 and gap<1e-5,"cache rank or bias")
    return err,relative,max(0.,gap)


def cache(rows,locks):
    saved=lru_cache(maxsize=120)(load)
    files=sha256()
    stats=[]
    for row in rows:
        vid=row["view_id"]
        ref,q=locks["images"][vid]
        a,i,h=load(vid,row["image_sha256"])
        b,j,g=saved(row["support_view_ids"][0],row["support_sha256s"][0])
        files.update(json.dumps([i,h,j,g]).encode())
        idx=q["idx"]
        check(q["feature_sha256"]==tensor_hash(a["z"][idx]) and
              ref["feature_sha256"]==tensor_hash(route("pool",b,[],16)["z"]),"cache tensor")
        full=np.array(Routes(a,[b]).wide)
        mass={p:locks["bias"][vid,p] for p in POLICIES}
        stats.append(coefficients(mass,locks["map"][vid][0],full,idx))
    err,rel,gap=map(max,zip(*stats))
    return dict(groups=len(rows),cache=files.hexdigest(),max_abs=err,max_relative=rel,max_inversion=gap)


def training(d,m,p,base,rows,locks,tok):
    c,res,accepted,ledger,proof=job(d,f"L3-{m}-{p}",m,"train","l3",locks)
    check(c["train_mass"]==p and "mass_base" not in c and c["routes"]==["wide"]
          and c["manifests"]=={str(ROOT/"manifests/tune.jsonl"):core.TUNE}
          and c["fields"]==list(FIELDS[:3]) and c["objects_per_step"]==8 and c["lr"]==LR[m]
          and Path(c["init"])==BASE and base["checkpoint"]==c["init_sha256"]
          and res["step"]==res["total_steps"]==48 and res["initial_step"]==res["teacher_calls"]==0
          and res["training_routes"]=={"wide":384} and res["trainable"]==PARAMS[m]
          and res["arch"]==("m512+map" if m=="map" else "m512"),"training protocol")
    files={k:digest(d/k) for k in ("stream.json","inputs.jsonl.gz","updates.jsonl")}
    check(all(ledger[k]["sha256"]==v for k,v in files.items())
          and files["stream.json"]==res["stream"]==accepted["stream"],"training stream")
    stable(locks["stream"],p,res["stream"],"same bias and different order")
    states={}
    for step in (0,24,48):
        f=f"step-{step:05d}.pt"
        h=digest(d/f)
        check(h==ledger[f]["sha256"],"checkpoint digest")
        obj=torch.load(d/f,map_location="cpu",weights_only=False)
        states[step]=dict(checkpoint=h,weights=state(obj,m,step,res["stream"],base["weights"]))
        del obj
    stable(locks["init"],m,states[0]["weights"],"different initial weights")
    check(states[48]["weights"]==res["model_hash"]==accepted["model_hash"]
          and len({v["weights"] for v in states.values()})==3,"training endpoint")
    losses=[]
    with gzip.open(d/"inputs.jsonl.gz") as stream:
        for i,(r,item,line) in enumerate(zip(rows,read(d/"stream.json"),stream,strict=True)):
            vid=r["view_id"]
            x=k1.rs.parse(line)
            qids=[r["questions"][f]["question_id"] for f in FIELDS[:3]]
            expected=dict(i=i,epoch=0,view_id=vid,route="wide",k=64,supports=r["support_view_ids"][:1],
                          qids=qids,train_mass=p)
            check(item==expected and all(x[k]==v for k,v in item.items()) and x["step"]==i//8
                  and set(x)==set(item)|{"step","lengths","ce","slots"}
                  and len(x["ce"])==3 and all(v>=0 and math.isfinite(v) for v in x["ce"]),"training order")
            slot(x["slots"],vid,m,p,p,locks)
            if vid not in locks["lengths"]:
                locks["lengths"][vid]=[fo.positions(fo.tokens(tok,r["questions"][f]["prompt"],1),
                                                    x["slots"],16)[1] for f in FIELDS[:3]]
            check(x["lengths"]==locks["lengths"][vid],"train lengths")
            if i<8:
                stable(locks["initial_ce"],(vid,p),x["ce"],"initial loss at same bias")
                if m=="map":
                    stable(locks["initial_map"],vid,x["slots"][-1]["adapted_sha256"],"initial projection")
            losses.append(x["ce"])
    u=[k1.rs.parse(s) for s in (d/"updates.jsonl").read_bytes().splitlines()]
    check(len(u)==48 and all(v["step"]==i+1 and v["lr"]==LR[m] and v["up"]>0 and v["grad"]>0
          and all(math.isfinite(v[k]) for k in ("grad","up","down","ce")) for i,v in enumerate(u))
          and (u[0]["down"]==0.)==(m=="map") and any(v["down"]>0 for v in u[1:])
          and np.allclose(np.asarray(losses).reshape(48,8,3).mean((1,2)),[v["ce"] for v in u],
                          rtol=1e-5,atol=1e-6)
          and math.isclose(res["mean_ce"],np.mean([v["ce"] for v in u]),rel_tol=1e-6),"training updates")
    return dict(**proof,hashes=files,states=states,lr=LR[m],trainable=PARAMS[m],steps=48,
                groups=384,questions=1152,mean_ce=res["mean_ce"])


def deployed(c,res,trained,m,p):
    check(c["adapter"]==f"l3_{m}_{p}" and "train_mass" not in c and c.get("mass_base")=="wide"
          and c["routes"]==ROUTES and c["fields"]==list(FIELDS) and c.get("micro_eval",4)==4
          and c["panels"]==list(k1.DEVS) and trained["run"] in c["parents"]
          and Path(c["init"])==ROOT/"runs"/trained["run"]/"step-00048.pt"
          and c["init_sha256"]==trained["states"][48]["checkpoint"]
          and res["weights"]==trained["states"][48]["weights"],"deployment grid or parent")


def evaluation(d,c,res,accepted,ledger,proof,panels,tok,m,p,locks,files):
    check(c["routes"]==ROUTES and c["mass_base"]=="wide" and c.get("micro_eval",4)==4
          and list(c["manifests"])==[str(ROOT/"manifests"/(name+".jsonl")) for name in k1.DEVS]
          and accepted["weights"]==res["weights"],"B4 deployment")
    pred=defaultdict(dict)
    run=fo.collect(d,panels,1,tok,defaultdict(dict),pred,files)
    check(run["batches"]==[4] and all(ledger[f]["sha256"]==h for f,h in run["hashes"].items()),
          "deployment evidence")
    stable(locks["impl"],"template",run["protocol"]["template_sha256"],"template")
    correct=defaultdict(Counter)
    with gzip.open(d/"layouts.jsonl.gz") as stream:
        for row in sum(panels.values(),[]):
            v=row["view_id"]
            for policy in POLICIES:
                t=k1.rs.parse(next(stream))
                check(set(t)=={"id","view_id","route","slots","positions"}
                      and t["view_id"]==v and t["route"]=="wide__"+policy,"layout fields")
                slot(t["slots"],v,m,p,policy,locks)
                stable(locks["positions"],v,t["positions"],"M-RoPE")
                for f in FIELDS:
                    q=row["questions"][f]
                    answer=pred[c["adapter"]+"/"+t["route"]][q["question_id"]]
                    correct[t["route"]][f]+=int(q["answer"]==answer["pred"])
        check(not stream.read() and correct==res["correct"],"extra observations or incorrect counts")
    return {key.split("__")[-1]:v for key,v in pred.items()},dict(label=c["label"],proof=proof,**run)


def historical():
    """Reconstruct the common initialization and only registered original L2 64/16 controls."""
    registration(BASE.parent,"train")
    warm=rank.warm_manifest(ROOT)
    parent=rank.training(ROOT,EXP,"m512",BASE,warm)
    check(parent["checkpoint"]==rank.vs.rs.INIT and parent["weights"]==rank.vs.rs.WEIGHTS,"A1 drift")
    meta=dict(runs=[],files=[],parent=parent,historical=[],training={})
    panels=load_panels(ROOT/"manifests",k1.DEVS,1,meta["files"])
    dev=sum(panels.values(),[])
    train=core.tune(meta["files"])
    groups=lambda rows:{i for r in rows for i in (r["group_id"],r["support_group_ids"][0])}
    check(len({r["group_id"] for r in train+dev+warm})==1536
          and all(Counter(r["visibility"] for r in part)==dict(visible=96,normal=48,invisible=48)
                  for part in panels.values()) and groups(warm+train).isdisjoint(groups(dev)),"split")
    tick=meta["tokenizer"]=digest(fo.TOKENIZER)
    check(tick==read(ROOT/"provenance/model.json")["files"][str(fo.TOKENIZER)][0],"tokenizer")
    tok=Tokenizer.from_file(str(fo.TOKENIZER))
    locks=defaultdict(dict)
    answers={}
    for m,run in HISTORY.items():
        d=ROOT/"runs"/run
        name="L2-64-"+("m512" if m=="mlp" else "e1_map")+"-1"
        values=job(d,name,m,"eval","l2",locks)
        answers[m],proof=evaluation(d,*values,panels,tok,m,"history",locks,meta["files"])
        meta["historical"].append(proof)
    meta["dev_cache"]=cache(dev,locks)
    return panels,train,locks,meta,tok,answers


def collect(dirs):
    todo=grid(dirs)
    panels,train,locks,meta,tok,_=historical()
    arms={m:{} for m in METHODS}
    for label,(m,p) in JOBS.items():
        d=todo[label]
        values=job(d,label,m,"eval","l3-dev",locks)
        c,res=values[:2]
        t=training(Path(c["init"]).parent,m,p,meta["parent"],train,locks,tok)
        deployed(c,res,t,m,p)
        meta["training"][c["adapter"]]=t
        answers,proof=evaluation(d,*values,panels,tok,m,p,locks,meta["files"])
        for policy,by in answers.items():
            arms[m][p,policy]=by
        meta["runs"].append(proof)
        print(label,"passed",flush=True)
    check(len({t["states"][48]["weights"] for t in meta["training"].values()})==8
          and all(len(a)==1536 for by in arms.values() for a in by.values())
          and len(locks["map"])==len(locks["images"])==768 and len(locks["bias"])==3072,
          "incomplete L3")
    meta["training_cache"]=cache(train,locks)
    meta["identities"]={name:rank.trace_hash(lock) for name,lock in locks.items()}
    meta["implementation"]=locks["impl"]
    # Preserve the signed identity of each stream and the common pre-bias exposures.
    meta["stream_sha256"]=locks["stream"]
    meta["init_weights"]=locks["init"]
    return panels,arms,meta

def comparisons():
    """Each paired effect is right minus left. Interactions are changes of paired effects."""
    pairs={}
    interactions={}
    z,f=POLICIES[:2]
    for p in POLICIES[1:]:
        pairs.update({p+"_train_zero":((z,z),(p,z)),
                      p+"_train_fixed":((z,p),(p,p)),
                      p+"_deploy_zero":((z,z),(z,p)),
                      p+"_deploy_fixed":((p,z),(p,p)),
                      p+"_total":((z,z),(p,p))})
        interactions[p+"_interaction"]=(p+"_deploy_zero",p+"_deploy_fixed")
    for p in POLICIES[2:]:
        pairs.update({p+"_vs_focus_at_focus":((f,f),(p,f)),
                      p+"_vs_focus_at_control":((f,p),(p,p)),
                      p+"_train_at_focus":((z,f),(p,f)),
                      p+"_deploy_focus_at_control":((p,z),(p,f))})
        # Positive means replacing control training by focus training helps more at focus.
        interactions["match_focus_vs_"+p]=(p+"_vs_focus_at_focus",p+"_vs_focus_at_control")
        interactions["focus_specific_vs_"+p]=(p+"_deploy_focus_at_control",f+"_deploy_fixed")
    return pairs,interactions


PAIRS,INTERACTIONS=comparisons()


def contrasts(x):
    values=dict(zip(CELLS,np.moveaxis(x,-1,0),strict=True))
    out={name:(values[a],values[b]) for name,(a,b) in PAIRS.items()}
    difference={name:y-x for name,(x,y) in out.items()}
    out.update({name:(difference[a],difference[b]) for name,(a,b) in INTERACTIONS.items()})
    return out


def estimates(point,prod,item,metrics,info,obs=None):
    p,q=contrasts(prod),contrasts(item)
    pairs=contrasts(obs) if obs is not None else {}
    for name,(x,y) in contrasts(point).items():
        lo,hi=np.percentile(p[name][1]-p[name][0],[2.5,97.5],axis=0)
        a,b=np.percentile(q[name][1]-q[name][0],[2.5,97.5],axis=0)
        change=pairs[name][1]-pairs[name][0] if pairs else None
        for i,metric in enumerate(metrics):
            yield dict(**info,effect=name,metric=metric,before=x[i],after=y[i],delta=y[i]-x[i],
                       lo=lo[i],hi=hi[i],item_lo=a[i],item_hi=b[i],product_draws=len(prod),item_draws=len(item),
                       up=int((change[:,i]>0).sum()) if pairs else None,
                       down=int((change[:,i]<0).sum()) if pairs else None)


def location(row,by):
    q=row["questions"]["loc"]
    p=by[q["question_id"]]
    raw=q["option_ids"].get(p["pred"])
    v=dict(zip(p["option_order"],p["logits"],strict=True))
    v.pop(NONE)
    best=[k for k in v if v[k]==max(v.values())]
    return raw,best[0] if len(best)==1 else "tie"


def category(value,truth):
    if value is None:
        return "invalid"
    if value==NONE:
        return "none"
    if value=="tie":
        return "tie"
    return "true" if value==truth else "wrong"


def flows(rows,by,m,panel):
    """Describe all actual and forced transitions, retaining invalid answers and top ties."""
    positions={key:[location(r,by[key]) for r in rows] for key in CELLS}
    for pair,(left,right) in PAIRS.items():
        for index,labels in enumerate((LABELS,("true","wrong","tie"))):
            counts=Counter()
            rewrites=0
            for r,a,b in zip(rows,positions[left],positions[right],strict=True):
                truth=r["questions"]["loc"]["semantic_answer"]
                u,v=category(a[index],truth),category(b[index],truth)
                counts[u+"_to_"+v]+=1
                rewrites+=int(u==v=="wrong" and a[index]!=b[index])
            output={a+"_to_"+b:counts[a+"_to_"+b] for a in (*LABELS,"tie") for b in (*LABELS,"tie")}
            check(sum(output.values())==len(rows) and all(counts[a+"_to_"+b]==0
                  for a in (*LABELS,"tie") for b in (*LABELS,"tie") if a not in labels or b not in labels),
                  "flow accounting")
            yield dict(method=m,panel=panel,n=len(rows),effect=pair,readout=("actual","strict")[index],
                       wrong_changed=rewrites,**output)


def outcomes(row,by):
    val=k1.metrics(row,by)
    raw,best=location(row,by)
    val.update(loc_invalid=raw is None,loc_none=raw==NONE)
    if row["visibility"]=="visible":
        truth=row["questions"]["loc"]["semantic_answer"]
        val.update(loc_tie=best=="tie",loc_wrong=category(raw,truth)=="wrong",
                   joint_strict=val["loc_strict"] and val["type_strict"])
        check(val["loc_hit"]==(raw==truth) and val["loc_strict"]==(best==truth),"location coding")
    return val


def summarize(panels,arms,draws,seed):
    check(set(arms)==set(METHODS) and all(set(by)==set(CELLS) for by in arms.values())
          and list(panels)==list(k1.DEVS),"incomplete L3 matrix")
    tables=dict(primary=[],specificity=[],effects=[],counts=[],flows=[])
    for panel,rows in {**panels,"pooled":sum(panels.values(),[])}.items():
        for m,by in arms.items():
            counts={key:dict(panel=panel,method=m,training=key[0],deployment=key[1],
                             trainable=PARAMS[m],lr=LR[m],kq=64,kr=16) for key in CELLS}
            data=[[outcomes(r,by[cell]) for cell in CELLS] for r in rows]
            visible=[r for r in rows if r["visibility"]=="visible"]
            tables["flows"].extend(flows(visible,by,m,panel))
            for subset in ("visible","normal","invisible"):
                ids=[i for i,r in enumerate(rows) if r["visibility"]==subset]
                prod=[rows[i]["category"] for i in ids]
                objs=[rows[i]["group_id"] for i in ids]
                check(len(set(objs))==len(ids),"repeated object")
                names=["vis_alarm","type_alarm","loc_alarm","singles","vis_score","loc_score",
                       "loc_invalid","loc_none"]
                if subset=="visible":
                    names+=["loc_hit","loc_strict","loc_tie","loc_wrong","loc_margin","loc_truth_vs_none",
                            "loc_concrete","type_hit","type_strict","joint_strict","binding_hit"]
                x=np.array([[[a[k] for a in data[i]] for k in names] for i in ids],float)
                for j,key in enumerate(CELLS):
                    counts[key]["n_"+subset]=len(ids)
                    for metric,v in zip(names,x[:,:,j].T,strict=True):
                        counts[key][subset+"_"+metric]=v.mean() if metric.endswith(("_margin","_score","_vs_none")) else int(v.sum())
                def boot(labels):
                    a=k1.bootstrap(x.reshape(len(ids),-1),labels,draws,seed)
                    check(a is not None,"too few clusters")
                    return a.reshape(draws,len(names),len(CELLS))
                info=dict(panel=panel,method=m,subset=subset,n=len(ids),products=len(set(prod)))
                tables["effects"].extend(estimates(x.mean(0),boot(prod),boot(objs),names,info,x))
            for neg in ("both","normal","invisible"):
                ids=[i for i,r in enumerate(rows) if neg=="both" or r["visibility"] in ("visible",neg)]
                scores=np.array([[a["vis_score"] for a in data[i]] for i in ids])
                pos=[rows[i]["visibility"]=="visible" for i in ids]
                prod=[rows[i]["category"] for i in ids]
                objs=[rows[i]["group_id"] for i in ids]
                point,reps=k1.auc_replicates(scores,pos,prod,draws,seed)
                _,items=k1.auc_replicates(scores,pos,objs,draws,seed)
                check(reps is not None and items is not None and len(reps) and len(items),"empty AUROC")
                info=dict(panel=panel,method=m,subset="visible_vs_"+neg,n=len(ids),products=len(set(prod)))
                tables["effects"].extend(estimates(point[None,:],reps[:,None,:],items[:,None,:],["AUROC"],info))
                for key,value in zip(CELLS,point,strict=True):
                    counts[key]["auc_"+neg]=value
            tables["counts"].extend(counts.values())
    focused=[v for v in tables["effects"] if v["metric"] in PRIMARY and v["subset"] in ("visible","visible_vs_both")]
    for effect in ("focus1_interaction","focus1_train_fixed","focus1_train_zero"):
        tables["primary"].extend(v for v in focused if v["effect"]==effect)
    for p in ("reverse1","roll1"):
        for effect in (p+"_interaction",p+"_train_fixed",p+"_train_zero",p+"_train_at_focus",
                       "match_focus_vs_"+p,"focus_specific_vs_"+p):
            tables["specificity"].extend(v for v in focused if v["effect"]==effect)
    return tables


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,nargs=8,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    a=parser.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<=set(range(24,28))
          and a.out.parent.resolve()==(ROOT/"scores").resolve() and not a.out.exists() and not a.out.is_symlink()
          and a.bootstrap>0 and a.seed>=0,"CPU or output boundary")
    panels,arms,meta=collect(a.runs)
    tables=summarize(panels,arms,a.bootstrap,a.seed)
    modules=("focus_training","core_context_audit","focus_audit","network_rank","selector_audit",
             "key_access_audit","swap_brief","field_order","control_score","score","score_compare","score_io",
             "reference_score","host","routes","routes_map_extract","routes_map","mass","pixel_audit")
    meta.update(command=[sys.executable,"-B","-m","lt.focus_training",*sys.argv[1:]],
                source={s:digest(EXP/"lt"/(s+".py")) for s in modules},plan=PLAN,policies=POLICIES,
                pairs=PAIRS,interactions=INTERACTIONS,bootstrap=a.bootstrap,seed=a.seed,
                groups=384,panel=dict(groups=384,names=list(k1.DEVS)),
                arms=[dict(adapter=f"l3_{m}_{t}",route="wide__"+d,kr=[16],kq=64,greedy_conflicts=0)
                      for m in METHODS for t,d in CELLS])
    k1.save(a.out,tables,meta)
    print(a.out,digest(a.out/"summary.json"),flush=True)


if __name__=="__main__":
    main()
