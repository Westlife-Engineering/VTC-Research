"""K6. CPU-only matched audit of true 16 + 16 prefixes and prior A2/K2 controls."""
from __future__ import annotations

import argparse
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

from . import core_context as cc, key_access_audit as k1, key_gain_audit as k2
from . import network_rank as rank
from .control_score import digest, read, run_predictions, stable
from .host import tensor_hash
from .key_depth_audit import HISTORY, HISTORY_SHA
from .locks import ROOT
from .routes import Routes, route
from .routes_map_extract import load
from .score_io import FIELDS, check, load_manifest
from .swap_brief import receipt

EXP = k1.EXP
PLAN = "3437674c52fb90f3fcdfb734b8292970e1623decf1257c9cd659657ab44a3017"
CODE = "7e60d5b3952ad4886b0e117d6ef1b1d2a7d7aa582ccd3e39852fc03dc123d5d9"
TUNE = "05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d"
ZERO = tensor_hash(torch.zeros(16,3584))
MASKED = tensor_hash(torch.zeros(16,48))
MODES = ("cross","both","future","self","project")
GAIN = ("native","zero","tail4")
CONTROLS = ("aligned","shuffle","position","reverse","off")
HISTORICAL = ("A2_16","A2_64","K2_native","K2_zero","K2_tail4")
PRIMARY = {f"cross_minus_{m}":(m+"_aligned","cross_aligned") for m in MODES[1:]}
PAIRS = {**PRIMARY, "cross_minus_16":("A2_16","cross_aligned"),
         "cross_minus_64":("A2_64","cross_aligned"),
         "future_retrain":("cross_reverse","future_aligned"),
         "future_total":("cross_aligned","future_aligned"),
         "cross4_minus_K2":("K2_tail4","cross_tail4")}
for op in ("shuffle","position","reverse","off"):
    PAIRS["cross_"+op]=("cross_aligned","cross_"+op)
for mode in MODES:
    PAIRS[mode+"_gain"]=(mode+"_zero",mode+"_tail4")
    PAIRS[mode+"_zero_drift"]=(mode+"_native",mode+"_zero")
    if mode!="cross":
        PAIRS["cross4_minus_"+mode]=(mode+"_tail4","cross_tail4")
REPLAY = {"K2_native":("A2_16","K2_native"),"K2_zero":("K2_native","K2_zero")}
for mode in MODES:
    REPLAY[mode+"_off"]=("A2_16",mode+"_off")
    REPLAY[mode+"_native"]=(mode+"_aligned",mode+"_native")
    REPLAY[mode+"_zero"]=(mode+"_native",mode+"_zero")


def variants(phase,mode):
    if phase=="gain":
        return GAIN
    return CONTROLS if mode=="cross" else ("aligned","off")


JOBS={f"K6-{p}-{m}":(p,m) for p in ("dev","gain") for m in MODES}
ARMS=(*HISTORICAL,*(m+"_"+ctl for p,m in JOBS.values() for ctl in variants(p,m)))


def historical():
    """Read only three already-audited jobs. Reconstruct the actual geometry from A2."""
    check(digest(HISTORY/"summary.json")==HISTORY_SHA,"K2 audit receipt")
    old=read(HISTORY/"summary.json")
    records={r["label"]:r for r in old["runs"]}
    names=["A2-low-wide-384","A2-dev-wide-384","K2-wide-wide-16"]
    paths=[ROOT/"runs"/records[s]["run_id"] for s in names]
    for d,expected in zip(paths,names,strict=True):
        check(k2.passed(ROOT,d)==expected,"missing historical registration")
    panels,prior,locks,meta=k1.collect(ROOT,[(paths[i],"wide",n,None) for i,n in enumerate((16,64))])
    check(meta["runs"]==[records[n] for n in names[:2]],"A2 receipt drift")
    arms={"A2_"+str(n):prior["wide","wide","native"+str(n)] for n in (16,64)}
    d=paths[-1]
    c=k1.protocol(ROOT,d,"wide",16,"wide")
    run=run_predictions(d,panels,1,set(),{}, {},meta["files"])
    run["hashes"]["evidence.json"]=digest(d/"evidence.json")
    check(dict(label=c["label"],**run)==records[names[-1]],"K2 records changed")
    meta["runs"].append(records[names[-1]])
    meta["history"]=dict(source=str(HISTORY),sha256=HISTORY_SHA)
    with gzip.open(d/"layouts.jsonl.gz") as trace,(d/"pred.jsonl").open("rb") as pred:
        for r in sum(panels.values(),[]):
            for name in c["routes"]:
                t=k1.rs.parse(next(trace))
                mode=name.split("__")[1]
                k2.layout(r,t,"wide",16,mode,locks)
                for f in FIELDS:
                    p=k1.rs.parse(next(pred))
                    qid=r["questions"][f]["question_id"]
                    check(p["question_id"]==qid and p["route"]==name,"K2 question")
                    if mode in GAIN:
                        arms.setdefault("K2_"+mode,{})[qid]=p
        check(not trace.read() and not pred.read(),"K2 tail")
    return panels,arms,locks,meta,c


def evidence(d,action,label):
    """Stop before reading any unregistered execution directory."""
    check(d==ROOT/"runs"/d.name and not d.is_symlink(),"unexpected run location")
    card=read(EXP/"results/runs"/(d.name+".json"))
    check(card["status"]=="passed" and card["action"]==action and card["label"]==label
          and card["acceptance"]["complete"] and card["acceptance"]["rc"]==0
          and card["artifact_uri"]==str(d),"registration or action")
    c,ledger,proof=receipt(d,action)
    src=Path(c["source_dir"])
    check(c["label"]==label and c["action"]==action and c["parents"]==card["parent_run_ids"]
          and c["panels"]==card["split"] and card["snapshot_uri"]==str(src)
          and c["source_hash"]==card["working_tree_hash"]==digest(src/"sha256.json")
          and proof["config"]==read(d/"request.json")["config_sha256"],"job identity")
    for filename in ("config.json","result.json","request.json","exit.json"):
        check(ledger[filename]["sha256"]==digest(d/filename),"receipt "+filename)
    source=read(src/"sha256.json")
    for f,h in source.items():
        if f.startswith("lt/") and f.endswith(".py"):
            check(h==digest(src/f),"source drift "+f)
    check(source["lt/core_context.py"]==CODE and source["lt/mass.py"]==k1.MODULES["mass"],
          "K6 operator version")
    cc.validate(c)
    check(c["seed"]==42 and c["deterministic"] and c["require_cache"] and c["taps"]==[16]
          and not c.get("resume") and not c.get("math_lm")
          and (c["start"],c["stop"],c["stride"])==(0,None,1),"K6 serving or training drift")
    result=read(d/"result.json")
    check(result["complete"] and result["cache_hits"]==768 and result["cache_writes"]==0,
          "incomplete or wrong cache")
    proof.update(source=c["source_hash"],result=ledger["result.json"]["sha256"])
    return c,result,card["acceptance"],ledger,proof


def job_plan(dirs):
    check(len(dirs)==10,"need 10 K6 jobs")
    todo={}
    for d in dirs:
        check(d==ROOT/"runs"/d.name,"K6 run location")
        reg=read(EXP/"results/runs"/(d.name+".json"))
        label=reg["label"]
        check(reg["status"]=="passed" and label in JOBS and label not in todo,"job not passed or duplicate")
        todo[label]=d
    return todo


def weights(state):
    h=sha256()
    for key,x in state.items():
        check(torch.isfinite(x).all().item(),"nonfinite checkpoint")
        h.update(key.encode())
        h.update(bytes.fromhex(tensor_hash(x)))
    return h.hexdigest()


def train_parent(config):
    d=Path(config["init"]).parent
    check(d==ROOT/"runs"/d.name and k2.passed(ROOT,d)=="A2-wide","wrong frozen parent")
    c,ledger,proof=receipt(d,"train")
    path=d/"step-00384.pt"
    check(str(path)==config["init"] and ledger[path.name]["sha256"]==digest(path)==config["init_sha256"],
          "A2 weights")
    state=torch.load(path,map_location="cpu",weights_only=False)
    h=weights(state["weights"])
    check(c["arch"]==state["arch"]=="m512" and state["step"]==384 and
          h==read(d/"result.json")["model_hash"],"A2 frozen adapter")
    return dict(**proof,sha256=config["init_sha256"],weights=h)


def state_proof(d,mode,ledger,base,step,stream):
    name=f"step-{step:05d}.pt"
    h=digest(d/name)
    check(h==ledger[name]["sha256"],"checkpoint changed")
    obj=torch.load(d/name,map_location="cpu",weights_only=False)
    w=obj["weights"]
    check(obj["arch"]==f"m512+{cc.VERSION}+{mode}" and obj["step"]==step and obj["stream"]==stream
          and set(w)=={"base.down.weight","base.down.bias","base.up.weight","base.up.bias",
                       "down.weight","up.weight"} and w["down.weight"].shape==(64,3584)
          and w["up.weight"].shape==(3584,64) and all(v.dtype==torch.float32 for v in w.values())
          and weights({k[5:]:v for k,v in w.items() if k.startswith("base.")})==base
          and bool(w["up.weight"].count_nonzero())==bool(step),"architecture, frozen A2 or initialization")
    opt=obj["opt"]
    check(len(opt["param_groups"])==1 and len(opt["param_groups"][0]["params"])==2
          and opt["param_groups"][0]["lr"]==.001 and opt["param_groups"][0]["weight_decay"]==0
          and len(opt["state"])==(2 if step else 0)
          and all(float(v["step"])==step for v in opt["state"].values()),"optimizer state")
    return dict(checkpoint=h,weights=weights(w))


def image_proof(r,query,ref,saved,files):
    """Read the frozen CPU cache once, hashing actual raw donor vectors. No label access."""
    q,ident,h=load(r["view_id"],r["image_sha256"])
    nr,key,hr=saved(r["support_view_ids"][0],r["support_sha256s"][0])
    files.update(json.dumps([ident,h,key,hr]).encode())
    check(ref["feature_sha256"]==tensor_hash(route("pool",nr,[],16)["z"]),"support cache")
    idx=query["idx"]
    check(query["feature_sha256"]==tensor_hash(q["z"][idx]),"core cache")
    s=Routes(q,[nr]).wide
    top=sorted(range(256),key=s.__getitem__,reverse=True)
    ids=query["meta"]["core_context"]["keys"]
    check(len(ids)==48 and sorted(set(ids))==ids and not set(idx)&set(ids)
          and 0<=ids[0]<=ids[-1]<256,"external donors")
    dense=sorted(idx+ids)
    mismatches=[]
    for n,got in ((16,idx),(64,dense)):
        if sorted(top[:n])!=got:
            # Distinct CPU and CUDA GEMMs may round across an extremely close cutoff.
            outside=set(range(256))-set(got)
            gap=max(s[i] for i in outside)-min(s[i] for i in got)
            check(gap<=1e-5,"material wide rank discrepancy")
            mismatches.append((n,gap))
    return dict(idx=idx,keys=ids,external=tensor_hash(q["z"][ids]),internal=tensor_hash(q["z"][idx*3]),
                rank_drift=mismatches)


def side(q,proof,mode,ctl):
    check(set(q)=={"idx","sources","meta","feature_sha256","extra_sha256","adapted_sha256"}
          and q["idx"]==proof["idx"],"K6 slot or core changed")
    info=q["meta"]["core_context"]
    external=mode in cc.EXTERNAL
    donors=proof["keys"] if external else proof["idx"]*3
    check(info==dict(version=cc.VERSION,mode=mode,control=ctl,rank=64,keys=donors,
                     additional=48 if external else 0,permutation_seed=cc.SEED if ctl=="shuffle" else None,
                     donor_sha256=proof["external" if external else "internal"],
                     attention_sha256=info["attention_sha256"]),"wrong donor, policy or control")
    for h in (q["extra_sha256"],q["adapted_sha256"],info["attention_sha256"]):
        check(len(bytes.fromhex(h))==32,"missing K6 tensor hash")
    if ctl=="off":
        check(q["extra_sha256"]==ZERO and info["attention_sha256"]==MASKED,"off path still active")
    return info


def strip_slot(q,arm):
    plain={k:q[k] for k in ("idx","sources","meta","feature_sha256")}
    meta=plain["meta"]=dict(plain["meta"])
    meta.pop("core_context")
    if arm in ("zero","tail4"):
        tail=arm=="tail4"
        check(meta.pop("multiplicity")==dict(policy=arm,scope="tail" if tail else "all",reference=1.,
                                          query=[4. if tail else 1.]*16),"wrong gain")
    check(meta==dict(name="wide",hw=[16,16],k=16),"extra or missing layout metadata")
    return plain


def cache_meta(images,receipt_hash):
    gaps=[(n,g) for item in images.values() for n,g in item["rank_drift"]]
    return dict(groups=len(images),cache_receipt=receipt_hash.hexdigest(),
                layout_sha256=rank.trace_hash(images),rank_drift=len(gaps),
                rank_drift_16=sum(n==16 for n,g in gaps),max_inversion=max([0.]+[g for n,g in gaps]))


def reference_images(rows,locks):
    images={}
    cache=lru_cache(maxsize=120)(load)
    log=sha256()
    for r in rows:
        v=r["view_id"]
        core=locks["idx"][v,"wide",16]
        keys=sorted(set(locks["idx"][v,"wide",64])-set(core))
        stub=dict(idx=core,feature_sha256=locks["feature"][v,"wide",16],
                  meta=dict(core_context=dict(keys=keys)))
        images[v]=image_proof(r,stub,locks["ref"][r["support_view_ids"][0]],cache,log)
    return images,cache_meta(images,log)


def tune(files):
    path=ROOT/"manifests/tune.jsonl"
    check(digest(path)==TUNE,"wrong training split")
    rows,qs,info=load_manifest(path,FIELDS[:3],files,1)
    check(len(qs)==1152 and info["role"]=="train" and len(rows)==384,"tune panel")
    return rows


def common(c,locks):
    check(c["arch"]=="m512" and c["k"]==16 and c["ref_k"]==[16],"fixed K6")
    for name in ("model_revision","dataset_revision","precision","attention","env_hash","seed"):
        check(c[name]==locks["model"]["wide"][name],"K6 host mismatch "+name)
    stable(locks["impl"],"base",rank.definitions(c,True),"K6 adapter or model definitions")


def training(mode,d,base,rows,locks,tok):
    c,res,accept,ledger,proof=evidence(d,"train","K6-"+mode)
    common(c,locks)
    check(rank.planned(EXP,"k6-train",c)==PLAN and c["core_context"]==mode
          and c["panels"]==["tune"] and c["manifests"]=={str(ROOT/"manifests/tune.jsonl"):TUNE}
          and c["fields"]==list(FIELDS[:3]) and c.get("epochs",1)==1
          and c["init_sha256"]==base["sha256"] and Path(c["init"]).parent.name==base["run"]
          and res["trainable"]==458752 and res["teacher_calls"]==res["initial_step"]==0
          and res["step"]==res["total_steps"]==48 and res["items"]==384
          and res["training_routes"]=={"wide":384} and res["arch"]=="m512+"+cc.VERSION+"+"+mode,
          "K6 warm start or training schedule")
    hashes={f:digest(d/f) for f in ("stream.json","inputs.jsonl.gz","updates.jsonl")}
    check(all(ledger[f]["sha256"]==h for f,h in hashes.items())
          and hashes["stream.json"]==res["stream"]==accept["stream"],"training stream")
    stable(locks["impl"],"stream",res["stream"],"mismatched training exposure")
    states={step:state_proof(d,mode,ledger,base["weights"],step,res["stream"]) for step in (0,24,48)}
    stable(locks["impl"],"initial",states[0]["weights"],"unequal initialization")
    check(states[48]["weights"]==accept["model_hash"]==res["model_hash"],"final checkpoint")
    cache=lru_cache(maxsize=120)(load)
    log=sha256()
    losses=[]
    with gzip.open(d/"inputs.jsonl.gz") as stream:
        for i,(row,request,record) in enumerate(zip(rows,read(d/"stream.json"),stream,strict=True)):
            item=k1.rs.parse(record)
            vid=row["view_id"]
            expected=dict(i=i,epoch=0,view_id=vid,route="wide",k=16,supports=row["support_view_ids"][:1],
                          qids=[row["questions"][f]["question_id"] for f in FIELDS[:3]])
            check(request==expected and all(item[k]==v for k,v in expected.items()) and item["step"]==i//8
                  and len(item["ce"])==3 and all(math.isfinite(x) and x>=0 for x in item["ce"]),
                  "training item or step")
            ref,q=item["slots"]
            plain=strip_slot(q,"aligned")
            rank.vs.validate_slot(plain,"wide",16,vid,{},None)
            rank.vs.validate_slot(ref,"pool",16,vid,{},None)
            stable(locks["warm"],vid,[ref,plain],"training reference/core")
            if mode=="cross":
                lengths=[k1.fo.positions(k1.fo.tokens(tok,row["questions"][f]["prompt"],1),
                                         item["slots"],16)[1] for f in FIELDS[:3]]
                locks["lengths"][vid]=lengths
                locks["train_images"][vid]=image_proof(row,q,ref,cache,log)
            check(item["lengths"]==locks["lengths"][vid],"train prompt lengths")
            side(q,locks["train_images"][vid],mode,"aligned")
            if i<8:
                check(q["extra_sha256"]==ZERO,"nonzero initial residual")
                stable(locks["initial_features"],vid,q["adapted_sha256"],"initial forward pass")
            losses.append(item["ce"])
    updates=[k1.rs.parse(x) for x in (d/"updates.jsonl").read_bytes().splitlines()]
    check(len(updates)==48 and all(u["step"]==j+1 and u["lr"]==.001 and u["up"]>0 and u["grad"]>0
          and all(math.isfinite(u[k]) for k in ("grad","down","up","ce")) for j,u in enumerate(updates))
          and updates[0]["down"]==0. and any(u["down"]>0 for u in updates[1:])
          and np.allclose(np.array(losses).reshape(48,8,3).mean((1,2)),[u["ce"] for u in updates],
                          rtol=1e-5,atol=1e-6),"training update log")
    if mode=="cross":
        proof["training_cache"]=cache_meta(locks["train_images"],log)
    return dict(**proof,trainable=res["trainable"],steps=48,hashes=hashes,states=states)


def validate_test(c,res,mode,phase,t):
    accepted=list(variants(phase,mode))
    check(c["core_context"]==mode and c["adapter"]=="k6_"+mode
          and c["routes"]==["wide__"+v for v in accepted]
          and c.get("mass_base")==("wide" if phase=="gain" else None)
          and c.get("core_control","aligned")=="aligned" and res["processed"]==384
          and Path(c["init"])==ROOT/"runs"/t["run"]/"step-00048.pt" and t["run"] in c["parents"]
          and c["init_sha256"]==t["states"][48]["checkpoint"]
          and res["weights"]==t["states"][48]["weights"],"wrong K6 evaluation job")


def layout(row,t,mode,arm,images,locks):
    ref,q=t["slots"]
    v=row["view_id"]
    ctl="aligned" if arm in GAIN else arm
    check(t["route"]=="wide__"+arm and t["view_id"]==v,"layout order")
    info=side(q,images[v],mode,ctl)
    plain=strip_slot(q,arm)
    k1.layout(row,dict(t,slots=[ref,plain]),"wide",16,"native16",locks)
    # Compare the actual side tensors, not just the resulting answer. Only the
    # attention-mask metadata may change with the independently assigned gain.
    stable(locks["side"],(v,mode,ctl),[info,q["extra_sha256"],q["adapted_sha256"]],
           "extra, attention, or adapted hash changed")
    if ctl=="off":
        stable(locks["off"],v,q["adapted_sha256"],"off failed to reproduce same base")
    if mode in cc.EXTERNAL:
        stable(locks["donors"],v,info["donor_sha256"],"external donor drift")


def activation(rows,locks):
    """Per-image fingerprint changes, retaining all views in subsequent scoring."""
    result={}
    for mode in MODES:
        for ctl in variants("dev",mode):
            before="off" if ctl=="aligned" else "aligned"
            if ctl=="off":
                continue
            cells=[]
            for r in rows:
                v=r["view_id"]
                left,right=(locks["side"][v,mode,k] for k in (before,ctl))
                cells.append((left[0]["attention_sha256"]!=right[0]["attention_sha256"],
                              left[1]!=right[1],left[2]!=right[2]))
            a,b,c=map(sum,zip(*cells))
            result[mode+"_"+ctl]=dict(before=before,n=len(rows),attention_changed=a,
                                     update_changed=b,adapted_changed=c)
    return result


def collect(dirs):
    todo=job_plan(dirs)
    check(digest(EXP/"lt/core_context.py")==CODE and cc.VERSION=="core-context-v2" and
          cc.MODES==MODES and cc.CONTROLS==CONTROLS and cc.MASS_ARMS==tuple("wide__"+b for b in GAIN),
          "audit or operator version")
    panels,arms,locks,meta,prior=historical()
    base=meta["parent"]=train_parent(prior)
    tok=Tokenizer.from_file(str(k1.fo.TOKENIZER))
    rows=sum(panels.values(),[])
    train=tune(meta["files"])
    groups=lambda part:{i for r in part for i in (r["group_id"],r["support_group_ids"][0])}
    check(groups(rows).isdisjoint(groups(train)),"training/development overlap")
    images,meta["eval_cache"]=reference_images(rows,locks)
    trained=meta["training"]={}
    for label,(phase,mode) in JOBS.items():
        d=todo[label]
        c,res,accepted,_,proof=evidence(d,"eval",label)
        common(c,locks)
        k1.protocol(ROOT,d,"wide",16,"wide")
        if mode not in trained:
            trained[mode]=training(mode,Path(c["init"]).parent,base,train,locks,tok)
        validate_test(c,res,mode,phase,trained[mode])
        run=run_predictions(d,panels,1,set(),{}, {},meta["files"])
        check(accepted["weights"]==res["weights"] and run["protocol"]["template_sha256"]==
              locks["model"]["wide"]["template_sha256"],"template or deployment weights")
        meta["runs"].append(dict(label=label,proof=proof,**run))
        correct=defaultdict(Counter)
        with gzip.open(d/"layouts.jsonl.gz") as stream,(d/"pred.jsonl").open("rb") as pred:
            for r in rows:
                for arm in variants(phase,mode):
                    t=k1.rs.parse(next(stream))
                    layout(r,t,mode,arm,images,locks)
                    for f in FIELDS:
                        p=k1.rs.parse(next(pred))
                        q=r["questions"][f]
                        qid=q["question_id"]
                        a=arms["A2_16"][qid]
                        check(p["route"]==t["route"] and p["layout_id"]==t["id"] and p["field"]==f
                              and p["adapter"]==c["adapter"] and all(p[k]==a[k] for k in
                              ("question_id","option_order","prompt_sha256","length","kq","kr","kextra",
                               "group_id","object_id","support_view_ids","view_id","target"))
                              and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"],
                              "K6 order, budget or question mismatch")
                        correct[t["route"]][f]+=int(p["pred"]==q["answer"])
                        arms.setdefault(mode+"_"+arm,{})[qid]=p
            check(not stream.read() and not pred.read() and correct==res["correct"],"tail or count mismatch")
        print(label,"passed",flush=True)
    check(len(set(t["states"][48]["weights"] for t in trained.values()))==5
          and len(locks["off"])==len(locks["donors"])==384 and len(locks["side"])==384*13
          and set(arms)==set(ARMS) and all(len(a)==1536 for a in arms.values()),"incomplete K6 matrix")
    meta["activation"]={panel:activation(part,locks) for panel,part in panels.items()}
    meta["identities"]=dict(**locks["impl"],off=rank.trace_hash(locks["off"]),
                            side=rank.trace_hash(locks["side"]),training=rank.trace_hash(locks["warm"]))
    return panels,arms,meta


def endpoint_rows(rows,arms,panel):
    """Separate native replay checks from explicit-mask numerical drift."""
    for name,(a,b) in REPLAY.items():
        for f in FIELDS:
            qs=[r["questions"][f] for r in rows]
            x,y=([arms[k][q["question_id"]] for q in qs] for k in (a,b))
            p,z=(np.array([v["logits"] for v in s],float) for s in (x,y))
            gap=np.abs(z-p)
            changed=np.array([s["first_id"]!=t["first_id"] for s,t in zip(x,y,strict=True)])
            tie=(p==p.max(1,keepdims=True)).sum(1)>1
            before,after=(np.array([q["answer"]==v["pred"] for q,v in zip(qs,s,strict=True)])
                          for s in (x,y))
            yield dict(panel=panel,effect=name,left=a,right=b,field=f,n=len(rows),
                       boundary="mask" if name.endswith("_zero") else "replay",
                       first_changed=int(changed.sum()),nonzero=int((gap.max(1)>0).sum()),
                       max_abs=gap.max(),mean_abs=gap.mean(),changed_from_tie=int((changed&tie).sum()),
                       rescued=int((~before&after).sum()),lost=int((before&~after).sum()))


def contrasts(x):
    p=dict(zip(ARMS,np.moveaxis(x,-1,0),strict=True))
    out={name:(p[a],p[b]) for name,(a,b) in PAIRS.items()}
    # Compare changes at the same two explicit masks. Never use native as gain zero.
    for m in MODES[1:]:
        out["gain_interaction_"+m]=(p["cross_zero"]-p[m+"_zero"],
                                    p["cross_tail4"]-p[m+"_tail4"])
    out["gain_interaction_base"]=(p["cross_zero"]-p["K2_zero"],p["cross_tail4"]-p["K2_tail4"])
    return out


def estimates(point,by_product,by_object,names,meta,items=None):
    prod,obj=contrasts(by_product),contrasts(by_object)
    obs=contrasts(items) if items is not None else {}
    for key,(a,b) in contrasts(point).items():
        x,y=prod[key]
        u,v=obj[key]
        lo,hi=np.percentile(y-x,[2.5,97.5],axis=0)
        l,h=np.percentile(v-u,[2.5,97.5],axis=0)
        change=obs[key][1]-obs[key][0] if obs else None
        for j,metric in enumerate(names):
            binary=change is not None and metric not in ("loc_margin","type_margin","vis_score")
            yield dict(**meta,metric=metric,effect=key,before=a[j],after=b[j],delta=b[j]-a[j],
                       lo=lo[j],hi=hi[j],item_lo=l[j],item_hi=h[j],product_draws=len(x),item_draws=len(u),
                       up=int((change[:,j]>0).sum()) if binary else None,
                       down=int((change[:,j]<0).sum()) if binary else None)


def summarize(panels,arms,draws,seed):
    check(set(arms)==set(ARMS) and set(panels)==set(k1.DEVS),"incomplete K6 matrix")
    tables=dict(counts=[],primary=[],effects=[],endpoints=[])
    for panel,rows in {**panels,"pooled":sum(panels.values(),[])}.items():
        tables["endpoints"].extend(endpoint_rows(rows,arms,panel))
        counts={m:dict(panel=panel,arm=m,kq=64 if m=="A2_64" else 16,kr=16,invalid=0)
                for m in ARMS}
        data=[]
        for r in rows:
            item=[]
            for arm in ARMS:
                d=k1.metrics(r,arms[arm])
                if r["visibility"]=="visible":
                    d["joint_strict"]=d["loc_strict"] and d["type_strict"]
                counts[arm]["invalid"]+=sum(arms[arm][q["question_id"]]["pred"] not in q["letters"]
                                             for q in (r["questions"][f] for f in FIELDS))
                item.append(d)
            data.append(item)
        for subset in ("visible","normal","invisible"):
            ii=[i for i,r in enumerate(rows) if r["visibility"]==subset]
            products=[rows[i]["category"] for i in ii]
            groups=[rows[i]["group_id"] for i in ii]
            check(len(set(groups))==len(ii),"repeated workpiece")
            meta=dict(panel=panel,subset=subset,n=len(ii),products=len(set(products)))
            names=["vis_alarm","type_alarm","loc_alarm","singles","vis_score"]
            if subset=="visible":
                names+=["type_hit","loc_hit","type_strict","loc_strict","joint_strict",
                        "type_margin","loc_margin","binding_hit"]
            x=np.asarray([[[m[k] for m in data[i]] for k in names] for i in ii],float)
            for j,arm in enumerate(ARMS):
                counts[arm]["n_"+subset]=len(ii)
                for k,s in zip(names,x[:,:,j].T,strict=True):
                    counts[arm][subset+"_"+k]=s.mean() if k.endswith(("_margin","_score")) else int(s.sum())
            def boot(labels):
                z=k1.bootstrap(x.reshape(len(ii),-1),labels,draws,seed)
                check(z is not None,"insufficient clusters")
                return z.reshape(draws,len(names),len(ARMS))
            tables["effects"].extend(estimates(x.mean(0),boot(products),boot(groups),names,meta,x))
        for neg in ("both","normal","invisible"):
            ii=[i for i,r in enumerate(rows) if neg=="both" or r["visibility"] in ("visible",neg)]
            scores=np.array([[m["vis_score"] for m in data[i]] for i in ii])
            pos=[rows[i]["visibility"]=="visible" for i in ii]
            prod=[rows[i]["category"] for i in ii]
            pt,rep=k1.auc_replicates(scores,pos,prod,draws,seed)
            _,obj=k1.auc_replicates(scores,pos,[rows[i]["group_id"] for i in ii],draws,seed)
            check(rep is not None and obj is not None and len(rep) and len(obj),"empty AUROC draws")
            meta=dict(panel=panel,subset="visible_vs_"+neg,n=len(ii),products=len(set(prod)))
            tables["effects"].extend(estimates(pt[None,:],rep[:,None,:],obj[:,None,:],["AUROC"],meta))
            for arm,value in zip(ARMS,pt,strict=True):
                counts[arm]["auc_"+neg]=value
        tables["counts"].extend(counts.values())
    tables["primary"]=[r for r in tables["effects"] if r["subset"]=="visible" and r["effect"] in PRIMARY
                       and r["metric"] in ("loc_hit","joint_strict")]
    return tables


def drift(tables):
    out={}
    for name in ("replay","mask"):
        cells=[v for v in tables["endpoints"] if v["panel"]=="pooled" and v["boundary"]==name]
        out[name]=dict(questions=sum(x["n"] for x in cells),changed=sum(x["first_changed"] for x in cells),
                       changed_scores=sum(x["nonzero"] for x in cells),max_abs=max(x["max_abs"] for x in cells))
    return out


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",nargs=10,required=True,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a=cli.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<=set(range(24,28))
          and a.out.parent.resolve()==(ROOT/"scores").resolve() and not a.out.exists() and not a.out.is_symlink()
          and a.bootstrap>0 and a.seed>=0,"CPU or output boundary")
    panels,arms,meta=collect(a.runs)
    tables=summarize(panels,arms,a.bootstrap,a.seed)
    modules=("core_context_audit","core_context","network_rank","key_access_audit","key_gain_audit",
             "key_depth_audit","selector_audit","swap_brief","field_order","control_score","score",
             "score_compare","score_io","reference_score","host","routes","routes_map_extract","routes_map",
             "mass","resolution","pixel_audit")
    meta.update(source={m:digest(EXP/"lt"/(m+".py")) for m in modules},
                command=[sys.executable,"-B","-m","lt.core_context_audit",*sys.argv[1:]],
                primary=PRIMARY,pairs=PAIRS,replay=REPLAY,drift=drift(tables),groups=384,bootstrap=a.bootstrap,
                panel=dict(groups=384,names=list(k1.DEVS)),seed=a.seed,plan=PLAN,version=cc.VERSION,
                arms=[dict(arm=m,kq=64 if m=="A2_64" else 16,kr=[16],greedy_conflicts=0) for m in ARMS])
    k1.save(a.out,tables,meta)
    print(a.out,digest(a.out/"summary.json"),meta["drift"],flush=True)


if __name__=="__main__":
    main()

