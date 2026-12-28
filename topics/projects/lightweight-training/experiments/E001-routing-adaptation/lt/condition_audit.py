"""A4 paired CPU audit. Separate route conditioning at deployment from its training trajectory."""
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

from . import route_conditioning as rc, specialization as spec
from . import key_access_audit as k1, mixed_exposure as mixed
from .control_score import digest, read, run_predictions, stable, load_panels
from .host import tensor_hash
from .score_io import FIELDS, NONE, check, load_manifest, unique_keys
from .swap_brief import EXP,receipt

ROOT=Path(os.environ["LT_ROOT"])
PLAN="97dc3eaf8c3aef0ad67a3439dc7a3c6bcd900872143a8e6c85cd57fa2dd9fc25"
CODE="34288f923c7c3f536bb0f4593bc87405994e14d08c3f12a9936bc633158bca27"
A3={16:"20261228T042331Z-gpu41-9cd1ebfd56f84d3fb3ee73c6071834cd",
    64:"20261228T042331Z-gpu41-fc3a75d850cf47a7962603bf4748bf1a"}
BASE="A3"
MODES=(BASE,"true","shuffle","shared")
ROUTES=("wide","div","pool")
JOBS={(f"A3-dev{k}-{k}-wideMix" if m==BASE else f"A4-dev-{k}-{m}"):(k,m)
      for k in A3 for m in MODES}
STEPS=(0,96,192,288,384)


def codes(rows,mode):
    """Reconstruct the hash permutation independently, without questions or labels."""
    ids=np.arange(len(rows))
    if mode=="true":
        return ids%3
    if mode=="shared":
        return ids*0
    check(mode=="shuffle" and len(rows)%3==0,"code policy")
    out=ids*0
    for j in range(3):
        keys=[sha256(("a4/42/"+r["view_id"]).encode()).hexdigest() for r in rows[j::3]]
        rank=np.argsort(np.argsort(keys,kind="stable"),kind="stable")
        out[j::3]=(rank+j)%3
    return out


def decoding(mode):
    if mode==BASE:
        return {name:(name,None) for name in spec.ROUTES}
    check(mode in MODES,"unknown model")
    arms={}
    for j,r in enumerate(ROUTES):
        options={"true":0,"off":-1} if mode=="shared" else {
            "true":j,"plus":(j+1)%3,"minus":(j+2)%3,"off":-1}
        for tag,code in options.items():
            arms[r+"__"+tag]=(r,code)
    arms.update(global__off=("global",-1),global__wide=("global",0))
    return arms


@lru_cache(None)
def code_hash(k,code):
    check(type(code) is int and code in (-1,0,1,2),"invalid marker")
    x=torch.zeros(3,dtype=torch.float32)
    if code>=0:
        x=torch.tensor([(3*(i==code)-1)/math.sqrt(6) for i in range(3)],dtype=torch.float32)
    return tensor_hash(x.expand(k,-1))


def strip(slot,route,k,code):
    if code is None:
        spec.slot(slot,route,k)
        return slot
    q=dict(slot,meta=dict(slot["meta"]))
    check(q["meta"].pop("route_code")==code and q.pop("extra_sha256")==code_hash(k,code)
          and len(bytes.fromhex(q.pop("adapted_sha256")))==32,"marker or adapted vector")
    spec.slot(q,route,k)
    return q


def registration(d,action):
    check(d==ROOT/"runs"/d.name and not d.is_symlink(),"unexpected directory")
    record=read(EXP/"results/runs"/(d.name+".json"))
    check(record["run_id"]==d.name and record["artifact_uri"]==str(d) and record["status"]=="passed"
          and record["action"]==action and record["acceptance"]["complete"]
          and record["acceptance"]["rc"]==0,"unregistered or incomplete")
    return record


def grid(dirs):
    out={}
    for d in dirs:
        name=registration(d,"eval")["label"]
        check(name in JOBS and name not in out,"A3/A4 job label")
        out[name]=d
    check(out.keys()==JOBS.keys(),"need 6 A4 and 2 A3 deployment jobs")
    return out


def proposal(c,src,mode):
    if c["action"]=="train":
        choices=[src/"configs"/("a3.json" if mode==BASE else "a4.json")]
    elif mode==BASE:
        choices=[src/"configs"/f"a3-dev{c['k']}.json"]
    else:
        choices=list((src/"configs").glob("a4-dev*.json"))
    found=[]
    for f in choices:
        policy=read(f)
        for job in policy["jobs"]:
            if job["label"]==c["label"]:
                found.append((f,{**policy["common"],**job}))
    check(len(found)==1,"ambiguous plan")
    f,job=found[0]
    h=digest(f)
    key="configs/"+f.name
    parents=list(job.get("parents",[]))
    if "init" in job and Path(job["init"]).parent.name not in parents:
        parents.append(Path(job["init"]).parent.name)
    check(h==read(src/"sha256.json")[key]==digest(EXP/key) and c["parents"]==parents
          and all(c[k]==v for k,v in job.items() if k!="parents"),"resolved plan")
    if c["action"]=="train":
        check(h==(spec.PLANS["a3"] if mode==BASE else PLAN),"training plan drift")
    return dict(file=key,sha256=h)


def verified(d,action,label,k,mode,locks):
    card=registration(d,action)
    c,ledger,proof=receipt(d,action)
    src=Path(c["source_dir"])
    check(c["label"]==label==card["label"] and c["action"]==action and c["k"]==k
          and c["parents"]==card["parent_run_ids"] and c["panels"]==card["split"]
          and str(src)==card["snapshot_uri"] and c["source_hash"]==card["working_tree_hash"]
          and proof["config"]==read(d/"request.json")["config_sha256"],"snapshot or parent")
    manifest=read(src/"sha256.json")
    for file,h in manifest.items():
        if file.startswith("lt/") and file.endswith(".py"):
            check(digest(src/file)==h,"source drift "+file)
    for file in ("config.json","request.json","exit.json","result.json"):
        check(ledger[file]["sha256"]==digest(d/file),"artifact drift "+file)
    if mode==BASE:
        check("conditioning" not in c and "code_policy" not in c,"A3 control changed")
    else:
        check(c["code_policy"]==mode and c["conditioning"]=="route-film-v1"
              and manifest["lt/route_conditioning.py"]==CODE,"condition protocol")
        rc.validate(c)
        stable(locks,("a4",action),manifest["lt/learn.py"],"mixed learning code")
    spec.shared({k:v for k,v in c.items() if k not in ("code_policy","conditioning")},locks)
    res=read(d/"result.json")
    n=3072 if action=="train" else 384
    check(res["complete"] and res["items"]==n and res["cache_hits"]==n*2 and res["cache_writes"]==0
          and not {"resume","auxiliary","mass_base","train_mass","contrast","feature","control","menu",
                   "budgets","pool","bridge","scan_order","math_lm","key_share","key_depth"}&set(c),
          "wrong inputs or extra control")
    proof.update(plan=proposal(c,src,mode),source=c["source_hash"],result=ledger["result.json"]["sha256"])
    return c,ledger,proof,res,card["acceptance"]


def weight_hash(w):
    h=sha256()
    for name,x in w.items():
        check(x.dtype==torch.float32 and torch.isfinite(x).all(),"invalid parameters")
        h.update(name.encode())
        h.update(bytes.fromhex(tensor_hash(x)))
    return h.hexdigest()


def checkpoint(obj,k,mode,step,stream):
    w=obj["weights"]
    arch=f"route-film-v1-{mode}-{k}"
    check(obj["arch"]==arch and obj["stream"]==stream and obj["step"]==step
          and list(w)==["table","down.weight","down.bias","up.weight","up.bias"]
          and [tuple(v.shape) for v in w.values()]==[(3,1024),(512,3584),(512,),(3584,512),(3584,)],
          "model architecture or stream")
    base=weight_hash({key:v for key,v in w.items() if key!="table"})
    h=weight_hash(w)
    check((step!=0 or base==spec.INITIAL) and bool(w["table"].count_nonzero())==bool(step),"initialization")
    group,=obj["opt"]["param_groups"]
    st=obj["opt"]["state"]
    check(group["lr"]==.0001 and group["weight_decay"]==0 and group["params"]==list(range(5))
          and set(st)==(set(range(5)) if step else set()) and obj["scheduler"]["last_epoch"]==step
          and all(float(e["step"])==step and e["exp_avg"].shape==list(w.values())[i].shape
                  and torch.isfinite(e["exp_avg"]).all() and torch.isfinite(e["exp_avg_sq"]).all()
                  for i,e in st.items()),"optimizer")
    # Responses on the three code directions. The common component of the table is unidentifiable.
    markers=(3*torch.eye(3,dtype=torch.float64)-1)/math.sqrt(6)
    scale,shift=(markers@w["table"].double()).chunk(2,dim=1)
    check(not step or (scale.abs().max()+shift.abs().max())>0,"ineffective modulation")
    return dict(weights=h,base=base,table=tensor_hash(w["table"]),
                scale_rms=scale.square().mean(1).sqrt().tolist(),
                shift_rms=shift.square().mean(1).sqrt().tolist())


def base_training(d,k,rows,tok,locks):
    check(d.name==A3[k],"wrong A3-wideMix")
    _,_,proof,_,_=verified(d,"train",f"A3-{k}-wideMix",k,BASE,locks)
    card=spec.train_run(d,k,"wideMix",rows,tok,spec.jobs(),locks)
    card["plan"]=proof["plan"]
    with gzip.open(d/"inputs.jsonl.gz") as stream:
        items=[json.loads(line,object_pairs_hook=unique_keys) for line in stream]
    return card,np.asarray([x["ce"] for x in items]),[mixed.signature(x) for x in items]


def training(d,k,mode,rows,baseline,signatures,locks):
    label=f"A4-{k}-{mode}"
    c,ledger,proof,res,accepted=verified(d,"train",label,k,mode,locks)
    check(c["parents"]==[A3[k]] and c["save_steps"]==list(STEPS[1:]) and c["routes"]==list(ROUTES)
          and res["arch"]==f"route-film-v1-{mode}-{k}" and res["trainable"]==3677184
          and res["initial_step"]==res["teacher_calls"]==0 and res["total_steps"]==res["step"]==384
          and res["training_routes"]==dict.fromkeys(ROUTES,1024),"training protocol")
    files=("inputs.jsonl.gz","updates.jsonl","stream.json",*(f"step-{i:05d}.pt" for i in STEPS))
    hashes={f:digest(d/f) for f in files}
    check(all(ledger[f]["sha256"]==h for f,h in hashes.items())
          and hashes["stream.json"]==accepted["stream"]==res["stream"],"training evidence")
    states={}
    for step in STEPS:
        s=torch.load(d/f"step-{step:05d}.pt",map_location="cpu",weights_only=False)
        states[step]=checkpoint(s,k,mode,step,res["stream"])
        del s
    stable(locks,"start",states[0]["weights"],"initial state")
    check(states[384]["weights"]==accepted["model_hash"]==res["model_hash"]
          and len({v["weights"] for v in states.values()})==len(STEPS),"update endpoint")
    assign=codes(rows,mode)
    counts=np.bincount(np.arange(len(rows))%3*3+assign,minlength=9).reshape(3,3)
    if mode=="shuffle":
        check(sorted(counts.flatten())==[341]*6+[342]*3 and np.all(counts.sum(0)==1024),"shuffle balance")
    code_hashes=sha256(assign.astype("i1").tobytes()).hexdigest()
    stable(locks,("codes",mode),code_hashes,"assignment across budgets")
    losses=[]
    with gzip.open(d/"inputs.jsonl.gz") as f:
        for i,(item,line,r) in enumerate(zip(read(d/"stream.json"),f,rows,strict=True)):
            x=json.loads(line,object_pairs_hook=unique_keys)
            code=int(assign[i])
            check(x.pop("training_code")==code and item.pop("training_code")==code
                  and set(item)=={"i","epoch","view_id","route","k","supports","qids"}
                  and all(x[z]==v for z,v in item.items()) and x["route"]==ROUTES[i%3]
                  and x["view_id"]==r["view_id"],"route assignment")
            q=x["slots"][-1]
            x["slots"][-1]=strip(q,x["route"],k,code)
            check(mixed.signature(x)==signatures[i],"A3 and A4 layouts or inputs differ")
            if i<8:
                check(q["adapted_sha256"]==q["feature_sha256"],"initial projection")
            losses.append(x["ce"])
    ce=np.asarray(losses)
    check(ce.shape==baseline.shape==(3072,3) and np.all(ce>=0) and np.isfinite(ce).all()
          and np.array_equal(ce[:8],baseline[:8]),"bad CE or initial drift")
    updates=[json.loads(line,object_pairs_hook=unique_keys) for line in (d/"updates.jsonl").read_bytes().splitlines()]
    check(len(updates)==384 and all(u["step"]==i+1 and u["lr"]==.0001 and u["grad"]>0
          and (u["code_grad"]==0 if i==0 else u["code_grad"]>0)
          and all(math.isfinite(u[f]) for f in ("ce","grad","up","down","code_grad")) for i,u in enumerate(updates))
          and np.allclose(ce.reshape(384,8,3).mean((1,2)),[u["ce"] for u in updates],rtol=0,atol=1e-6)
          and abs(ce.mean()-res["mean_ce"])<1e-6,"optimizer or training log")
    return dict(**proof,hashes=hashes,states=states,counts=counts.tolist(),allocation=code_hashes,
                trainable=3677184,weights=res["model_hash"],mean_ce=res["mean_ce"],
                code_grad_median=float(np.median([u["code_grad"] for u in updates]))),ce

def deployment(c,res,k,m,parent):
    name=f"a3d{k}_{k}_widemix" if m==BASE else f"a4_{k}_{m}"
    init=Path(c["init"])
    check(c["adapter"]==name and c["fields"]==list(FIELDS) and c["micro_eval"]==4
          and c["panels"]==list(k1.DEVS) and c["routes"]==list(decoding(m))
          and list(c["manifests"])==[str(ROOT/"manifests"/(n+".jsonl")) for n in k1.DEVS]
          and init==ROOT/"runs"/parent["run"]/"step-00384.pt" and parent["run"] in c["parents"]
          and c["init_sha256"]==parent["hashes"][init.name] and res["weights"]==parent["weights"],
          "deployment order, endpoint or adapter")


def outcome(r,pred):
    a=spec.observation(r,pred)
    for field in FIELDS[:3]:
        q=r["questions"][field]
        p=pred[q["question_id"]]
        neg="No" if field=="vis" else NONE
        probs=np.asarray(p["logits"],float)
        probs=np.exp(probs-probs.max())
        a[field+"_mass"]=1.-probs[p["option_order"].index(neg)]/probs.sum()
        a[field+"_invalid"]=p["pred"] not in q["letters"]
    if r["visibility"]=="visible":
        a.update(complete=a["type_alarm"] and a["loc_alarm"],
                 type_loc_ce=0.0)
        for field in ("type","loc"):
            q=r["questions"][field]
            p=pred[q["question_id"]]
            x=[v for label,v in zip(p["option_order"],p["logits"],strict=True) if label!=NONE]
            a["type_loc_ce"]+=(np.logaddexp.reduce(x)-p["logits"][q["target"]])/2
    return a


def evaluation(path,k,m,job,panels,tok,locks,files):
    c,ledger,proof,res,accepted=job
    run=run_predictions(path,panels,1,set(),{},{},files)
    check(run["batches"]==[4] and res["weights"]==accepted["weights"] and
          all(ledger[key]["sha256"]==h for key,h in run["hashes"].items()),"prediction receipt")
    stable(locks,"template",run["protocol"]["template_sha256"],"text template")
    actual=decoding(m)
    observations={n:[] for n in actual}
    correct=defaultdict(Counter)
    changes=Counter()
    with gzip.open(path/"layouts.jsonl.gz") as layouts,(path/"pred.jsonl").open("rb") as stream:
        for row in sum(panels.values(),[]):
            adapted={}
            v=row["view_id"]
            for name,(route,code) in actual.items():
                t=json.loads(next(layouts),object_pairs_hook=unique_keys)
                check(set(t)=={"id","route","view_id","slots","positions"} and t["route"]==name
                      and t["view_id"]==v,"unknown layout intervention")
                ref,q=t["slots"]
                spec.slot(ref,"pool",16)
                plain=strip(q,route,k,code)
                stable(locks,("support",row["support_view_ids"][0]),ref,"normal reference")
                stable(locks,("layout",k,v,route),(plain,t["positions"]),"base positions or features")
                if m!=BASE:
                    adapted[name]=q["adapted_sha256"]
                pred={}
                for f,pos in zip(FIELDS,t["positions"],strict=True):
                    qid=row["questions"][f]["question_id"]
                    p=json.loads(next(stream),object_pairs_hook=unique_keys)
                    check(p["field"]==f and p["question_id"]==qid and p["layout_id"]==t["id"]
                          and p["route"]==name and p["adapter"]==c["adapter"]
                          and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"],
                          "response order or first token")
                    if m==BASE:
                        expected=spec.fo.positions(spec.fo.tokens(tok,row["questions"][f]["prompt"],1),t["slots"],16)
                        check(expected==(pos,p["length"]),"A3 position or length")
                    stable(locks,("length",k,qid),p["length"],"question length")
                    correct[name][f]+=int(p["pred"]==row["questions"][f]["answer"])
                    pred[qid]=p
                observations[name].append(outcome(row,pred))
            for name,h in adapted.items():
                route,tag=name.split("__")
                if tag!="off":
                    changes[name]+=int(h!=adapted[route+"__off"])
                if tag in ("plus","minus"):
                    changes[name+"_vs_true"]+=int(h!=adapted[route+"__true"])
        check(not layouts.read() and not stream.read() and correct==res["correct"],"tail or count mismatch")
    arms={(route,BASE if m==BASE else m+"_"+name.split("__")[1]):observations[name]
          for name,(route,_) in actual.items()}
    return arms,dict(label=c["label"],proof=proof,changed=dict(changes),**run)


def train_stats(rows,base,ce,k,mode,draws,seed):
    """Matched pre-update CE and binary response probability. Same question and selected input."""
    for j,route in enumerate(ROUTES):
        ids=np.arange(j,len(rows),3)
        states=np.array([rows[i]["visibility"] for i in ids])
        products=[rows[i]["category"] for i in ids]
        x,y=base[ids],ce[ids]
        q=mixed.probabilities(np.stack([x,y]),states)[:,:,0]
        for subset in ("all","visible","normal","invisible"):
            use=np.ones(len(ids),bool) if subset=="all" else states==subset
            a,b=[np.column_stack((v,v.mean(1),p))[use] for v,p in ((x,q[0]),(y,q[1]))]
            z=spec.bootstrap(b-a,np.array(products)[use],draws,seed)
            low,high=np.percentile(z,[2.5,97.5],axis=0)
            for i,f in enumerate((*FIELDS[:3],"mean","p_yes")):
                yield dict(k=k,mode=mode,route=route,subset=subset,n=int(use.sum()),metric=f,
                           a3=a[:,i].mean(),a4=b[:,i].mean(),delta=(b-a)[:,i].mean(),lo=low[i],hi=high[i])


def collect(dirs,draws,seed):
    todo=grid(dirs)
    check(__debug__ and digest(EXP/"lt/route_conditioning.py")==CODE and digest(EXP/"configs/a4.json")==PLAN,
          "code or plan drift")
    files=[]
    panel=load_manifest(ROOT/"manifests"/(spec.PANEL+".jsonl"),FIELDS,files,1)[0]
    check(len(panel)==3072 and files[-1]["sha256"]==rc.SHA,"training cohort")
    panels=load_panels(ROOT/"manifests",k1.DEVS,1,files)
    rows=sum(panels.values(),[])
    groups=lambda part:{i for row in part for i in (row["group_id"],row["support_group_ids"][0])}
    check(len({r["group_id"] for r in rows})==384 and groups(panel).isdisjoint(groups(rows))
          and all(Counter(r["visibility"] for r in part)==dict(visible=96,normal=48,invisible=48)
                  for part in panels.values()),"overlap or distribution")
    token=digest(spec.fo.TOKENIZER)
    check(token==read(ROOT/"provenance/model.json")["files"][str(spec.fo.TOKENIZER)][0],"tokenizer")
    tok=Tokenizer.from_file(str(spec.fo.TOKENIZER))
    meta=dict(training=[],runs=[],files=files,tokenizer=token)
    locks,data,summary={},defaultdict(dict),[]
    for label,(k,m) in JOBS.items():
        d=todo[label]
        job=verified(d,"eval",label,k,m,locks)
        c,_,_,res,_=job
        init=Path(c["init"]).parent
        if m==BASE:
            parent,baseline,signatures=base_training(init,k,panel,tok,locks)
        else:
            parent,ce=training(init,k,m,panel,baseline,signatures,locks)
            summary.extend(train_stats(panel,baseline,ce,k,m,draws,seed))
        deployment(c,res,k,m,parent)
        arms,run=evaluation(d,k,m,job,panels,tok,locks,files)
        for (route,key),items in arms.items():
            check(key not in data[k,route] and len(items)==384,"duplicate arm")
            data[k,route][key]=items
        meta["runs"].append(run)
        meta["training"].append(parent)
        print(label,"verified",flush=True)
    check(len({p["weights"] for p in meta["training"]})==8,"duplicate trained models")
    return panels,data,summary,meta

def comparisons(route):
    """Left and right are equally weighted lists of per-arm metrics, never averaged logits."""
    on="wide" if route=="global" else "true"
    pairs={}
    for mode in MODES[1:]:
        pairs[mode+"_switch"]=([mode+"_off"],[mode+"_"+on])
        pairs[mode+"_trajectory"]=([BASE],[mode+"_off"])
        pairs[mode+"_total"]=([BASE],[mode+"_"+on])
    interactions={}
    for ctrl in ("shuffle","shared"):
        pairs["true_vs_"+ctrl]=([ctrl+"_"+on],["true_"+on])
        interactions["switch_vs_"+ctrl]=(ctrl+"_switch","true_switch")
    if route!="global":
        for ctrl in ("plus","minus"):
            pairs["true_vs_"+ctrl]=(["true_"+ctrl],["true_true"])
        for mode in ("true","shuffle"):
            pairs[mode+"_vs_wrong"]=([mode+"_plus",mode+"_minus"],[mode+"_true"])
        pairs["true_vs_shuffle_avg"]=(["shuffle_true","shuffle_plus","shuffle_minus"],["true_true"])
        interactions["match_vs_shuffle"]=("shuffle_vs_wrong","true_vs_wrong")
    return pairs,interactions


def contrast(table,route):
    pairs,interactions=comparisons(route)
    def mean(names):
        return sum(table[k] for k in names)/len(names)
    vals={key:(mean(a),mean(b)) for key,(a,b) in pairs.items()}
    gap={key:y-x for key,(x,y) in vals.items()}
    vals.update({key:(gap[a],gap[b]) for key,(a,b) in interactions.items()})
    return vals


def estimates(means,p,q,info,labels,names,item=None):
    def calc(a):
        return contrast(dict(zip(names,np.moveaxis(a,-1,0),strict=True)),info["route"])
    point,prod,obj=calc(means),calc(p),calc(q)
    moments=calc(item) if item is not None else {}
    for key,(x,y) in point.items():
        lo,hi=np.percentile(prod[key][1]-prod[key][0],[2.5,97.5],axis=0)
        a,b=np.percentile(obj[key][1]-obj[key][0],[2.5,97.5],axis=0)
        changes=moments[key][1]-moments[key][0] if moments else None
        for j,field in enumerate(labels):
            yield dict(**info,metric=field,effect=key,before=x[j],after=y[j],delta=y[j]-x[j],
                       lo=lo[j],hi=hi[j],item_lo=a[j],item_hi=b[j],product_draws=len(p),item_draws=len(q),
                       up=int((changes[:,j]>0).sum()) if moments else None,
                       down=int((changes[:,j]<0).sum()) if moments else None)


def flow(before,after):
    """For every gained or lost triple identify the attribute status of the failed side."""
    def category(s):
        if s["type_invalid"] or s["loc_invalid"]:
            return "invalid"
        if s["joint_actual"]:
            return "vis_only"
        return "concrete_wrong" if s["complete"] else "empty"
    changes=Counter()
    for x,y in zip(before,after,strict=True):
        if x["singles"]!=y["singles"]:
            key,z=("lost",y) if x["singles"] else ("gained",x)
            changes[key]+=1
            changes[key+"_"+category(z)]+=1
            changes[key+"_already_strict"]+=int(z["joint_strict"])
    return {k+s:changes[k+s] for k in ("gained","lost")
            for s in ("","_invalid","_vis_only","_empty","_concrete_wrong","_already_strict")}


def summaries(panels,data,draws,seed):
    check(set(data)=={(k,r) for k in A3 for r in spec.ROUTES} and list(panels)==list(k1.DEVS),"missing cells")
    rows=sum(panels.values(),[])
    tags=[n for n,part in panels.items() for _ in part]
    check(len({r["group_id"] for r in rows})==len(rows),"unpaired IDs")
    tables=dict(primary=[],switch=[],effects=[],counts=[],flows=[])
    for (k,route),by in data.items():
        expected={BASE if mode==BASE else mode+"_"+tag.split("__")[1]
                  for mode in MODES for tag,(r,_) in decoding(mode).items() if route==r}
        check(by.keys()==expected and all(len(v)==len(rows) for v in by.values()),"route x control grid")
        names=list(by)
        pairs,_=comparisons(route)
        for panel in (*k1.DEVS,"pooled"):
            base=[i for i,t in enumerate(tags) if t==panel or panel=="pooled"]
            def metadata(ids,subset):
                products=[rows[i]["category"] for i in ids]
                groups=[rows[i]["group_id"] for i in ids]
                info=dict(panel=panel,k=k,route=route,subset=subset,n=len(ids),products=len(set(products)))
                return info,products,groups
            counts={key:dict(panel=panel,k=k,route=route,arm=key) for key in by}
            for subset in ("visible","normal","invisible"):
                ids=[i for i in base if rows[i]["visibility"]==subset]
                info,products,groups=metadata(ids,subset)
                metrics=["singles","vis_alarm","type_alarm","loc_alarm","vis_score","type_score","loc_score",
                         "vis_mass","type_mass","loc_mass","vis_invalid","type_invalid","loc_invalid"]
                if subset=="visible":
                    metrics+=["joint_strict","type_strict","loc_strict","joint_actual","type_hit","loc_hit",
                              "binding_hit","complete","type_margin","loc_margin","type_loc_ce"]
                    for effect,(left,right) in pairs.items():
                        if len(left)==len(right)==1:
                            v=flow([by[left[0]][i] for i in ids],[by[right[0]][i] for i in ids])
                            tables["flows"].append(dict(**info,effect=effect,**v))
                x=np.array([[[by[key][i][f] for key in names] for f in metrics] for i in ids],float)
                for j,key in enumerate(names):
                    counts[key]["n_"+subset]=len(ids)
                    for metric,z in zip(metrics,x[:,:,j].T,strict=True):
                        counts[key][subset+"_"+metric]=(z.mean() if metric.endswith(("_ce","_mass","_margin","_score"))
                                                         else int(z.sum()))
                def reps(labels):
                    t=spec.bootstrap(x.reshape(len(ids),-1),labels,draws,seed)
                    check(t is not None,"too few clusters")
                    return t.reshape(draws,len(metrics),len(names))
                tables["effects"].extend(estimates(x.mean(0),reps(products),reps(groups),info,metrics,names,x))
            for neg in ("both","normal","invisible"):
                ids=[i for i in base if neg=="both" or rows[i]["visibility"] in ("visible",neg)]
                info,products,groups=metadata(ids,"visible_vs_"+neg)
                x=np.asarray([[by[key][i]["vis_score"] for key in names] for i in ids])
                pos=[rows[i]["visibility"]=="visible" for i in ids]
                mean,p=spec.auc_replicates(x,pos,products,draws,seed)
                _,q=spec.auc_replicates(x,pos,groups,draws,seed)
                check(p is not None and q is not None and len(p) and len(q),"empty AUROC")
                for key,value in zip(names,mean,strict=True):
                    counts[key]["auc_"+neg]=value
                tables["effects"].extend(estimates(mean[None,:],p[:,None,:],q[:,None,:],info,["AUROC"],names))
            tables["counts"].extend(counts.values())
    for v in tables["effects"]:
        if v["panel"]!="pooled" or v["k"]!=16 or v["route"] not in ("wide","pool"):
            continue
        if (v["subset"]=="visible" and v["metric"] in ("singles","joint_strict") or
            v["subset"] in ("normal","invisible") and v["metric"]=="vis_alarm"):
            if v["effect"] in ("true_total","true_vs_shared","true_vs_shuffle"):
                tables["primary"].append(v)
            if v["effect"] in ("true_trajectory","true_switch","true_vs_wrong","switch_vs_shared",
                               "switch_vs_shuffle","match_vs_shuffle"):
                tables["switch"].append(v)
    return tables


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,nargs=8,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--seed",type=int,default=20261228)
    a=p.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<=set(range(8,12))
          and a.out.parent.resolve()==(ROOT/"scores").resolve() and not a.out.exists() and not a.out.is_symlink()
          and a.bootstrap>0 and a.seed>=0,"CPU or output boundary")
    panels,data,train,meta=collect(a.runs,a.bootstrap,a.seed)
    tables=summaries(panels,data,a.bootstrap,a.seed)
    tables["training"]=train
    modules=("condition_audit","route_conditioning","mixed_exposure","specialization","key_access_audit",
             "exposure_audit","swap_brief","field_order","control_score","score","score_compare","score_io",
             "reference_score","pixel_audit","host")
    meta.update(command=[sys.executable,"-B","-m","lt.condition_audit",*sys.argv[1:]],
                source={m:digest(EXP/"lt"/(m+".py")) for m in modules},seed=a.seed,bootstrap=a.bootstrap,
                groups=384,panel=dict(groups=384,names=list(k1.DEVS)),plan=PLAN,initial=spec.INITIAL,
                comparisons={r:comparisons(r) for r in spec.ROUTES},
                arms=[dict(kq=k,kr=[16],route=r,arm=key,greedy_conflicts=0) for (k,r),by in data.items()
                      for key in by])
    k1.save(a.out,tables,meta)
    print(a.out,digest(a.out/"summary.json"),flush=True)


if __name__=="__main__":
    main()
