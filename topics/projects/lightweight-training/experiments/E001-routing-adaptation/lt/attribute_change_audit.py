"""J4 independent CPU audit. Accept complete sets of registered passed jobs only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch

from . import attribute_pairs, field_order as fo, swap_score as swap
from .control_score import LOCK as DEV_LOCK, digest, read, stable
from .evidence import Comparison
from .host import Adapter, slot_info, tensor_hash
from .key_access_audit import metrics, save
from .locks import REAL, REVISION, ROOT
from .network_rank import definitions, planned
from .routes import Routes, route
from .routes_map_extract import load as cache
from .score import bootstrap
from .score_io import FIELDS, NONE, check, load_manifest, unique_keys
from .swap_brief import EXP, receipt

OPERATOR = "374c026a8798e7f56c6a0e14328945fe1bf5774f8d581ba02354d87d858d37c4"
TRAIN = "68c4d7aae3739e836cd4880eca5b788d4e64799f5b84fcacd06cc21da5acc45c"
A2 = "d53e7877a51ce3116d6dcaab6c411813f9c10b0649734aa8e9e85f9f8c200ab3"
PLANS = dict(map="b468e54132f3965de315dd113ae5c7c741dc3b0efea229c0c2cac7e4fa0a17af",
             peak="449466d5b63aa8d4d6323742f8cb7bfc36f22b9bc686c88da2d2609aa55ccec4")
FEATURE = dict(map="map",peak="ctx_peak")
TERMS = ("raw_point","raw_change","point","change","keep")
ACTIVE = {"task":(),**{k:(k,) for k in TERMS},"point_keep":("point","keep"),"change_keep":("change","keep")}
ARMS = tuple((f,m) for f in FEATURE for m in ACTIVE)
DEVS = ("dev1","dev2")
PANEL = ROOT/"manifests"
PAIRS = (("change","point"),("change_keep","change"),("point_keep","point"),("keep","task"),
         ("raw_change","raw_point"),("change","raw_change"),("point","raw_point"),
         ("change_keep","point_keep"),("raw_change","task"),("raw_point","task"),
         ("point","task"),("change","task"),("change_keep","task"),("point_keep","task"))


def registered(d,action):
    check(d==ROOT/"runs"/d.name and not d.is_symlink(),"run path")
    card = read(EXP/"results/runs"/(d.name+".json"))
    check(card["status"]=="passed" and card["action"]==action and card["artifact_uri"]==str(d)
          and card["acceptance"]["complete"] and card["acceptance"]["rc"]==0
          and card["hardware"]["host"]=="gpu41","registration")
    return card


def jobs(paths,train):
    expected = {f"J4-{prefix}{f}-{m}":(prefix.rstrip("-"),f,m)
                for prefix in (("",) if train else ("dev-","swap-")) for f,m in ARMS}
    out = {}
    for d in paths:
        label = registered(d,"train" if train else "eval")["label"]
        check(label in expected and expected[label] not in out,"unexpected or duplicate run")
        out[expected[label]] = d
    check(len(out)==len(expected),"job coverage")
    return out


def original():
    d = ROOT/"runs"/attribute_pairs.A2
    check(registered(d,"train")["label"]=="A2-original","origin")
    c,ledger,proof = receipt(d,"train")
    name = "step-00192.pt"
    check(digest(d/name)==ledger[name]["sha256"]==A2 and c["arch"]=="m512","A2 checkpoint")
    state = torch.load(d/name,map_location="cpu",weights_only=False)
    check(state["step"]==192 and state["arch"]=="m512" and state["stream"]==attribute_pairs.STREAM,"A2 state")
    return state["weights"],dict(**proof,checkpoint=A2,weights=weights(state["weights"]))


def evidence(d,phase,f,m,locks):
    action = "eval" if phase else "train"
    card = registered(d,action)
    c,ledger,ev = receipt(d,action)
    label = "J4-"+(phase+"-" if phase else "")+f+"-"+m
    src = Path(c["source_dir"])
    check(ev["label"]==c["label"]==label and c["parents"]==card["parent_run_ids"] and
          c["panels"]==card["split"] and c["action"]==action and card["snapshot_uri"]==str(src)
          and digest(src/"sha256.json")==card["working_tree_hash"]==c["source_hash"]
          and read(d/"request.json")["config_sha256"]==ev["config"],"job identity")
    source = read(src/"sha256.json")
    for key,h in source.items():
        if key.startswith("lt/") and key.endswith(".py"):
            check(digest(src/key)==h,"snapshot "+key)
    for name in ("host","evidence","context_type","routes","routes_map","objectives","attribute_pairs"):
        key = "lt/"+name+".py"
        check(source[key]==digest(EXP/key),"operator "+key)
    stable(locks,"impl",definitions(c,True),"model implementation")
    files = ["result.json","request.json","config.json","exit.json"]
    if not phase:
        files += ["stream.json","change.json","inputs.jsonl.gz","updates.jsonl"]
        files += [f"step-{i:05d}.pt" for i in (0,24,48)]
    hashes = {name:digest(d/name) for name in files}
    check(all(ledger[k]["sha256"]==v for k,v in hashes.items()),"run evidence")
    r = read(d/"result.json")
    host = dict(arch="m512",feature=FEATURE[f],side=448,seed=42,k=64,ref_k=[16],slots=[0],
                taps=[16],start=0,stop=None,stride=1,deterministic=True,require_cache=True,
                routes=["wide"],model_revision=REVISION,dataset_revision=REAL,attention="sdpa",
                precision="BF16 host / FP32 adapter",env_hash=digest(ROOT/"provenance/pip.freeze"))
    allowed = set(host)|{"label","action","fields","panels","manifests","parents","init","init_sha256",
                         "soft_limit","source_dir","source_hash","commit","timeout_seconds"}
    check(all(c[k]==v for k,v in host.items()) and r["complete"] and not r["cache_writes"]
          and c["env_hash"]==card["environment"],"host protocol")
    if phase:
        names,fields,n,b = (DEVS,FIELDS,384,4) if phase=="dev" else (swap.PANELS,swap.FIELDS,1162,1)
        check(set(c)<=allowed|{"adapter","micro_eval"} and c["adapter"]==f"j4_{f}_{m}"
              and c.get("micro_eval",4)==b and c["fields"]==list(fields) and c["panels"]==list(names)
              and c["manifests"]=={str(PANEL/(k+".jsonl")):(DEV_LOCK|swap.LOCK)[k] for k in names}
              and r["items"]==n and r["cache_hits"]==n*2
              and r["weights"]==card["acceptance"]["weights"],"deployment")
    else:
        check(set(c)<=allowed|{"attribute_change","lr","objects_per_step","save_steps","objective"}
              and planned(EXP,"j4-train-"+f,c)==PLANS[f] and c["objective"]==m
              and c["manifests"]=={str(PANEL/attribute_pairs.NAME):TRAIN} and c["init_sha256"]==A2
              and source["lt/attribute_change.py"]==OPERATOR,"training plan")
        check(r["stream"]==hashes["change.json"]==card["acceptance"]["stream"]
              and r["model_hash"]==card["acceptance"]["model_hash"],"training receipts")
    return c,r,dict(**ev,hashes=hashes,source=c["source_hash"])


def weights(w):
    h = sha256()
    for k,v in w.items():
        check(v.dtype==torch.float32 and torch.isfinite(v).all(),"checkpoint values")
        h.update(k.encode())
        h.update(bytes.fromhex(tensor_hash(v)))
    return h.hexdigest()


def initial(f,base):
    # The worker seeds after loading the host, before constructing the base Adapter.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = Adapter("m512")
        model.load_state_dict(base)
        return Comparison(model,FEATURE[f])


def state_proof(state,model,step,sid):
    w = state["weights"]
    expected = model.state_dict()
    active = {k:p for k,p in model.named_parameters() if p.requires_grad}
    check(state["arch"]==model.name and state["step"]==step and state["stream"]==sid
          and list(w)==list(expected) and all(v.shape==expected[k].shape for k,v in w.items()),"checkpoint")
    changed = {k for k,v in w.items() if not torch.equal(v,expected[k])}
    check(changed==(set(active) if step else set()),"initialization or update scope")
    opt = state["opt"]
    g, = opt["param_groups"]
    check(g["params"]==list(range(len(active))) and g["lr"]==.001 and g["weight_decay"]==0
          and g["betas"]==(.9,.999) and g["eps"]==1e-8 and state["scheduler"]["last_epoch"]==step
          and set(opt["state"])==(set(g["params"]) if step else set()),"AdamW schedule")
    for j,v in opt["state"].items():
        check(float(v["step"])==step and all(v[k].shape==list(active.values())[j].shape
              and torch.isfinite(v[k]).all() for k in ("exp_avg","exp_avg_sq")),"AdamW moments")
    return weights(w)


def manifest(files):
    rows,qs,info = load_manifest(PANEL/attribute_pairs.NAME,swap.FIELDS,files)
    check(files[-1]["sha256"]==TRAIN and info["groups"]==384 and len(qs)==1152,"training manifest")
    attribute_pairs.grouped_quartets(rows)
    return rows


def request(i,row):
    q = [row["questions"][f] for f in swap.FIELDS]
    return dict(i=i,epoch=0,view_id=row["view_id"],route="wide",k=64,supports=row["support_view_ids"][:1],
                qids=[x["question_id"] for x in q],parents=[x["parent_question_id"] for x in q],
                **{k:row[k] for k in ("quartet_kind","quartet_id","pair_kind","pair_id","pair_side","pair_batch")})


def layout(row,slots,f,locks,arm=None):
    ref,q = slots
    vid = row["view_id"]
    idx,meta = q["idx"],q["meta"]
    scores = meta["selected_wide"]
    check(idx==sorted(set(idx)) and len(idx)==len(scores)==64 and 0<=min(idx)<=max(idx)<256
          and np.isfinite(scores).all() and q["sources"]==[[i] for i in idx]
          and meta==dict(name="wide",hw=[16,16],k=64,selected_wide=scores,evidence=FEATURE[f],control="aligned")
          and set(q)=={"idx","sources","meta","feature_sha256","adapted_sha256","extra_sha256"}
          and all(len(bytes.fromhex(q[key]))==32 for key in ("adapted_sha256","extra_sha256","feature_sha256")),
          "wide input")
    stable(locks,("reference",row["support_view_ids"][0]),ref,"support pool")
    stable(locks,("raw",vid),(idx,scores,q["feature_sha256"]),"raw input")
    stable(locks,("aux",f,vid),q["extra_sha256"],"additional features")
    if arm is not None:
        stable(locks,("output",arm,vid),q["adapted_sha256"],"deployment projection")


def replay(rows,locks):
    refs = lru_cache(maxsize=48)(cache)
    log = sha256()
    drift = []
    max_error = 0.
    for row in rows:
        vid,sid = row["view_id"],row["support_view_ids"][0]
        query,key,h = cache(vid,row["image_sha256"])
        ref,rkey,rh = refs(sid,row["support_sha256s"][0])
        log.update(json.dumps([key,h,rkey,rh]).encode())
        idx,scores,original_hash = locks["raw",vid]
        wide = np.array(Routes(query,[ref]).wide)
        expected = sorted(np.argsort(-wide,kind="stable")[:64])
        if idx!=expected:
            drift.append(float(max(np.delete(wide,idx))-min(wide[idx])))
        max_error = max(max_error,float(np.max(np.abs(wide[idx]-scores))))
        check(max_error<=1e-5 and (not drift or drift[-1]<=1e-5)
              and slot_info([route("pool",ref,[],16)])[0]==locks["reference",sid]
              and tensor_hash(query["z"][idx])==original_hash,"cache or wide drift")
    refs.cache_clear()
    return dict(views=len(rows),receipt=log.hexdigest(),rank_drift=len(drift),max_inversion=max(drift,default=0),
                max_score_drift=max_error)


def close(x,y,name):
    check(np.isfinite(x).all() and np.shape(x)==np.shape(y)
          and np.allclose(x,y,rtol=1e-6,atol=2e-6),name)


def ce(x,t):
    return np.logaddexp.reduce(np.asarray(x,float)-x[t])


def task(row,item):
    values = []
    for name,x in zip(swap.FIELDS,item["logits"],strict=True):
        q = row["questions"][name]
        check(len(x)==len(q["letters"]) and np.isfinite(x).all(),"full training menu")
        values.append(ce(x,q["target"]))
    close(item["ce"],values,"per-question CE")
    return values


def normalize(z):
    a = np.asarray(z,float)
    a = a-a.mean(axis=-1,keepdims=True)
    rms = np.sqrt((a*a).mean(axis=(-1,-2)))
    return a,a/np.maximum(rms,.25)[...,None,None],rms


def independent(z,t,stable_z):
    a,u,r = normalize(z)
    _,s,y = normalize(stable_z)
    def losses(x):
        v = (x[0]-x[1])/2
        return (ce(x[0],t[0])+ce(x[1],t[1]))/2,(ce(v,t[0])+ce(-v,t[1]))/2
    values = (*losses(a),*losses(u),np.mean((s[0]-s[1])**2)/4)
    return dict(zip(TERMS,values,strict=True)),r,y


def pair(rows,items):
    stats = items[0]["pair"]
    field,other = ("type","loc") if rows[0]["pair_kind"]=="T" else ("loc","type")
    def unpack(f):
        qs = [r["questions"][f] for r in rows]
        check(qs[0]["prompt"]==qs[1]["prompt"] and qs[0]["option_ids"]==qs[1]["option_ids"],"shared prompt")
        ids = [i for i,l in enumerate(qs[0]["letters"]) if qs[0]["option_ids"][l]!=NONE]
        scores = np.array([it["logits"][swap.FIELDS.index(f)] for it in items])[:,ids]
        return scores,[ids.index(q["target"]) for q in qs]
    z,t = unpack(field)
    w,b = unpack(other)
    check(t[0]!=t[1] and b[0]==b[1] and stats["field"]==field and stats["truth"]==t
          and stats["unchanged"]==b and stats["changed"]==z.tolist() and stats["stable"]==w.tolist(),
          "concrete scores or targets")
    values,r,s = independent(z,t,w)
    close([stats["r"],stats["s"]],[r,s],"pair RMS")
    for k in TERMS:
        close(stats["values"][k],values[k],"pair "+k)
    return values,r,s


def calibration(change):
    probes = change["probe"]
    check(change["floor"]==.25 and change["beta"]==.15 and len(probes)==3,"gradient probes")
    for i,p in enumerate(probes):
        check(p["batch"]==i and set(p["norms"])=={"task",*TERMS} and set(p["cos"])==set(TERMS)
              and p["gradient_sha256"].keys()==p["norms"].keys()
              and all(len(bytes.fromhex(v))==32 for v in p["gradient_sha256"].values())
              and all(0<v<np.inf for v in p["norms"].values())
              and all(abs(v)<=1.00001 for v in p["cos"].values())
              and 0<=p["ce"]<np.inf and all(0<=p["penalties"][k]<np.inf for k in TERMS),"probe values")
    med = {k:sorted(p["norms"][k] for p in probes)[1] for k in ("task",*TERMS)}
    w = {k:min(1.,.15*med["task"]/(med[k]+1e-8)) for k in TERMS}
    check(change["weights"]==w and change["calibration"]=={
        k:dict(grad_medians={"task":med["task"],k:med[k]},beta=.15,all_weights={k:w[k]}) for k in TERMS},
        "gradient calibration")
    return w


def batch(rows,items,step,update,f,m,w):
    check(len(rows)==len(items)==8 and all((it["pair"] is None)==(j%4!=0) for j,it in enumerate(items)),
          "pair placement")
    cost = np.mean([task(r,it) for r,it in zip(rows,items,strict=True)])
    aux = {k:0. for k in TERMS}
    scales = {}
    for j in (0,4):
        values,r,s = pair(rows[j:j+2],items[j:j+2])
        kind = rows[j]["pair_kind"]
        scales[kind+"_r"],scales[kind+"_s"] = r,s
        for k in TERMS:
            aux[k]+=values[k]/2
    total = cost+sum(w[k]*aux[k] for k in ACTIVE[m])
    close(update["ce"],cost,"batch CE")
    for k in TERMS:
        close(update["auxiliary"][k],aux[k],"batch "+k)
    close(update["objective"],total,"batch objective")
    check(update["step"]==step+1 and update["lr"]==.001 and 0<update["grad"]<np.inf,"step")
    for suffix in ("","content_") if f=="peak" else ("",):
        check(0<update[suffix+"up"]<=update["grad"]*1.00001 and
              0<=update[suffix+"down"]<=update["grad"]*1.00001 and
              (update[suffix+"down"]==0)==(step==0),"projection gradients")
    return dict(feature=f,mode=m,step=step+1,ce=cost,objective=total,**aux,**scales)


def training(d,f,m,rows,tok,base,locks):
    c,res,ev = evidence(d,"",f,m,locks)
    model = initial(f,base)
    sid = res["stream"]
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    change = read(d/"change.json")
    check(res["step"]==res["total_steps"]==48 and res["initial_step"]==res["teacher_calls"]==0
          and res["training_routes"]=={"wide":384} and res["items"]==384 and res["probe_items"]==24
          and res["cache_hits"]==816 and res["arch"]==model.name and res["change"]==change["mode"]==m
          and change["trainable"]==res["trainable"]==n==(463488 if f=="map" else 774848)
          and change["base"]==res["base"]==weights(base) and change["active"]==list(ACTIVE[m])
          and change["version"]=="attribute-change-v1" and change["manifest"]==TRAIN
          and change["source"]==OPERATOR
          and change["stream"]==ev["hashes"]["stream.json"],"training evidence")
    stable(locks,"stream",change["stream"],"same input stream")
    stable(locks,("probes",f),change["probe"],"same calibration inputs and gradients")
    w = calibration(change)
    models = {}
    for step in (0,24,48):
        obj = torch.load(d/f"step-{step:05d}.pt",map_location="cpu",weights_only=False)
        models[step] = state_proof(obj,model,step,sid)
        del obj
    check(models[0]==res["initial"]==change["init"] and models[48]==res["model_hash"]
          and w==res["weights"] and len(set(models.values()))==3,"checkpoint trajectory")
    stream = read(d/"stream.json")
    with gzip.open(d/"inputs.jsonl.gz") as file:
        items = [json.loads(line,object_pairs_hook=unique_keys) for line in file]
    for i,(row,it,req) in enumerate(zip(rows,items,stream,strict=True)):
        check(req==request(i,row) and all(it[k]==v for k,v in req.items()) and it["step"]==i//8,
              "training exposure")
        layout(row,it["slots"],f,locks)
        pos = [fo.positions(fo.tokens(tok,row["questions"][field]["prompt"],1),it["slots"],16)
               for field in swap.FIELDS]
        check(pos==list(zip(it["positions"],it["lengths"],strict=True)),"position hashes")
        if i<8:
            stable(locks,("first",i),(it["slots"][1]["adapted_sha256"],it["logits"]),"zero initial residual")
    updates = [json.loads(line,object_pairs_hook=unique_keys) for line in (d/"updates.jsonl").read_bytes().splitlines()]
    check(len(updates)==48,"batch count")
    logs = [batch(rows[i*8:i*8+8],items[i*8:i*8+8],i,u,f,m,w) for i,u in enumerate(updates)]
    for key in ("ce","objective"):
        close(res["mean_"+key],np.mean([r[key] for r in logs]),"training mean "+key)
    for k in ("ce",*TERMS):
        probe = change["probe"][0]
        close(logs[0][k],probe[k] if k=="ce" else probe["penalties"][k],"probe vs first update")
    floor = {k:sum(int(r[k]<.25) for r in logs) for k in ("T_r","T_s","L_r","L_s")}
    return dict(**ev,models=models,trainable=n,calibration=change["calibration"],probe=change["probe"],
                floor_counts=floor),logs


def deployments(runs,records,train,tok,locks,meta):
    files = meta["files"]
    panels = fo.load_panels(PANEL,DEVS,1,files)
    ordinary = sum(panels.values(),[])
    b4,b1 = {},{}
    paths = [runs["swap",f,m] for f,m in ARMS]
    rows,answers,full = swap.collect(PANEL,paths)
    meta["o5"] = full
    check(len(ordinary)==384 and {r["view_id"] for r in ordinary}<={r["view_id"] for r in rows},
          "B4 coverage")
    for key,support in (("group_id","support_group_ids"),("view_id","support_view_ids"),
                        ("image_sha256","support_sha256s")):
        groups = lambda rs:{r[key] for r in rs}|{r[support][0] for r in rs}
        check(groups(train).isdisjoint(groups(rows)),"training and development overlap "+key)
    ordered = [r for n in swap.PANELS for r in rows if "o5_"+r["source_panel"]==n.removesuffix("_rev")]
    for (f,m),o5 in zip(ARMS,full["runs"],strict=True):
        arm = "j4_"+f+"_"+m+"/wide"
        dest = defaultdict(dict)
        dev = fo.collect(runs["dev",f,m],panels,1,tok,defaultdict(dict),dest,files)
        b4[f,m],b1[f,m] = dest[arm],answers[arm]
        check(dev["protocol"]==o5["protocol"] and dev["batches"]==[4],"B4 and O5 protocol")
        for phase,expected,proof in (("dev",ordinary,dev),("swap",ordered,o5)):
            d = runs[phase,f,m]
            records[f+"_"+m][phase]["record"] = proof
            with gzip.open(d/"layouts.jsonl.gz") as stream:
                for row,line in zip(expected,stream,strict=True):
                    t = json.loads(line,object_pairs_hook=unique_keys)
                    check(t["view_id"]==row["view_id"] and t["route"]=="wide","layout order")
                    layout(row,t["slots"],f,locks,arm)
    meta["development_cache"] = replay(rows,locks)
    return panels,b4,rows,b1


def audit(paths,train_only):
    runs = jobs(paths,train_only)
    locks,records,files,logs = {},{},[],[]
    train = manifest(files)
    base,origin = original()
    check(digest(fo.TOKENIZER)==read(ROOT/"provenance/model.json")["files"][str(fo.TOKENIZER)][0],"tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    for f,m in ARMS:
        record = records[f+"_"+m] = {}
        if train_only:
            parent = runs["",f,m]
        else:
            for phase in ("dev","swap"):
                c,res,proof = evidence(runs[phase,f,m],phase,f,m,locks)
                parent = Path(c["init"]).parent
                check(parent.name in c["parents"] and c["init"]==str(parent/"step-00048.pt")
                      and registered(parent,"train")["label"]==f"J4-{f}-{m}","deployment parent")
                stable(locks,("parent",f,m),(parent,c["init_sha256"],res["weights"]),"deployment weights")
                record[phase] = proof
        tr,history = training(parent,f,m,train,tok,base,locks)
        record["training"] = tr
        logs.extend(history)
        if not train_only:
            check(locks["parent",f,m]==(parent,tr["hashes"]["step-00048.pt"],tr["models"][48]),
                  "final checkpoint")
    cache_meta = replay(train,locks)
    meta = dict(records=records,files=files,origin=origin,plans=PLANS,stream=locks["stream"],
                training_cache=cache_meta,tokenizer=digest(fo.TOKENIZER),operator=OPERATOR,
                implementation=locks["impl"],command=sys.argv,script=digest(Path(__file__)))
    data = None if train_only else deployments(runs,records,train,tok,locks,meta)
    return logs,meta,data


def outcome(row,answer):
    values = metrics(row,answer)
    visible = row["visibility"]=="visible"
    out = {k:v for k,v in values.items() if k in (
        "singles","vis_alarm","vis_hit","type_hit","loc_hit","binding_hit","type_alarm","loc_alarm",
        "vis_score","type_margin","loc_margin","type_strict","loc_strict")}
    out["wrong_alarm"] = not visible and out["vis_alarm"]
    out["attributes_actual"] = out["type_hit"] and out["loc_hit"]
    out["invalid"] = any(answer[q["question_id"]]["pred"] not in q["letters"] for q in row["questions"].values())
    if visible:
        out["joint_strict"] = out["type_strict"] and out["loc_strict"]
    return out


def swap_outcome(row,answers):
    yes = [answers[row["view_id"],"vis",order][0]=="Yes" for order in ("forward","reverse")]
    out = dict(yes_forward=yes[0],yes_reverse=yes[1],yes_both=all(yes),yes_either=any(yes))
    for name in ("forward","reverse","both","either"):
        out["wrong_alarm_"+name] = row["visibility"]!="visible" and out["yes_"+name]
    return out


def concrete(row,arm,field):
    menu = [k for k in swap.MENUS[field] if k!=NONE]
    t = menu.index(swap.truth(row,field))
    records = [arm[row["view_id"],field,o] for o in ("forward","reverse")]
    scores = np.delete(np.array([s for _,s in records],float),swap.MENUS[field].index(NONE),axis=1)
    actual = [x for x,_ in records]
    strict = scores[:,t]>np.delete(scores,t,axis=1).max(1)
    return scores,t,actual,bool(strict.all()),all(x==menu[t] for x in actual)


def pair_outcome(a,b,field,arm):
    other = "loc" if field=="type" else "type"
    out = {}
    for key,name in (("changed",field),("kept",other)):
        x,i,p,si,ai = concrete(a,arm,name)
        y,j,q,sj,aj = concrete(b,arm,name)
        check((i!=j)==(key=="changed"),"pair type")
        out[key+"_strict"] = si and sj
        out[key+"_actual"] = ai and aj
        _,u,r = normalize(np.stack((x,y),axis=1))
        out[key+"_rms"] = r.mean()
        out[key+"_floor_rate"] = (r<.25).mean()
        if key=="changed":
            gap = x[:,i]-x[:,j]+y[:,j]-y[:,i]
            out.update(gap=gap.mean(),normalized_gap=(gap/np.maximum(.25,r)).mean(),
                       direction=float(gap.mean()>0)+.5*(gap.mean()==0),
                       positive_both=bool((gap>0).all()))
        else:
            out.update(kept_mse=np.mean((u[:,0]-u[:,1])**2)/4,
                       kept_same_both=p==q,kept_same_wrong=all(
                           left==right and left not in ("invalid",swap.truth(a,name))
                           for left,right in zip(p,q,strict=True)))
    for metric in ("strict","actual"):
        out["eight_"+metric] = out["changed_"+metric] and out["kept_"+metric]
    return out


def effects(panel,group,samples,draws,seed):
    ids,products,rows = zip(*samples)
    counts = Counter(v for vs in ids for v in vs)
    for f in FEATURE:
        names = list(ACTIVE)
        for key in rows[0][f,"task"]:
            z = np.asarray([[r[f,m][key] for m in names] for r in rows])
            binary = z.dtype.kind=="b"
            z = z.astype(float)
            reps = bootstrap(z,products,draws,seed)
            for after,before in [(m,None) for m in names]+list(PAIRS):
                a = names.index(after)
                b = None if before is None else names.index(before)
                delta = z[:,a] if before is None else z[:,a]-z[:,b]
                ci = (None,None) if reps is None else np.percentile(
                    reps[:,a] if before is None else reps[:,a]-reps[:,b],[2.5,97.5])
                paired = binary and before is not None
                yield dict(panel=panel,group=group,feature=f,metric=key,
                           term=after if before is None else after+"_minus_"+before,
                           n=len(z),views=len(counts),max_reuse=max(counts.values()),products=len(set(products)),
                           before=None if before is None else z[:,b].mean(),after=z[:,a].mean(),
                           estimate=delta.mean(),lo=ci[0],hi=ci[1],
                           hits=int(z[:,a].sum()) if binary else None,
                           up=int((delta>0).sum()) if paired else None,down=int((delta<0).sum()) if paired else None)


def summarize(panels,b4,rows,b1,draws,seed):
    results,edges = [],[]
    for field,subset,n in (("type","same_loc",95),("loc","same_type",72)):
        pairs,groups = swap.edges(rows,field)
        selected = pairs[groups[subset]]
        check(len(selected)==n,"O5 eligible pairs")
        obs = []
        for i,j in selected:
            a,b = rows[i],rows[j]
            ids = a["view_id"],b["view_id"]
            block = {(f,m):pair_outcome(a,b,field,b1[f,m]) for f,m in ARMS}
            obs.append((ids,a["category"],block))
            for (f,m),values in block.items():
                edges.append(dict(product=a["category"],camera=a["camera"],left=ids[0],right=ids[1],
                                  field=field,feature=f,mode=m,**values))
        results.extend(effects("O5_pairs",field,obs,draws,seed))
    blocks = defaultdict(list)
    for panel,source in [("O5_images",rows),*panels.items()]:
        o5 = panel=="O5_images"
        for row in source:
            block = {k:swap_outcome(row,b1[k]) if o5 else outcome(row,b4[k]) for k in ARMS}
            common = block if o5 else {k:{key:v for key,v in values.items() if not key.endswith(("_strict","_margin"))}
                                       for k,values in block.items()}
            for name in ([panel] if o5 else [panel,"B4"]):
                for group,data in (("all",common),(row["visibility"],block)):
                    blocks[name,group].append(((row["view_id"],),row["category"],data))
    for (panel,group),obs in blocks.items():
        results.extend(effects(panel,group,obs,draws,seed))
    primary = [r for r in results if r["panel"]=="O5_pairs" and r["metric"] in
               ("changed_actual","kept_actual","eight_actual","changed_strict","kept_strict","eight_strict")
               and r["term"] in {a+"_minus_"+b for a,b in PAIRS[:4]}]
    check(len(primary)==96,"primary comparisons")
    return dict(primary=primary,effects=results,edges=edges)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train",type=Path,nargs=16)
    mode.add_argument("--runs",type=Path,nargs=32)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a = cli.parse_args()
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="" and set(os.sched_getaffinity(0))<=set(range(16,20))
          and torch.get_num_threads()<=2 and a.bootstrap>0 and a.seed>=0 and not a.out.exists()
          and a.out.resolve().parent==ROOT/"scores","scope")
    logs,meta,data = audit(a.train or a.runs,a.train is not None)
    tables = dict(training=logs)
    if data is not None:
        tables.update(summarize(*data,a.bootstrap,a.seed))
        meta.update(draws=a.bootstrap,seed=a.seed,contrasts=PAIRS)
    a.out.mkdir()
    save(a.out,tables,meta)


if __name__=="__main__":
    main()
