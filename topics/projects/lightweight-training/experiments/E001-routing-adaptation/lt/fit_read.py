"""A6. Check receipts, question order and unchanged training inputs before estimating curves."""
from functools import lru_cache
import ast
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .fit_probe import VERSION, HOLD, ROUTES, SINGLES, plan, check_lock, precheck
from . import field_order as fo, reference_score as rs
from .host import tensor_hash
from .locks import ROOT, REVISION, REAL, digest
from .records import REGISTER, read
from .score_io import check, load_manifest, NONE, unique_keys


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",",":"), allow_nan=False).encode()).hexdigest()


@lru_cache(None)
def manifest(name):
    path = ROOT/"manifests"/(name+".jsonl")
    records = []
    rows, q, meta = load_manifest(path, SINGLES, records, shot=1)
    check(len(q)==len(rows)*3 and meta["role"]=="train" and len(rows)==meta["groups"],"panel")
    return rows,digest(path)


@lru_cache(None)
def receipt(d, action):
    rec = read(REGISTER/(d.name+".json"))
    run = read(d/"config.json")
    check(rec["status"]=="passed" and rec["action"]==run["action"]==action
          and rec["artifact_uri"]==str(d)
          and rec["config_hash"]==digest(d/"config.json")==read(d/"request.json")["config_sha256"]
          and rec["evidence"][0]["sha256"]==digest(d/"evidence.json")
          and run["model_revision"]==REVISION and run["dataset_revision"]==REAL
          and run["precision"]=="BF16 host / FP32 adapter" and run["attention"]=="sdpa"
          and run["timeout_seconds"]==1740 and run["source_hash"]==digest(Path(run["source_dir"])/"sha256.json"),
          "registration or protocol drift "+d.name)
    evidence = read(d/"evidence.json")
    files = ("config.json","result.json","exit.json","request.json")
    if action=="eval":
        files += ("pred.jsonl","layouts.jsonl.gz")
    else:
        files += ("inputs.jsonl.gz",)
    for f in files:
        check(evidence[f]["sha256"]==digest(d/f),"changed evidence "+f)
    check(read(d/"exit.json")["status"]=="passed" and read(d/"result.json")["complete"],"incomplete "+d.name)
    return run,evidence


@lru_cache(None)
def weight(path, owner, arch, step):
    c,e = receipt(path.parent,"train")
    check(c["label"]==owner and c["arch"]==arch and e[path.name]["sha256"]==digest(path),
          "unregistered weights")
    state = torch.load(path,map_location="cpu",weights_only=False)
    check(state["arch"]==arch and state["step"]==step and
          state["stream"]==read(path.parent/"result.json")["stream"],"weight stream")
    h = hashlib.sha256()
    for k,v in state["weights"].items():
        h.update(k.encode())
        h.update(bytes.fromhex(tensor_hash(v)))
    return h.hexdigest(), e[path.name]["sha256"]


def observation(row,pred):
    """Menu CE, Brier loss, likelihood and vocabulary wins use separate denominators."""
    out = {}
    for f,p in zip(SINGLES,pred,strict=True):
        q = row["questions"][f]
        ids = [q["option_ids"][a] for a in q["letters"]]
        y,z = q["target"],np.asarray(p["logits"], dtype=np.float64)
        check(len(ids)==len(z) and p["option_order"]==ids and p["target"]==y
              and np.isfinite(z).all() and q["letters"][y]==q["answer"], "menu or truth")
        t = z-z.max()
        prob = np.exp(t)
        norm = prob.sum()
        prob /= norm
        ce = math.log(norm)-float(t[y])
        check(abs(ce-p["ce"])<2e-5 and math.isfinite(p["ce"]), "independent CE")
        valid = p["pred"] in q["letters"]
        if valid:
            check(z[q["letters"].index(p["pred"])]==z.max(), "submaximal answer")
        out[f+"_ce"] = ce
        out[f+"_brier"] = float(np.sum(prob**2)-2*prob[y]+1)
        out[f+"_confidence"] = float(prob.max())
        out[f+"_menu_hit"] = float(z[y]==z.max())/int(np.sum(z==z.max()))
        out[f+"_invalid"] = not valid
        out[f+"_hit"] = p["pred"]==q["answer"]
        null = "No" if f=="vis" else NONE
        out[f+"_alarm"] = valid and q["option_ids"][p["pred"]]!=null
        if f=="vis":
            out["vis_score"] = float(z[ids.index("Yes")]-z[ids.index("No")])
        else:
            out[f+"_strict"] = (row["visibility"]=="visible" and
                                 z[y]>max(z[j] for j,k in enumerate(ids) if k!=null and j!=y))
    for metric in ("ce","brier","confidence","hit","invalid","menu_hit"):
        out[metric] = sum(out[f+"_"+metric] for f in SINGLES)/3
    out["singles"] = all(out[f+"_hit"] for f in SINGLES)
    out["joint_strict"] = out["type_strict"] and out["loc_strict"]
    return out


@lru_cache(None)
def tokenizer():
    from tokenizers import Tokenizer
    check(digest(fo.TOKENIZER)==rs.TOKENIZER,"tokenizer")
    return Tokenizer.from_file(str(fo.TOKENIZER))


@lru_cache(32768)
def offsets(prompt):
    return fo.tokens(tokenizer(),prompt,1)


@lru_cache(32768)
def positions(prompt,ref,query):
    return fo.positions(offsets(prompt),[dict(idx=ref),dict(idx=query)],16)


def triplet(d,c,row,tag,index,offset,layout,answers):
    name = ROUTES[index%3]
    check((layout["panel"],layout["index"],layout["id"],layout["view_id"],layout["route"]) ==
          (tag,index,offset,row["view_id"],name),"wrong layout order")
    check(len(layout["slots"])==2 and len(layout["positions"])==3,"layout dimensions")
    for s,n,method in zip(layout["slots"],(16,64),("pool",name)):
        check(len(s["idx"])==n and s["meta"]["name"]==method and s["meta"]["k"]==n
              and len(bytes.fromhex(s["feature_sha256"]))==32 and s["idx"]==sorted(set(s["idx"])),
              "feature budget or layout")
    for p,f,pos in zip(answers,SINGLES,layout["positions"],strict=True):
        q = row["questions"][f]
        check(type(p["first_id"]) is int and tokenizer().decode([p["first_id"]],skip_special_tokens=False)==p["pred"]
              and (pos,p["length"])==positions(q["prompt"],*(tuple(s["idx"]) for s in layout["slots"])),
              "first token or position drift")
        check(p["run_id"]==d.name and p["field"]==f and p["question_id"]==q["question_id"]
              and p["view_id"]==row["view_id"] and p["object_id"]==row["object_id"]
              and p["group_id"]==row["group_id"] and p["support_view_ids"]==row["support_view_ids"][:1]
              and p["layout_id"]==offset and p["adapter"]==c["adapter"] and p["route"]==name
              and p["kq"]==64 and p["kr"]==[16] and p["kextra"]==0 and p["length"]>80
              and p["panel"]==tag and p["index"]==index
              and p["prompt_sha256"]==hashlib.sha256(q["prompt"].encode()).hexdigest(),
              "question or prediction alignment")
    return observation(row,answers)


def stable(locks,key,value):
    check(locks.setdefault(key,value)==value, "drift "+str(key))


@lru_cache(None)
def training(d):
    result = []
    with gzip.open(d/"inputs.jsonl.gz","rt") as file:
        for line in file:
            v = json.loads(line)
            result.append(sha([v["view_id"],v["route"],v["supports"],v["qids"],v["lengths"],v["slots"]]))
    return result


def parse(d, stage, arch, phase, step, locks, choice=None):
    c,_ = receipt(d,"eval")
    precheck(c)
    a = plan(stage,arch,phase,step)
    check(all(c[k]==v for k,v in a.items()),"unexpected eval job")
    if choice is not None:
        check(c["fit_choice"]==str(choice) and stage=="recheck","wrong choice artifact")
    source = Path(c["source_dir"])
    for field in ("env_hash","dataset_revision","model_revision","precision","attention"):
        stable(locks, field, c[field])
    for module in ("lt/fit_probe.py","lt/learn.py","lt/host.py","lt/routes.py"):
        h = digest(source/module)
        check(h==read(source/"sha256.json")[module],"source changes")
        stable(locks,module,h)
    worker=source/"lt/worker.py"
    check(digest(worker)==read(source/"sha256.json")["lt/worker.py"],"worker source changed")
    node=next(n for n in ast.parse(worker.read_text()).body if getattr(n,"name",None)=="task_ce")
    stable(locks,"task_ce",ast.dump(node))
    init=Path(c["init"])
    w,h = weight(init,c["fit_owner"],arch,step)
    result = read(d/"result.json")
    check(result["weights"]==w and c["init_sha256"]==h and result["checkpoint"]==step
          and result["fit_probe"]==VERSION, "checkpoint did not load")
    rows = []
    for f,hp in c["manifests"].items():
        group,key = manifest(Path(f).stem)
        check(key==hp,"manifest mismatch")
        rows.extend(group)
    tags = check_lock(c,rows)
    check(result["items"]==result["processed"]==len(rows) and result["cache_hits"]==len(rows)*2
          and result["predictions"]==len(rows)*3 and not result["cache_writes"], "wrong coverage")
    data = {p:[] for p in c["panels"]}
    with gzip.open(d/"layouts.jsonl.gz","rt") as layouts,(d/"pred.jsonl").open() as answers:
        for j,(row,(tag,i)) in enumerate(zip(rows,tags,strict=True)):
            layout = json.loads(next(layouts),object_pairs_hook=unique_keys)
            triple = [json.loads(next(answers),object_pairs_hook=unique_keys) for _ in range(3)]
            item = triplet(d,c,row,tag,i,j,layout,triple)
            key = sha([row["view_id"],layout["route"],row["support_view_ids"][:1],
                       [p["question_id"] for p in triple],[p["length"] for p in triple],layout["slots"]])
            stable(locks,row["view_id"],(key,tuple(layout["positions"])))
            if tag not in HOLD.values():
                check(key==training(init.parent)[i],"training layout or assignment changed")
            if step==0:
                stable(locks,("zero",row["view_id"]),sha([(p["first_id"],p["logits"]) for p in triple]))
            data[tag].append(item)
        check(not answers.readline() and not layouts.readline(),"trailing predictions")
    arrays = {}
    for tag,items in data.items():
        check(len(items)==result["counts"][tag]==len(manifest(tag)[0]) and
              math.isclose(sum(x["ce"] for x in items)/len(items),result["panel_ce"][tag],abs_tol=2e-6),
              "panel loss mismatch")
        arrays[tag]={k:np.array([i[k] for i in items],dtype=np.float64) for k in items[0]}
    return arrays,dict(label=c["label"],run=d.name,parent=init.parent.name,checkpoint_sha256=h,
                       weights=w,config=digest(d/"config.json"),evidence=digest(d/"evidence.json"),
                       source_hash=c["source_hash"],stage=stage,arch=arch,phase=phase,step=step)

