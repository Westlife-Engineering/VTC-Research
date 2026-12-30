"""M9. CPU replay of all angular packets, M7 and short controls, recomputed masks and actual answers."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re
import shlex
import sys

import numpy as np
import torch

from . import inc_cascade_check as c, inc_mlp_check as m7, inc_regrid_check as base, inc_score
from . import inc_subspace as b8, inc_terminal as w
from .cohort import Sample
from .config import digest
from .inc_account import table, verify_source
from .inc_compact_check import check_short
from .inc_counterpart_check import positions
from .inc_crop_check import bases
from .inc_fuse import read, require, sha
from .inc_gain_check import tokenizer
from .inc_terminal import op,vision
from .runlog import tensor_digest,write_json

HASH = re.compile("[0-9a-f]{64}")


@lru_cache(maxsize=1024)
def template(lm,ad,body):
    n = 676 if ad else 576
    ids = lm.ids_for(lm.template(body),[n,n])
    require(lm.layout(ids)==[(15,15+n),(17+n,17+2*n)],"template slots")
    spans = lm.text_spans(ids,body)
    return tensor_digest(ids),ids.numel()-2*n,spans.stem.numel(),spans.options.numel()


def packet(lm,ad,q,cells):
    key,text,stem,options = template(lm,ad,q["body"])
    pos = positions(base.ANCHORS,cells,text,ad)
    inp = dict(rows_ref=16,rows_query=12,length=28+text,text_tokens=text,stem_tokens=stem,
               option_tokens=options,query_index=[i+(693 if ad else 593) for i in cells])
    return inp,key,tensor_digest(pos),int(pos.max())


def parents(root,sample,proof):
    h = sample.manifest_sha256
    require(h==c.X_MANIFEST and len(sample.pairs)==360,"X")
    entries,meta = b8.index(root)
    review = c.load(root/"summary/subspace-proof/audit.json",proof)
    design = root/"summary/subspace-design"
    require(c.load(design/"audit.json",proof)==meta and review["inputs"][str(design/"audit.json")]==
            proof[str(design/"audit.json")] and review["packets"]==2880,"M7 index")
    require(sha(read(design/"inputs.jsonl",proof))==meta["sha"]["inputs.jsonl"],"input hash")
    references = b8.parents(root,list(entries.values()))
    accepted = c.load(root/"summary/mlp/audit.json",proof)
    old = {}
    for z in c.rows(root/"summary/mlp",h,proof):
        if z["mode"]!="a":
            continue
        k = z["model"],z["support"],z["view_id"]
        entry = entries[k]
        require(k not in old and (z["row_sha"],z["ref"],z["shard"],int(z["line"]))==
                (entry["row_sha"],entry["ref"],entry["shard"],entry["line"]),"M7 index drift")
        f = root/"work/mlp01"/z["shard"]/"answers/mlp.jsonl"
        if str(f) not in proof:
            proof[str(f)] = digest(f)
            require(proof[str(f)]==accepted["inputs"][str(f)],"M7 source mismatch")
        old[k] = z
    require(len(old)==len(entries)==len(references)==2880,"M7 coverage")
    short = bases(root,sample.by_question,h,proof)
    return entries,references,old,short


def baseline(lm,q,entry,prior,short):
    """Binary for both models has a direct M7 parent. AD choices are new."""
    model,s,v = (entry[k] for k in ("model","support","view_id"))
    ad = model=="ad"
    key = q["question_id"]
    inp,full,pos,endpoint = packet(lm,ad,q,entry["query_cells"])
    expect = dict(query_cells=entry["query_cells"],ref_anchors=base.ANCHORS,row_hashes=entry["row_hashes"],
                  support=s,support_view_id=entry["ref"],template_sha256=full,pos_sha256=pos,endpoint=endpoint)
    canonical = None
    if not ad:
        canonical = short[s,c.ARM,key]
        check_short(canonical,expect,key,inp,s)
    if q["kind"]=="binary":
        parent = dict(prior,variant="a",status="passed",support=s)
        require(prior["input"]==inp and all(prior["selection"][k]==x for k,x in expect.items()),"M7 layout")
        if canonical is not None:
            require(all(prior[k]==canonical[k] for k in b8.KEEP),"M7 vs short")
        canonical = parent
    return inp,expect,canonical


def read_out(q,entry,prior,short,lm,doc,first,stream,fp,count,*,arms=op.ARMS,
             test="inc-terminal",rows_key="angle"):
    key = q["question_id"]
    model,s = entry["model"],entry["support"]
    inp,expect,canonical = baseline(lm,q,entry,prior,short)
    by,answers,previous,reverse = {},{},{},{}
    links = doc["questions"][key]
    require(set(links)==set(arms),"missing arms")
    for a in arms:
        link = links[a]
        rows = list(entry["row_hashes"])
        rows[2] = doc[rows_key]["rows"][a]
        sel = link["selection"]
        emb = sel["embeds_sha256"]
        require(HASH.fullmatch(emb) and sel==dict(expect,embeds_sha256=emb,row_hashes=rows),"packed input")
        require(reverse.setdefault(emb,rows[2])==rows[2],"packed collision")
        same = previous.get(rows[2])
        if same is not None:
            require(links[same]["selection"]==sel,"embedding changed on identical input")
        previous.setdefault(rows[2],a)
        origin = (("replay" if first else "reuse") if a=="a" and canonical is not None
                  else ("alias" if same is not None else "new"))
        require(link==dict(selection=sel,origin=origin,alias=same),"alias or replay assignment")
        parent = canonical if a=="a" else by.get(same)
        if a=="a" and q["kind"]=="binary":
            require(parent["selection"]["embeds_sha256"]==emb,"M7 packed embeddings")
        count[origin]+=1
        if origin in ("replay","new"):
            row = json.loads(next(stream))
            require(row["key"]==[a,key] and row["arm"]==row["variant"]==a and row["origin"]==origin
                and row["fingerprint"]==fp and row["status"]=="passed" and row["test"]==test
                and row["model"]==model and row["support"]==s and row["input"]==inp and row["selection"]==sel
                and row["asked_id"]==row["question_id"]==key and row["small_batch"]==q["small_batch"]
                and row["defect_code"]==q["defect_code"] and 0<=row["seconds"]<np.inf and "reused_from" not in row,
                "answer provenance")
            if parent is not None:
                require(all(row[k]==parent[k] for k in b8.KEEP),"control answer changed")
            count.update(generations=1,tokens=row["answer"]["steps"])
        else:
            require(parent is not None,"missing parent")
            row = parent
        by[a] = row
        answers[a] = base.decode(row,q,lm,expect["endpoint"])
    return answers


def shard(root,folder,part,s,files,cmd,proof):
    cfg = folder/"provenance/terminal.json"
    doc = c.load(cfg,proof)
    model,fp = doc["model"],proof[str(cfg)]
    require(model in w.MODELS and len(cmd)==9 and dict(zip(cmd[1::2],cmd[2::2],strict=True))==
        {"--source":str(root/"dataset"),"--pairs":str(folder/"pairs.json"),"--support":s,"--model":model}
        and doc==w.provenance(root/"dataset",folder/"pairs.json",model,s,files),"configuration")
    stats = json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
    latest = c.load(folder/"logs/latest.json",proof)
    require(stats["event"]=="end" and stats["name"]=="inc-terminal" and stats["status"]=="passed" and
            latest["pid"]==stats["pid"] and latest["code"]==0 and stats["fingerprint"]==fp,"worker")
    tape = folder/"provenance/natural.bin"
    dist = folder/"provenance/distance.bin"
    raw = folder/"answers/terminal.jsonl"
    cert = folder/"provenance/items.jsonl"
    for f in (tape,dist,raw,cert):
        proof[str(f)] = digest(f)
    require(tape.stat().st_size==len(part)*2*op.BYTES and dist.stat().st_size==len(part)*2*w.DISTANCE and
            stats["notes"]==dict(n=stats["counts"]["generations"],answers=proof[str(raw)],
                certificates=proof[str(cert)],natural=proof[str(tape)],distance=proof[str(dist)]),"shard")
    return model,fp,stats["counts"],cert,raw,tape,dist


def rank_check(mixed,cells,arrays,prior):
    touch = np.zeros_like(mixed)
    touch[cells] = mixed[cells]
    n,all_rows = m7.rank(mixed,arrays)
    used,selected = m7.rank(touch,arrays)
    require(int(prior["n_mixed"])==n and int(prior["n_selected"])==used,"M7 masks")
    for key,value in zip(("h31","h32","selected31","selected32"),all_rows[:2]+selected[:2],strict=True):
        require(prior[key]==("" if value is None else str(value)),"M7 rank")
    return n,used,all_rows,selected


def differences(rows,a):
    v,n = rows["visible"],rows["normal"]
    require(v[:2]==n[:2],"unaligned masks")
    idx = op.NATURAL.index(a)+1 if a in op.NATURAL else None

    def delta(group,i):
        if i is None or v[group][i] is None:
            return None
        return v[group][i]-n[group][i]
    return dict(n_mixed=v[0],n_selected=v[1],h31=delta(2,0),h32=delta(2,idx),
                selected31=delta(3,0),selected32=delta(3,idx))


def direction_check(values,info):
    """Second formula, directly from post-rounding vectors. Summarize possible anti-controls."""
    out = []
    y = torch.stack([values[a] for a in op.ARMS]).double().numpy()
    x,changes = y[0],y[1:13]
    ok = np.array(info["theta"])>0
    if not ok.any():
        return []
    x,changes = x[ok],changes[:,ok]
    steps = y[13:,ok].reshape(12,2,len(x),-1)
    rx = np.linalg.norm(x,axis=-1)
    lengths = np.linalg.norm(steps,axis=-1)
    dot = np.sum(steps*x,axis=-1)/lengths/rx
    radians = np.arccos(np.clip(dot,-1,1))
    err = np.abs(radians-np.array(info["theta"])[ok])
    norm = np.abs(lengths/rx-1)
    require(int(((err.max((0,1))<=op.LIMIT)&(norm.max((0,1))<=op.LIMIT)).sum())==info["matched"],
            "independent angle and norm check")

    def project(v):
        t = v-x*((v*x).sum(-1)/rx**2)[...,None]
        length = np.linalg.norm(t,axis=-1)
        return t/np.maximum(length[...,None],1.e-30)
    natural = project(changes)
    actual = project(steps[:,0]-steps[:,1])
    same = (natural*actual).sum(-1)
    for j,a in enumerate(op.NAMES):
        base = (j//4)*4
        out.append(dict(arm=a,active=len(x),agreement=float(same[j].mean()),lowest=float(same[j].min()),
                        reversed=int((same[j]<=0).sum()),original_cos=float((natural[j]*natural[base]).sum(-1).mean()),
                        angle_cos=float((actual[j]*actual[base]).sum(-1).mean()),
                        angle_gap=float(np.abs(radians[j,0]-radians[j,1]).max())))
    return out


def validate(z,entry,prior,previous,tape,dist,mixed,cells):
    ad = entry["model"]=="ad"
    require(z["offset"]==tape.tell() and z["distance"]==dist.tell() and all(
        z[k]==entry[k] for k in ("row_sha","ref_pixels","query_pixels")),"M7 or offset")
    raw,block = tape.read(op.BYTES),dist.read(w.DISTANCE)
    trace = z["trace"]
    dose = vision.validate(trace,ad,entry["query_cells"])
    require(sha(block)==trace["distance_sha256"] and sha(block[:m7.BYTES])==previous["array_sha"],
            "M7 distances")
    arrays = np.frombuffer(block,dtype="<f4").reshape(14,576,4)
    require(np.isfinite(arrays).all() and arrays.min()>=-2e-6 and arrays.max()<=2.000002,"cosine")
    require(trace["live"]==prior["selection"]["query_features"] and
            trace["ref"]==prior["selection"]["ref_features"],"M7 features")
    values,info = op.rotate(raw)
    require(info==z["angle"] and info["rows"]["a"]==entry["row_hashes"][2],"equal-angle replay")
    for a in op.NATURAL:
        require(trace["writes"][a]==info["rows"][a] and
                trace["changed_rows"][a]==int((values[a]!=values["a"]).any(1).sum()),"natural packet")
    return dose,rank_check(mixed,cells,arrays,previous),direction_check(values,info)


def audit(root,wave):
    proof = {}
    pairs,groups,h = c.cohort(root/"dataset/data",proof)
    sample = Sample(root/"dataset")
    require(h==sample.manifest_sha256 and len(groups)==720,"pool")
    spec = c.load(root/f"config/{wave}.queue.json",proof)
    snap = verify_source(root,wave,spec)
    proof[str(root/f"provenance/{wave}/source.tar.gz")] = snap["tar_sha256"]
    require(all(j["cmd"][0]=="e002.inc_terminal" for j in spec["jobs"]),"mixed stage")
    entries,references,old,short = parents(root,sample,proof)
    masks = {i:m7.target(sample,p,proof) for i,p in pairs.items()}
    lms = {m:tokenizer(m) for m in w.MODELS}
    count = Counter()
    summary = defaultdict(list)
    preds = defaultdict(dict)
    rank = defaultdict(dict)
    angle = defaultdict(Counter)
    for folder,part,s,files,cmd in c.jobs(root,wave,h,proof,"e002.inc_terminal"):
        model,fp,counts,cert,raw,tape,dist = shard(root,folder,part,s,files,cmd,proof)
        ad = model=="ad"
        ns = len({pairs[i]["support"][s] for i in part})
        used = Counter(pairs=len(part),supports=ns,ref_tower=ns*int(not ad))
        with cert.open("rb") as docs,raw.open("rb") as data,tape.open("rb") as buf,dist.open("rb") as arrays:
            for i in part:
                p = pairs[i]
                rid = p["support"][s]
                selected = entries["qwen",s,p["visible"]["view_id"]]["query_cells"]
                for role,obj in sample.sides(p):
                    v = obj["view_id"]
                    k = model,s,v
                    entry,prior = entries[k],references[k]
                    z = json.loads(next(docs))
                    require(z["key"]==[v] and z["view_id"]==v and z["pair_id"]==i and z["role"]==role
                        and z["support_view"]==rid==entry["ref"] and z["image"]==obj["image_sha256"]
                        and z["model"]==model and z["support"]==s and z["status"]=="passed"
                        and z["fingerprint"]==fp and role not in rank[model,s,i] and
                        entry["query_cells"]==entries["qwen",s,v]["query_cells"],"identity or selector")
                    dose,values,alignment = validate(z,entry,prior,old[k],buf,arrays,masks[i],selected)
                    rank[model,s,i][role] = values
                    info = z["angle"]
                    head = dict(model=model,support=s,role=role,pair_id=i,view_id=v,product=p["product"])
                    totals = {f:info[f] for f in ("n","active","matched")}
                    angle[model,s].update(totals)
                    summary["dose"].append(dict(head,**totals,minimum=info["natural_min"],maximum=info["natural_max"],
                                                  target=float(np.mean(info["theta"])),**dose))
                    summary["alignment"].extend(dict(head,**row) for row in alignment)
                    summary["angles"].extend(dict(head,**row) for row in info["metrics"])
                    questions = sample.questions_of(v)
                    require(set(z["questions"])=={q["question_id"] for q in questions},"question mask")
                    for q in questions:
                        key = q["question_id"]
                        answers = read_out(q,entry,prior,short,lms[model],z,i==part[0],data,fp,used)
                        for a,x in answers.items():
                            require(key not in preds[model,s,a],"duplicate answer")
                            preds[model,s,a][key] = x
                    used.update(queries=1,paired_tower=int(ad),query_tower=int(not ad),merger_replays=13)
            require(not any(f.read(1) for f in (docs,data,buf,arrays)) and
                    dict(used)==counts,"ledger mismatch or trailing data")
        count.update(used)
    require(len(rank)==1440 and len(preds)==148 and all(set(x)==set(sample.by_question) for x in preds.values()),
            "coverage")
    return proof,count,sample,pairs,entries,summary,preds,rank,angle


def pooled(row):
    """Separate cross-product gates fitted on both batches from the per-batch M9 estimand."""
    return {("combined_batches_"+k if re.fullmatch(r"(hit|fp|t)(5|10)(_n)?",k) else k):v for k,v in row.items()}


def save(root,stage,out):
    require(__debug__ and stage=="terminal01" and out==root/"summary/terminal" and not out.exists(),"fresh")
    proof,count,sample,pairs,entries,result,preds,rank,angle = audit(root,stage)
    gates = {}
    for model in w.MODELS:
        gates[model] = {}
        for s in c.SUPPORTS:
            doses = angle[model,s]
            require(doses["n"]==8640,"dose coverage")
            gates[model][s] = op.gate(**doses)
            result["gate"].append(dict(model=model,support=s,passed=gates[model][s],**doses))
            geo = {v:entries[model,s,v]["query_cells"] for v in sample.items}
            for a in op.ARMS:
                main,each,products = inc_score.metrics(a,preds[model,s,a],pairs,sample.items,geo)
                require(main["budget"]=="16+12","visual count")
                head = dict(model=model,support=s)
                result["main"].append(dict(pooled(main),**head))
                result["products"].extend(dict(pooled(row),**head) for row in products)
                for i,row in each.items():
                    result["cases"].append(dict(pooled(row),**head,batch=pairs[i]["batch"],
                                                **differences(rank[model,s,i],a)))
    for key in ("alignment","angles"):
        groups = defaultdict(list)
        for row in result[key]:
            groups[row["model"],row["support"],row["arm"]].append(row)
        for (m,s,a),rows in groups.items():
            for metric,value in rows[0].items():
                if isinstance(value,(int,float)):
                    v = [z[metric] for z in rows]
                    result["geometry"].append(dict(model=m,support=s,arm=a,metric=metric,n=len(v),
                        mean=float(np.mean(v)),minimum=min(v),maximum=max(v),sum=float(sum(v))))
    for model in w.MODELS:
        for s in c.SUPPORTS:
            doses = [v for v in result["dose"] if v["model"]==model and v["support"]==s]
            for field,x in doses[0].items():
                if not isinstance(x,(int,float)):
                    continue
                v = [z[field] for z in doses]
                if field.endswith("_changed_rows"):
                    require(sum(v)>0,"inactive arm")
                result["natural"].append(dict(model=model,support=s,metric=field,n=len(v),
                    mean=float(np.mean(v)),minimum=min(v),maximum=max(v),sum=float(sum(v))))
    out.mkdir()
    for k,rows in result.items():
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),manifest=sample.manifest_sha256,
        n=len(pairs),stage=stage,inputs=proof,counts=dict(count),module=digest(__file__),gates=gates,
        modules={str(m.__file__):digest(m.__file__) for m in (w,op,vision,b8,base,inc_score,c,m7)},
        sha={f.name:digest(f) for f in out.glob("*.csv")},
        scope="H31/H32 report V minus N under identical physical masks and the selected set of V. "
              "Both models read the same cell coordinates but different rows. Post-merger rotations have "
              "no H32 rank. Combined-batches columns are descriptive. Only terminal-stats refits per batch. "
              " AD comparison tokens are absent from the LM. Read terminal-stats for effects."))
    print(out,dict(count),gates,{k:len(z) for k,z in result.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--stage",default="terminal01")
    p.add_argument("--out",required=True,type=Path)
    save(**vars(p.parse_args()))
