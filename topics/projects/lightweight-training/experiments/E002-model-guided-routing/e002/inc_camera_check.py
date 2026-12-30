"""CPU acceptance of J7. Replay the rankings, physical layout and source evidence.

Wrong-camera H24 values and AD features are attested at execution. This checker
does not load either set of model weights. Pooled thresholds are secondary.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import json
import math

import numpy as np
import torch

from . import inc_camera as worker, inc_score as score
from .cohort import Sample
from .config import digest
from .inc_camera_inputs import (CELLS, PARENTS, SUP, accepted, allocation, cached, endpoint,
                                parents, token)
from .inc_parent import emit
from .inc_relay import selected
from .inc_source_swap import CACHE, indexes, read, require
from .inc_source_swap_check import layout, tokenizer, verify_decode
from .runlog import tensor_digest, write_json

ANCHORS = [24*i+j for i in range(0,24,3) for j in range(0,24,3)]
ANCHOR_HASH = tensor_digest(torch.tensor(ANCHORS))


@lru_cache(maxsize=4096)
def physical(lm,model,body,cells):
    full,ids,_,end = layout(lm,model,body)
    width,offset = (100,693) if model=="ad" else (24,593)
    inp = dict(full,rows_ref=64,rows_query=24,length=88+full["text_tokens"],
               query_index=[offset+j for j in cells])

    def words(start,n):
        return torch.arange(start,start+n).repeat(3,1)

    def raster(start,indices):
        x = torch.tensor(indices)
        return start+torch.stack((x*0,x//24,x%24))

    pos = torch.cat((words(0,15),raster(15,ANCHORS),words(15+width,2),raster(17+width,cells),
                     words(17+2*width,full["text_tokens"]-17)),1)[:,None]
    require(int(pos.max())==end and pos.size(2)==inp["length"], "endpoint")
    return inp,ids,tensor_digest(pos),end


def shard(sample,path,model,proof):
    root = sample.run.parent
    stage = path.parent.name
    require(path.parents[1]==root/"work", "shard path")
    split = path/"pairs.json"
    batch = selected(sample,split)
    meta = path/"provenance/camera.json"
    m = read(meta)
    cfg = root/f"config/{stage}.queue.json"
    queue = read(cfg)
    snap = root/f"provenance/{stage}/source.json"
    files = read(snap)["files"]
    cmd = ["e002.inc_camera","--source",str(sample.run),"--pairs",str(split),"--model",model]
    if proof:
        cmd.extend(["--selection",proof["path"]])
    job, = [j for j in queue["jobs"] if j["run"]==str(path)]
    latest = read(path/"logs/latest.json")
    end = json.loads((path/"logs/timing.jsonl").read_text().splitlines()[-1])
    answers = path/"answers/camera.jsonl"
    route = path/"answers/camera-selection.jsonl"
    route_sha = proof["file"] if proof else digest(route)
    fp = digest(meta)
    sha = digest(answers)
    require(queue["stage"]==stage and queue["run"]==str(root) and queue["source_hash"]==digest(snap)
            and latest["argv"][-len(cmd):]==job["cmd"]==cmd and job["name"]==latest["name"]==path.name
            and latest["stage"]==stage and latest["passed"] and latest["code"]==0
            and m==worker.metadata(sample,split,model,proof) and all(files[k]==v for k,v in m["files"].items())
            and job["n"]==len(batch) and job["pairs_sha256"]==m["pairs_sha"]
            and job["data_sha256"]==sample.manifest_sha256 and end["event"]=="end" and end["status"]=="passed"
            and end["fingerprint"]==fp and end["notes"]==dict(expected=32*len(batch),answers_sha=sha,
                                                              selection_sha=route_sha), "shard evidence")
    result = dict(meta=fp,sha256=sha,queue=digest(cfg),source=digest(snap),pairs_sha=digest(split),
                  rows=32*len(batch),selection_sha=route_sha,model=model)
    records = {}
    if not proof:
        with route.open() as f:
            for line in f:
                r = json.loads(line)
                qid = r["data"]["qid"]
                require(r["key"]==[qid] and r["fingerprint"]==fp and r["status"]=="passed"
                        and qid not in records,"duplicate or stale ranking")
                records[qid] = r["data"]
        require(len(records)==2*len(batch), "wrong selection count")
        result["selection_file"] = str(route)
    return batch,answers,result,records


def validate_choices(data,donors):
    require(set(data["choices"])==set(SUP), "choice keys")
    for a,t in data["choices"].items():
        x = t["dev"]
        require(t["donor"]==donors[a] and len(x)==576 and all(math.isfinite(v) for v in x),
                "wrong source or deviation")
        order = sorted(range(576),key=lambda j:(-x[j],j))[:24]
        require(t["order"]==order and t["cells"]==sorted(order), "tie or order")
        require((t["cache"] is None)==(a in "bd"), "incorrect cache usage")


def geometry(p,item,data):
    choices = data["choices"]
    visible = item["role"]=="visible"
    if visible:
        cov = np.asarray(item["coverage"],float).ravel()
        require(cov.shape==(576,) and np.isfinite(cov).all() and cov.min()>=0 and cov.sum()>0, "bad coverage")
    for a,t in choices.items():
        ids = t["cells"]
        values = [t["dev"][j] for j in t["order"]]
        row = dict(pair_id=p["pair_id"],product=p["product"],camera=p["camera"],batch=p["batch"],
                   role=item["role"],view_id=item["view_id"],selector=a,donor=t["donor"],
                   cells=json.dumps(ids),order=json.dumps(t["order"]),deviations=json.dumps(values),
                   peak=values[0],mean24=sum(values)/24,selected_z=t["selected_z"],
                   coverage=float(cov[ids].sum()/cov.sum()) if visible else None)
        for b in SUP:
            common = sorted(set(ids)&set(choices[b]["cells"]))
            row["overlap_"+b] = len(common)
            row["coverage_shared_"+b] = float(cov[common].sum()/cov.sum()) if visible else None
        yield row


def verify_selection(sample,p,item,data,donors,index,features):
    view = item["view_id"]
    z,dev = cached(sample,p,item,index)
    validate_choices(data,donors)
    require(data["qid"]==view+"::binary" and data["query_pixels"]==index["R1",view]["pixels"]
            and data["query_z"]==tensor_digest(z) and len(data["query_h24"])==64, "query changed")
    for a,t in data["choices"].items():
        require(t["selected_z"]==tensor_digest(z[t["cells"]]) and len(t["ref_h24"])==64
                and features.setdefault(donors[a],t["ref_h24"])==t["ref_h24"], "row hash or H24 source")
        if a in dev:
            require(t["cache"]==index[SUP[a],view]["file"] and t["dev"]==dev[a].tolist(), "reference cache")


def verify_parent(row,model,cell,qid,old,first):
    parent,link = old.get((cell,qid),(None,None))
    require(row["parent"]==link and row["replay"]==(parent is not None and first), "replay status")
    if parent is not None:
        endpoint(model,parent,row["selection"])
        require(all(row[k]==parent[k] for k in ("answer","scores","input","margin")), "parent differs")
        if not first:
            require(row["reused_from"]==parent["key"] and row["seconds"]==0, "reuse key")
            return "reused"
    require("reused_from" not in row, "unexpected reuse")
    return "replays" if parent is not None else "new"


def verify_row(row,q,model,c,lm,data,sig,donors,fp,refs,bank,query,embeds):
    a,b = c
    arm = model+"."+c
    qid = q["question_id"]
    sel = row["selection"]
    rid = donors[b]
    choice = data["choices"][a]
    ids = choice["cells"]
    inp,template,pos,end = physical(lm,model,q["body"],tuple(ids))
    require(row["key"]==[arm,"base",qid] and row["status"]=="passed" and row["model"]==model
            and row["variant"]=="base" and row["question_id"]==row["asked_id"]==qid and row["seconds"]>=0
            and row["arm"]==arm and row["fingerprint"]==fp and row["test"]=="inc-camera"
            and row["diagnostic"]==(c not in ("aa","cc")) and all(row[k]==q[k] for k in ("defect_code","small_batch")),
            "key or order")
    require(row["input"]==inp and sel["ref_anchors"]==ANCHORS and sel["query_cells"]==ids
            and sel["selector_id"]==donors[a] and sel["support_view_id"]==rid and sel["selection_sha"]==sig
            and sel["support"]==row["support"]==SUP[b] and sel["query_pixels"]==data["query_pixels"]
            and sel["template_sha256"]==template and sel["pos_sha256"]==pos and sel["endpoint"]==end
            and sel["comparison"]==("off" if model=="ad" else "absent"), "physical input")
    r,ri,z,zi = sel["row_hashes"]
    source = sel["ref_pixels"],sel["ref_z"],r
    require(bank.setdefault(rid,source)==source and ri==ANCHOR_HASH and zi==tensor_digest(torch.tensor(ids))
            and query.setdefault("full",sel["query_z"])==sel["query_z"]
            and query.setdefault(tuple(ids),z)==z and embeds.setdefault((tuple(ids),rid),sel["embeds_sha256"])==sel["embeds_sha256"]
            and all(len(h)==64 for h in (*source,z,sel["query_z"],sel["embeds_sha256"])), "rows changed")
    if model=="qwen":
        require(z==choice["selected_z"] and sel["query_z"]==data["query_z"] and sel["ref_z"]==refs[rid],
                "Qwen row values")
    z = verify_decode(row,q,lm)
    z["budget"] = (64,24)
    return z


def run(source,runs,out,model,selection=None):
    sample = Sample(source.resolve(strict=True))
    out = out.resolve()
    require(not out.exists() and out.parent==sample.run.parent/"summary", "unsafe output")
    donors = allocation(sample)
    pairs = {p["pair_id"]:p for p in sample.pairs}
    index,refs = indexes(sample)
    questions = {q["question_id"]:q for q in sample.questions if q["kind"]=="binary"}
    coords,proof = accepted(sample,model,selection,questions.keys())
    old = parents(sample,model,questions)
    lm = tokenizer(model)
    seen,shards,bank,features = set(),{},{},{}
    preds = defaultdict(dict)
    tables = defaultdict(list)
    counts = Counter()
    for folder in runs:
        batch,path,evidence,local = shard(sample,folder.resolve(strict=True),model,proof)
        shards[str(path)] = evidence
        with path.open() as f:
            for i,p in enumerate(batch):
                pid = p["pair_id"]
                require(pid not in seen, "duplicate pair")
                seen.add(pid)
                for _,item in sample.sides(p):
                    qid = item["view_id"]+"::binary"
                    if not proof:
                        coords[qid] = local.pop(qid)
                    data = coords[qid]
                    verify_selection(sample,p,item,data,donors[pid],index,features)
                    tables["geometry"].extend(geometry(p,item,data))
                    sig = token(data)
                    query,embeds = {},{}
                    for c in CELLS:
                        row = json.loads(next(f))
                        arm = model+"."+c
                        preds[arm][qid] = verify_row(row,questions[qid],model,c,lm,data,sig,donors[pid],
                                                     evidence["meta"],refs,bank,query,embeds)
                        counts[verify_parent(row,model,c,qid,old,i==0)] += 1
                    require(len(set(embeds.values()))==len(embeds), "different inputs have identical embeddings")
            require(not f.read().strip() and not local, "unexpected rows")
    require(seen==pairs.keys() and len(seen)==360 and coords.keys()==questions.keys() and len(coords)==720
            and len(set(features.values()))==len(set(bank.values()))==180
            and counts["new"]==(8640 if model=="qwen" else 10800)
            and counts["replays"]==len(runs)*(8 if model=="qwen" else 2)
            and sum(counts.values())==11520, "incomplete coverage")
    cases = {}
    for arm,answers in sorted(preds.items()):
        a,b = arm.split(".")[1]
        require(answers.keys()==questions.keys(), "missing binary")
        geo = {q["view_id"]:coords[k]["choices"][a]["cells"] for k,q in questions.items()}
        main,cases[arm],products = score.metrics(arm,answers,pairs,sample.items,geo)
        for pid,d in cases[arm].items():
            d.update(batch=pairs[pid]["batch"],selector_id=donors[pid][a],reader_id=donors[pid][b])
        tables["main"].append(main)
        tables["product"].extend(products)
        tables["cases"].extend(cases[arm].values())
    for a in cases:
        for b in cases:
            if a!=b:
                tables["flips"].extend(dict(reference=a,arm=b,**z) for z in score.compare(cases[a],cases[b]))
    out.mkdir(exist_ok=False)
    for name,data in tables.items():
        emit(out/(name+".csv"),data)
    if not proof:
        with (out/"selection.jsonl").open("x") as f:
            for qid in sorted(coords):
                f.write(json.dumps(coords[qid],sort_keys=True,allow_nan=False)+"\n")
    write_json(out/"audit.json",dict(schema="e002/camera-checked-v1",n=len(pairs),manifest=sample.manifest_sha256,
        source=str(sample.run),model=model,counts=dict(counts),arms=list(cases),shards=shards,
        parents=PARENTS[model],cache=CACHE,selection=proof,sha={f.name:digest(f) for f in out.iterdir()},
        checker=digest(__file__),scorer=digest(score.__file__),
        note="Pooled thresholds only. Wrong-camera H24 and AD feature values attested by worker."))
    print(out,dict(counts))


if __name__=="__main__":
    run(**worker.arguments(check=True))
