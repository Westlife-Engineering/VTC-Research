"""CPU acceptance for J8. Rebuild menu, template, positions and four input layouts.

The source of each visual value is checked against the accepted DD or SS
row hashes for the same image. This does not run a vision tower on CPU.
"""
from collections import Counter
from functools import lru_cache
import json

import numpy as np
import torch

from . import inc_label_grid as worker, inc_counterpart_check as j4, inc_score
from .cohort import Sample
from .config import digest
from .inc_camera_inputs import token
from .inc_label_inputs import (ARMS, MENUS, PARENTS, body_hash, endpoint, first_replays,
                               inputs, matching, parents, read, require)
from .inc_parent import emit
from .inc_relay import selected
from .questions import DEFECT_LABELS, NONE
from .runlog import tensor_digest, write_json


@lru_cache(maxsize=500)
def template(lm,model,body):
    width = 676 if model=="ad" else 576
    ids = lm.ids_for(lm.template(body),[width,width])
    text = ids.numel()-2*width
    spans = lm.text_spans(ids,body)
    return tensor_digest(ids),width,text,len(spans.stem),len(spans.options)


def layout(lm,model,q,arm,cells):
    ids,width,text,stem,opts = template(lm,model,q["body"])
    anchors = list(range(576)) if arm[0]=="D" else [i*72+j*3 for i in range(8) for j in range(8)]
    query = list(range(576)) if arm[1]=="D" else cells
    pos = j4.positions(anchors,query,text,model=="ad")
    sel = dict(ref_anchors=anchors,query_cells=query,template_sha256=ids,pos_sha256=tensor_digest(pos),
               endpoint=int(pos.max()))
    inp = dict(rows_ref=len(anchors),rows_query=len(query),text_tokens=text,stem_tokens=stem,
               option_tokens=opts,length=text+len(anchors)+len(query),
               query_index="all" if arm[1]=="D" else [17+width+i for i in query])
    return sel,inp


def semantic(z,code):
    # J4 rank1 compares the paired visible code against the other seven,
    # even for a normal image. Actual N correctness always tests none.
    row = j4.semantic(z,code)
    scores = {z["menu"][letter]:v for letter,v in z["scores"].items()}
    none = scores.pop(NONE)
    norm = float(np.logaddexp.reduce(list(scores.values())))
    vals = {"logp_"+k:scores[k]-norm for k in sorted(DEFECT_LABELS)}
    require(abs(sum(np.exp(list(vals.values())))-1)<1e-10 and row["gate"]==max(scores.values())-none,
            "conditional scores")
    return dict({k:row[k] for k in ("actual","letter","correct","invalid","forced","rank1","forced_tie",
                                   "bf16_tie","library_changed","library","gate")},**vals)


def shard(sample,folder,proof):
    root = sample.run.parent
    wave = folder.parent.name
    require(folder.parents[1]==root/"work", "foreign run")
    split = folder/"pairs.json"
    batch = selected(sample,split)
    meta = folder/"provenance/label-grid.json"
    m,fp = read(meta),digest(meta)
    model = m["model"]
    cfg = root/f"config/{wave}.queue.json"
    snap = root/f"provenance/{wave}/source.json"
    files,queue = read(snap)["files"],read(cfg)
    job, = [j for j in queue["jobs"] if j["run"]==str(folder)]
    cmd = ["e002.inc_label_grid","--source",str(sample.run),"--pairs",str(split),"--model",model]
    latest = read(folder/"logs/latest.json")
    end = json.loads((folder/"logs/timing.jsonl").read_text().splitlines()[-1])
    path = folder/"answers/label-grid.jsonl"
    sha = digest(path)
    require(queue["stage"]==wave and queue["run"]==str(root) and queue["source_hash"]==digest(snap)
            and job["cmd"]==cmd==latest["argv"][-len(cmd):] and job["name"]==folder.name==latest["name"]
            and latest["passed"] and latest["code"]==0 and latest["stage"]==wave
            and job["n"]==len(batch) and job["pairs_sha256"]==m["pairs_sha"]
            and job["data_sha256"]==sample.manifest_sha256 and model in PARENTS
            and m==worker.metadata(sample,split,model,proof) and all(files[k]==v for k,v in m["files"].items())
            and end["event"]=="end" and end["status"]=="passed" and end["fingerprint"]==fp
            and end["notes"]==dict(expected=16*len(batch),answers_sha=sha,selection_sha=proof["file"]),
            "shard provenance or completion")
    return model,batch,path,dict(source=digest(snap),queue=digest(cfg),meta=fp,pairs_sha=digest(split),
                                model=model,rows=16*len(batch),sha256=sha)


def expected_hashes(old,model,arm,qid,sel,data):
    def hashes(side):
        s = old[side*2,"base",qid][0]["selection"]
        require(s["source_hash"]==data["choices"]["a"]["cache"], "wrong selector cache")
        if model=="ad":
            return s["raw_hashes"]
        return s["row_hashes"][::2]

    ref,query = hashes(arm[0])[0],hashes(arm[1])[1]
    if model=="qwen":
        require(query==(data["query_z"] if arm[1]=="D" else data["choices"]["a"]["selected_z"]),
                "query values differ from J7")
    return [ref,tensor_digest(torch.tensor(sel["ref_anchors"])),query,tensor_digest(torch.tensor(sel["query_cells"]))]


def verify(row,model,key,questions,lm,p,old,first,donor,data,fp):
    arm,m,qid = key
    q = questions[m]
    a = data["choices"]["a"]
    rid = p["support"]["R1"]
    cells = a["cells"]
    require(a["donor"]==rid and data["qid"]==q["view_id"]+"::binary"
            and cells==sorted(sorted(range(576),key=lambda i:(-a["dev"][i],i))[:24]), "wrong J7 assignment")
    sel,inp = layout(lm,model,q,arm,cells)
    sel.update(menu_pair_id=donor,support="R1",support_view_id=rid,selector_sha=token(data),
               query_pixels=data["query_pixels"],comparison="off" if model=="ad" else "absent",
               row_hashes=expected_hashes(old,model,arm,qid,sel,data))
    s = row["selection"]
    require(row["key"]==list(key) and row["test"]=="inc-label-grid" and row["model"]==model
            and row["variant"]==m and row["arm"]==arm and row["question_id"]==qid
            and row["asked_id"]==q.get("asked_id",qid) and row["body_sha256"]==body_hash(q)
            and row["fingerprint"]==fp and row["support"]=="R1" and row["status"]=="passed"
            and row["input"]==inp and row["seconds"]>=0 and all(s[k]==v for k,v in sel.items())
            and all(row[k]==q[k] for k in ("small_batch","defect_code","kind"))
            and len(s["embeds_sha256"])==64, "J8 row identity or physical inputs")
    prev,link = matching(old,key,q)
    replay = prev is not None and first[arm,m]==p["pair_id"]
    require(row["parent"]==link and row["replay"]==replay, "parent link or replay policy")
    if arm in ("DD","SS"):
        endpoint(model,s,prev or old[arm,"base",qid][0],prev is not None)
    if prev is not None:
        require(all(row[k]==prev[k] for k in ("input","answer","scores","margin","body_sha256")),
                "parent answer changed")
    if prev is not None and not replay:
        require(row["reused_from"]==prev["key"] and row["seconds"]==0, "missing reuse")
    else:
        require("reused_from" not in row, "unexpected reuse")
    # inc_score.join applies reordered itself when variant is shift.
    return j4.answer(row,lm,questions["base"])


def run(source,runs,out):
    sample = Sample(source.resolve(strict=True))
    out = out.resolve()
    require(not out.exists() and out.parent==sample.run.parent/"summary", "unsafe output")
    donors,qs,coords,proof = inputs(sample)
    old = {m:parents(sample,m) for m in PARENTS}
    lms = {m:j4.tokenizer(m) for m in PARENTS}
    missing = {m:set(donors) for m in PARENTS}
    counts = {m:Counter() for m in PARENTS}
    shards,rows,refs = {},[],{}
    for folder in runs:
        model,batch,path,evidence = shard(sample,folder.resolve(strict=True),proof)
        first = first_replays(batch,qs,old[model])
        evidence["first"] = {".".join(k):v for k,v in first.items()}
        shards[str(path)] = evidence
        with path.open() as f:
            line = 0
            for p in batch:
                pid,rid = p["pair_id"],p["support"]["R1"]
                require(pid in missing[model], "duplicate pair")
                missing[model].remove(pid)
                v = sample.items[p["visible"]["view_id"]]
                code = v["defect_code"]
                cov = np.asarray(v["coverage"],float).ravel()
                require(cov.shape==(576,) and np.isfinite(cov).all() and cov.min()>=0 and cov.sum()>0, "coverage")
                for side,item in sample.sides(p):
                    qid = item["view_id"]+"::type"
                    data = coords[item["view_id"]+"::binary"]
                    embeds = set()
                    for m,q in qs[qid].items():
                        donor = donors[pid]
                        src, = [t for t in sample.by_pair[donor] if t["kind"]=="type" and t["role"]=="normal"]
                        order = list(src["menu"].values())
                        require(list(q["menu"].values())==(order if m=="base" else order[1:]+order[:1])
                                and q["menu"][q["truth_letter"]]==q["truth_semantic"]==(code if side=="visible" else NONE),
                                "common menu or truth")
                        for arm in ARMS:
                            line += 1
                            r = json.loads(next(f))
                            z = verify(r,model,(arm,m,qid),qs[qid],lms[model],p,old[model],first,
                                       donor,data,evidence["meta"])
                            s = r["selection"]
                            require(refs.setdefault(rid,s["ref_pixels"])==s["ref_pixels"], "changed support")
                            embeds.add(s["embeds_sha256"])
                            reused = "reused_from" in r
                            counts[model]["replays" if r["replay"] else "reused" if reused else "new"] += 1
                            rows.append(dict(arm=arm,model=model,menu=m,role=side[0].upper(),product=p["product"],
                                camera=p["camera"],pair_id=pid,batch=p["batch"],code=code,bin=v["area_bin"],
                                question_id=qid,menu_pair_id=donor,truth=q["truth_semantic"],truth_letter=q["truth_letter"],
                                coverage=float(cov[s["query_cells"]].sum()/cov.sum()) if side=="visible" else None,
                                path=str(path),line=line,replay=int(r["replay"]),reused=int(reused),**semantic(z,code)))
                    require(len(embeds)==8, "identical embeddings for distinct inputs")
            require(not f.read().strip(), "extra rows")
    require(not any(missing.values()) and len(rows)==11520 and len(set(refs.values()))==90
            and counts["qwen"]["new"]==5220 and counts["ad"]["new"]==5400, "incomplete grid")
    out.mkdir(exist_ok=False)
    emit(out/"cases.csv",rows)
    write_json(out/"audit.json",dict(schema="e002/label-grid-checked-v1",source=str(sample.run),
        manifest=sample.manifest_sha256,selection=proof,parents=PARENTS,shards=shards,arms=list(ARMS),
        menus=list(MENUS),rows=len(rows),counts=counts,checker=digest(__file__),scorer=digest(inc_score.__file__),
        decode_check=digest(j4.__file__),sha={"cases.csv":digest(out/"cases.csv")},
        note="logp columns condition on eight specific options. N rank1 uses the matched V code only as a control."))
    print(out,len(rows),counts)


if __name__=="__main__":
    run(**worker.arguments(check=True))
