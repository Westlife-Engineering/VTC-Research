"""J7 physical assignments, accepted parent answers and Qwen selection evidence."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import torch

from .config import digest
from .inc_cross import cache_data
from .inc_source_swap import allocation as j5, read, require
from .runlog import tensor_digest
from .signals import topk_stable

SOURCE = "b6bcb14f8cca54be59ebecdb64ce914bf377cbe2de8ae68b2a25d7ad5f10283e"
SUP = dict(a="R1", b="R1", c="R2", d="R2")
CELLS = tuple(i+j for i in SUP for j in SUP)
PARENTS = {
    "qwen": ["cross.json", "9b69c03d82c4b4cf1514aa8cde4f73eaf4f96fb939751b5c6e6368ba9507a56d"],
    "ad": ["ablate/audit.json", "4f7766d38d71c8dc92852ab871bf1e6cdb414fd16fa71222979363efb07bafc7"],
}
ARMS = {"qwen": {"late24.avg64.s"+SUP[i][1]+"r"+SUP[j][1]:i+j for i in "ac" for j in "ac"},
        "ad": {"ad-h24-nocmp":"aa"}}


def allocation(sample):
    """The same physical support object seen from a neighbouring J5 camera."""
    donors = j5(sample.pairs)
    bank = {(r["product"], r["camera"], r["label"]):k for k,r in sample.support_rows.items()}
    result = {}
    for p in sample.pairs:
        pid = p["pair_id"]
        d = donors[pid]
        shifted = sample.support_rows[d["01"]]["camera"]
        result[pid] = dict(a=d["r1"], b=bank[p["product"], shifted, "R1"], c=d["00"], d=d["01"])
    verify_map(sample, result)
    return result


def verify_map(sample, donors):
    counts = defaultdict(Counter)
    for p in sample.pairs:
        arms = donors[p["pair_id"]]
        require(set(arms)==set(SUP) and len(set(arms.values()))==4
                and (arms["a"],arms["c"])==(p["support"]["R1"],p["support"]["R2"]), "bad endpoints")
        obj = {}
        for a,rid in arms.items():
            r = sample.support_rows[rid]
            step = {"expand_1":1,"expand_2":-1}[p["batch"]] if a in "bd" else 0
            delta = int(r["camera"][1:])-int(p["camera"][1:])
            require(r["view_id"]==rid and r["product"]==p["product"] and r["visibility"]=="normal"
                    and r["label"]==SUP[a] and (delta-step)%5==0
                    and obj.setdefault(SUP[a],r["object_id"])==r["object_id"], "camera or object changed")
            counts[p["batch"],a][rid] += 1
        require(len(set(obj.values()))==2, "same normal object")
    require(len(donors)==360 and len(counts)==8 and
            all(len(t)==90 and set(t.values())=={2} for t in counts.values()), "donor coverage")


def parents(sample, model, qids):
    name,sha = PARENTS[model]
    root = sample.run.parent
    audit = root/"summary"/name
    require(sample.manifest_sha256==SOURCE and digest(audit)==sha, "J1/L6 parent audit")
    a = read(audit)
    if model=="qwen":
        require(a["pairs"]==360 and a["binary_records"]==5760, "J1 size")
        files = [(Path(t["shard"])/"answers/cross.jsonl",t["answer_sha"],t["metadata_sha"]) for t in a["shards"]]
    else:
        require(a["manifest"]==SOURCE and a["source"]==str(sample.run) and a["n"]==360, "L6 source")
        files = [(Path(k),t["sha256"],t["meta"]) for k,t in a["shards"].items()]
    found = {}
    for file,h,fp in files:
        require(file.resolve()==file and file.parents[3]==root/"work" and digest(file)==h, "parent changed")
        with file.open("rb") as f:
            for line,raw in enumerate(f,1):
                if b"::binary" not in raw or not any(k.encode() in raw for k in ARMS[model]):
                    continue
                r = json.loads(raw)
                qid,arm = r["question_id"],r["arm"]
                if qid not in qids or arm not in ARMS[model]:
                    continue
                c = ARMS[model][arm]
                require((c,qid) not in found and r["key"]==[arm,"base",qid] and r["fingerprint"]==fp
                        and r["status"]=="passed" and r["answer"]["decode_ok"] and r["support"]==SUP[c[1]]
                        and r["asked_id"]==qid and r["kind"]=="binary", "bad endpoint")
                found[c,qid] = r,dict(path=str(file),line=line,sha256=h,key=r["key"],fingerprint=fp)
    require(found.keys()=={(c,q) for c in ARMS[model].values() for q in qids}, "missing endpoints")
    return found


def endpoint(model, parent, sel):
    old = parent["selection"]
    require(all(old[k]==sel[k] for k in ("ref_anchors","query_cells","template_sha256","pos_sha256",
                                         "support","support_view_id")), "parent layout")
    if model=="qwen":
        require(old["row_hashes"]==sel["row_hashes"] and
                parent["caches"][parent["selection_support"]]["support_view_id"]==sel["selector_id"],
                "J1 selection or LLM input")
    else:
        require(old["comparison"]=="off" and old["raw_hashes"]==sel["row_hashes"][::2] and
                all(old[k]==sel[k] for k in ("endpoint","query_pixels","ref_pixels","embeds_sha256")),
                "L6 selection or LLM input")


def cached(sample, pair, item, index):
    data,info = cache_data(sample,pair,item,"cpu")
    scores = {}
    for a in "ac":
        s = SUP[a]
        row = index[s,item["view_id"]]
        f = data[s]
        require(info[s]["source_hash"]==row["file"] and row["support"]==pair["support"][s]
                and row["pixels"]==info[s]["pixels"] and row["ref_z"]==f["ref_z"], "cache changed")
        scores[a] = f["dev"][f["taps"].index(24)]
    return data["R1"]["z"],scores


def ranking(dev):
    require(dev.shape==(576,) and dev.dtype==torch.float32, "H24 deviation")
    order = topk_stable(dev,24)
    return dict(dev=dev.tolist(),order=order,cells=sorted(order))


def token(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def accepted(sample, model, selection, qids):
    """AD consumes a checked coordinate table, never the Qwen answer records."""
    if model=="qwen":
        require(selection is None, "Qwen generates its own selection")
        return {},None
    require(model=="ad" and selection is not None, "missing Qwen selection")
    folder = selection.resolve(strict=True)
    path = folder/"selection.jsonl"
    audit = folder/"audit.json"
    require(folder.parent==sample.run.parent/"summary" and path.resolve()==path and audit.resolve()==audit,
            "selection outside run")
    data = read(audit)
    sha = digest(path)
    require(data["schema"]=="e002/camera-checked-v1" and data["source"]==str(sample.run)
            and data["manifest"]==SOURCE==sample.manifest_sha256 and data["n"]==360 and data["model"]=="qwen"
            and data["arms"]==["qwen."+c for c in CELLS] and data["sha"][path.name]==sha
            and data["counts"]["new"]==8640 and data["parents"]==PARENTS["qwen"], "unchecked coordinate table")
    wanted = {q["question_id"] for q in sample.questions if q["kind"]=="binary"}
    result = {}
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            qid = row["qid"]
            require(qid in wanted, "duplicate or foreign selection")
            wanted.remove(qid)
            if qid in qids:
                result[qid] = row
    require(not wanted and result.keys()==qids, "incomplete coordinate table")
    return result,dict(path=str(folder),file=sha,audit=digest(audit))
