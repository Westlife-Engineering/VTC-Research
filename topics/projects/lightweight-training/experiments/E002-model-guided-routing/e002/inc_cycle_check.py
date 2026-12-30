"""O4 CPU acceptance of the eight native binary read orders on X.

Rebuild the 12 consensus rows from locked features, verify all masks and
positions, reconcile every generation, and compare hooked R with a physical
reversal. KV and full embedding hashes are worker attestations.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
from io import BytesIO
import json
import math
from pathlib import Path
import re
import shlex
import sys

import torch

from . import inc_gain_check as gain, inc_score
from .cohort import SIDES, view_key
from .config import digest
from .features import TAPS
from .inc_account import table, verify_source
from .inc_cascade import X_MANIFEST
from .inc_cascade_check import jobs, load
from .inc_fuse import read, require, sha
from .inc_source_swap_check import tokenizer
from .runlog import tensor_digest, write_json

ORDERS = dict(F="F"*28, R="R"*28, FR="FR"*14, RF="RF"*14, F14R14="F"*14+"R"*14,
              R14F14="R"*14+"F"*14, mask="F"*28, cut="F"*28)
SLOTS = list(range(33,45))  # 15 text + 16 reference + 2 delimiters
PARENT, LOCK = gain.PARENTS["qwen"]
HASH = re.compile("[0-9a-f]{64}")


def parents(root, questions, scores, hashes):
    path = root/"summary"/PARENT/"audit.json"
    meta = load(path,hashes)
    require(hashes[str(path)] == LOCK and meta["manifest"] == X_MANIFEST
            and meta["source"] == str(root/"dataset") and meta["n"] == 360, "short parent audit")
    result = {}
    for filename,proof in meta["shards"].items():
        src = Path(filename)
        require(src.resolve() == src and src.parents[3] == root/"work", "parent location")
        data = read(src,hashes)
        require(hashes[filename] == proof["sha256"], "parent answer hash")
        for line,b in enumerate(data.splitlines(),1):
            if b"::binary" not in b or b'"core12.pool"' not in b:
                continue
            z = json.loads(b)
            s,key = z["support"],z["question_id"]
            variant = "base" if s=="R1" else "r2"
            require(s in gain.SUPPORTS and z["arm"]=="core12.pool" and z["variant"]==variant
                    and z["key"]==["core12.pool",variant,key] and key==z["asked_id"]
                    and (s,key) not in result and inc_score.join(z,questions[key])["m"]==scores[s,"all28",key],
                    "parent identity or score")
            loc = dict(path=filename,sha256=proof["sha256"],line=line,key=z["key"],fingerprint=z["fingerprint"])
            result[s,key] = z,loc
    require(len(result)==2*len(questions), "parent coverage")
    return result


def endpoint(root, old, q, rid, score, lm, hashes):
    """Rebuild from the original support-specific cached H16/H24 and z."""
    s,view = old["support"],q["view_id"]
    a = old["selection"]
    path = root/"cache"/("features" if s=="R1" else "features-r2")/"qwen"/(view_key(view)+".pt")
    raw = read(path,hashes)
    require(str(path)==a["source"] and hashes[str(path)]==a["source_hash"], "feature provenance")
    f = torch.load(BytesIO(raw),map_location="cpu",weights_only=True)
    require(f["support"]==a["support"]==s and f["support_view_id"]==a["support_view_id"]==rid
            and f["view_id"]==view and f["manifest"]==X_MANIFEST and tuple(f["taps"])==TAPS
            and f["z"].shape==(576,3584) and f["z"].dtype==torch.bfloat16, "feature identity")
    i,j = TAPS.index(16),TAPS.index(24)
    choices,g = gain.geometry(dict(dev16=f["dev"][i],dev24=f["dev"][j],cos16=f["top5_cos"][i,:,0]))
    cells = choices["all28"]
    inp,ids,pos,end = gain.coordinates(lm,"qwen",q["body"],tuple(cells))
    rows = [a["row_hashes"][0],tensor_digest(torch.tensor(gain.POOL)),
            tensor_digest(f["z"][cells]),tensor_digest(torch.tensor(cells))]
    require(score==g and old["input"]==inp and a["query_cells"]==cells and a["ref_anchors"]==gain.POOL
            and a["row_hashes"]==rows and a["template_sha256"]==ids and a["pos_sha256"]==pos
            and q["prefix"]==lm.prefix, "parent pack or score")
    return dict(support=s,support_view_id=rid,query_cells=cells,ref_anchors=gain.POOL,row_hashes=rows,
                template_sha256=ids,pos_sha256=pos,endpoint=end,g16=g)


@lru_cache(maxsize=32)
def mask_hash(length, arm):
    if arm not in ("mask","cut"):
        return None
    mask = torch.full((length,length),-torch.inf,dtype=torch.bfloat16).triu(1)
    if arm=="cut":
        for i in SLOTS:
            mask[i,SLOTS[0]:i] = -torch.inf
    return tensor_digest(mask)


@lru_cache(maxsize=64)
def decode_position(t):
    return tensor_digest(torch.full((3,1,1),t,dtype=torch.long))


def trace(t, arm, length, pos, end, steps, physical=False):
    order = ORDERS[arm]
    changed = t["changed"]
    require(t["order"]==order and t["query_rows"]==SLOTS and t["mask_sha256"]==mask_hash(length,arm)
            and len(changed)==28 and len(t["steps"])==steps, "order, mask or step coverage")
    for n,d in zip(changed,order,strict=True):
        require(type(n) is int and (n==0 if physical or d=="F" else n in range(2,13,2)), "hidden row permutations")
    kv = []
    for i,step in enumerate(t["steps"]):
        require(step["cache_position"]==(list(range(length)) if i==0 else [length+i-1])
                and step["position_sha256"]==(pos if i==0 else decode_position(end+i))
                and step["cache_lengths"]==[length+i]*28 and HASH.fullmatch(step["kv_sha256"]),
                "decode position or layer cache")
        kv.append(step["kv_sha256"])
    return kv


def check_origin(row, old, loc, first, reverse):
    arm = row["arm"]
    a = row["selection"]
    replay, reused = arm=="F" and first, arm=="F" and not first
    require(row["parent"]==loc and row["replay"] is replay and row.get("reused_from")==(
                old["key"] if reused else None) and (row["trace"] is None)==reused
            and (row["physical"] is not None)==(arm=="R" and first), "reuse or replay identity")
    if arm=="F":
        require(all(row[k]==old[k] for k in ("answer","scores","margin")), "F endpoint")
    if reused:
        require(row["seconds"]==0., "reuse time")
        return "reused",None
    require(0<=row["seconds"]<math.inf, "generation time")
    length,steps,end = row["input"]["length"],row["answer"]["steps"],a["endpoint"]
    kv = trace(row["trace"],arm,length,a["pos_sha256"],end,steps)
    p = row["physical"]
    if p is not None:
        info,_,pos,endpoint = reverse
        require(p["input"]==info and p["pos_sha256"]==pos and endpoint==end and pos!=a["pos_sha256"]
                and HASH.fullmatch(p["embeds_sha256"]) and p["embeds_sha256"]!=a["embeds_sha256"]
                and 0<=p["seconds"]<math.inf and all(p[k]==row[k] for k in ("answer","scores","margin"))
                and kv==trace(p["trace"],arm,length,pos,end,steps,physical=True), "physical R replay")
    return ("replays" if replay else "new"),kv[0]


def shard(root,folder,part,s,files,cmd,hashes):
    from .inc_cycle import FILES

    meta = folder/"provenance/cycle.json"
    data = load(meta,hashes)
    fp = hashes[str(meta)]
    args = {"--source":str(root/"dataset"),"--pairs":str(folder/"pairs.json"),"--support":s}
    require(len(cmd)==7 and dict(zip(cmd[1::2],cmd[2::2],strict=True))==args, "command")
    require(data==dict(schema="e002/cycle-v1",source=str(root/"dataset"),manifest=X_MANIFEST,
                pairs_sha=hashes[args["--pairs"]],model="qwen",support=s,arms=list(ORDERS),parent_sha=LOCK,
                files={f:files[f] for f in FILES}), "shard metadata")
    logs = folder/"logs"
    worker = load(logs/"latest.json",hashes)
    attempt = worker["attempt"]
    require(worker["code"]==0 and worker["seen"] and worker["reason"] is None and worker["peak_mib"]>=10000
            and worker==load(logs/(attempt+".json"),hashes)
            and Path(worker["log"]).resolve()==logs/(attempt+".log"), "worker completion")
    start,end = map(json.loads,read(logs/"timing.jsonl",hashes).splitlines()[-2:])
    path = folder/"answers/cycle.jsonl"
    raw = read(path,hashes)
    n = len(part)*2*len(ORDERS)
    counts = end["counts"]
    require(n>0 and start["event"]=="start" and end["event"]=="end" and end["status"]=="passed"
            and all(z["name"]=="inc-cycle" and z["fingerprint"]==fp and z["pid"]==worker["pid"]
                    and z["counts"]["pairs"]==len(part) and z["counts"]["previous"]==counts["previous"]
                    for z in (start,end))
            and start["gpus"]==[worker["uuid"]] and worker["start"]<=start["epoch"]<=end["epoch"]<=worker["end"]
            and counts["previous"]+counts.get("records",0)==n and 0<=counts["previous"]<=n
            and counts["ref_vision"]==len(part) and counts["query_vision"]==2*len(part)
            and end["notes"]==dict(expected=n,answers_sha=hashes[str(path)]), "ledger")
    return fp,counts,raw


def records(root,hashes,raw,part,s,fp,counts,lm,pairs,qs,scores,old):
    lines = raw.splitlines()
    require(len(lines)==len(part)*2*len(ORDERS), "row coverage")
    stream = enumerate(lines,1)
    variant = "base" if s=="R1" else "r2"
    actual = Counter()
    for i,pid in enumerate(part):
        p = pairs[pid]
        rid = p["support"][s]
        for role in SIDES:
            view = p[role]["view_id"]
            key = view+"::binary"
            q = qs[key]
            parent,loc = old[s,key]
            base = endpoint(root,parent,q,rid,scores[s,"g16",key],lm,hashes)
            reverse = gain.coordinates(lm,"qwen",q["body"],tuple(reversed(base["query_cells"]))) if i==0 else None
            observed,embeds = {},set()
            for arm in ORDERS:
                line,b = next(stream)
                z = json.loads(b)
                a = z["selection"]
                require(z["test"]=="inc-cycle" and z["status"]=="passed" and z["fingerprint"]==fp
                        and z["key"]==[arm,variant,key] and z["arm"]==arm and z["variant"]==variant
                        and z["question_id"]==z["asked_id"]==key and z["support"]==s and z["model"]=="qwen"
                        and all(z[k]==q[k] for k in ("small_batch","defect_code")), "identity or order")
                require(z["input"]==parent["input"] and all(a[k]==v for k,v in base.items())
                        and HASH.fullmatch(a["embeds_sha256"]), "changed input")
                embeds.add(a["embeds_sha256"])
                value = gain.decode(z,q,lm)
                origin,kv = check_origin(z,parent,loc,i==0,reverse)
                if kv is not None:
                    observed[arm] = kv
                physical = int(z["physical"] is not None)
                if line>counts["previous"]:
                    if origin=="reused":
                        actual.update(reused=1)
                    else:
                        actual.update(generations=1+physical,replays=int(origin=="replays")+physical,
                                      generated_tokens=value["steps"]*(1+physical))
                yield dict(pair_id=pid,view_id=view,question_id=key,product=p["product"],camera=p["camera"],
                           batch=p["batch"],role=role,support=s,support_view_id=rid,arm=arm,g16=base["g16"],
                           area_bin=q["area_bin"],defect_code=q["defect_code"],logp_yes=z["scores"]["Yes"],
                           logp_no=z["scores"]["No"],**value,rows_query=12,rows_ref=16,origin=origin,
                           physical=physical,embeds_sha256=a["embeds_sha256"],pos_sha256=a["pos_sha256"],
                           prefill_kv_sha256=kv,line=line,row_sha256=sha(b))
            require(len(embeds)==1 and observed.pop("mask")!=observed.pop("cut")
                    and len(set(observed.values()))==len(observed), "input drift or inert intervention")
    require(all(actual[k]==counts.get(k,0) for k in ("generations","replays","generated_tokens","reused")),
            "generation counts")


def run(root,stage,out):
    root,out = root.resolve(strict=True),out.resolve()
    require(__debug__ and out.parent==root/"summary" and not out.exists()
            and re.fullmatch("[a-zA-Z0-9_-]+",stage), "unsafe output, stage or optimized mode")
    hashes = {}
    pairs,qs,scores = gain.baseline(root,hashes)
    spec = load(root/f"config/{stage}.queue.json",hashes)
    snap = verify_source(root,stage,spec)
    hashes[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    old = parents(root,qs,scores,hashes)
    lm = tokenizer("qwen")
    rows,seen,shards = [],set(),{}
    counts = Counter()
    for folder,part,s,files,cmd in jobs(root,stage,X_MANIFEST,hashes,"e002.inc_cycle"):
        fp,ledger,raw = shard(root,folder,part,s,files,cmd,hashes)
        for pid in part:
            require(pid in pairs and (s,pid) not in seen, "duplicate shard member")
            seen.add((s,pid))
        path = folder/"answers/cycle.jsonl"
        shards[str(path)] = dict(sha256=hashes[str(path)],meta=fp,support=s,counts=ledger)
        for z in records(root,hashes,raw,part,s,fp,ledger,lm,pairs,qs,scores,old):
            counts[z["origin"]]+=1
            counts["physical"]+=z["physical"]
            rows.append(dict(z,shard=folder.name))
    require(len(seen)==2*len(pairs) and len(rows)==11520 and counts["new"]==10080
            and counts["replays"]==counts["physical"]==2*len(shards)
            and counts["replays"]+counts["reused"]==1440, "stage coverage")
    # Logical totals across accepted rows include the previous prefix of a resumed shard.
    totals = dict(generations=counts["new"]+counts["replays"]+counts["physical"],
                  replays=counts["replays"]+counts["physical"],reused=counts["reused"],
                  generated_tokens=sum(z["steps"]*(1+z["physical"]) for z in rows if z["origin"]!="reused"))
    out.mkdir(exist_ok=False)
    table(out/"cases.csv",rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=X_MANIFEST,n=len(pairs),
        source=str(root/"dataset"),stage=stage,counts=dict(counts),totals=totals,inputs=hashes,shards=shards,parent=LOCK,
        sha={"cases.csv":digest(out/"cases.csv")},module=digest(__file__),scorer=digest(inc_score.__file__),
        gain_check=digest(gain.__file__),orders=ORDERS,
        scope="X binary, pooled reference 16 and consensus 12. Replays count F, physical counts extra R "
              "generations. No CPU model forward. Embeddings and KV are worker attestations."))
    print(out,len(rows),dict(counts),totals)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--stage",default="cycle01")
    parser.add_argument("--out",type=Path,required=True)
    run(**vars(parser.parse_args()))
