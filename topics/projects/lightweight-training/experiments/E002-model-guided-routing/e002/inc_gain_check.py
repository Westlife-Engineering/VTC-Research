"""N7 CPU acceptance. Join every answer to original X records and physical gain inputs.

The worker attests new feature and row bytes. This checker never loads model
weights. It recomputes selections, positions, score readings and reuse from
the raw records and checks the 00 endpoints against two earlier audits.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import shlex
import sys

import numpy as np
import torch

from . import inc_gain_input, inc_score
from .config import NO, YES, digest
from .inc_account import table
from .inc_cascade import X_INPUTS, X_MANIFEST
from .inc_cascade_check import jobs, load
from .inc_fuse import cohort, read, require, sha
from .inc_source_swap_check import layout, tokenizer, verify_decode
from .lm import TOP
from .runlog import tensor_digest, write_json

SUPPORTS = ("R1", "R2")
CELLS = ("00", "10", "01", "11")
MODELS = {"qwen": ("all28", "global", "full"), "ad": ("ad",)}
NATIVE = {"core12.pool": "all28", "q16.pool": "global", "full.full": "full"}
AD = {"ad.r1": "R1", "ad.00": "R2"}
PARENTS = {
    "qwen": ("short", "0e56b7539fb0f89949d94c0945406d843ec86d55aa58a32680a32d9c3d7ed264"),
    "ad": ("source-swap", "9f6a9b589fdb63b89c7a3445a0743eef0297e1dd409c1591d2301341b729ea13"),
}
ALL = list(range(576))
POOL = [24*y+x for y in range(0,24,6) for x in range(0,24,6)]


def baseline(root, hashes):
    """Use the same frozen two-support X table as the original calibration."""
    data = root/"dataset/data"
    pairs, groups, manifest = cohort(data, hashes)
    require(manifest == X_MANIFEST and len(groups) == 2*len(pairs) == 720, "X cohort")
    locked = {name:h for h,name in (s.split() for s in read(data/"MANIFEST.sha256",hashes).decode().splitlines())}
    raw = read(data/"questions.jsonl",hashes)
    require(sha(raw) == locked["questions.jsonl"], "X questions")
    qs = {}
    for q in map(json.loads, raw.splitlines()):
        if q["kind"] != "binary":
            continue
        key = q["question_id"]
        pair = pairs[q["pair_id"]]
        require(key == q["view_id"]+"::binary" and key not in qs and q["role"] in ("normal","visible")
                and pair[q["role"]]["view_id"] == q["view_id"] and q["product"] == pair["product"]
                and q["camera"] == pair["camera"] and q["truth_letter"] == ("Yes" if q["role"]=="visible" else "No"),
                "binary question identity")
        qs[key] = q
    require(len(qs) == len(groups), "missing X questions")
    frozen = read(root/"summary/geom-frozen/inputs.csv", hashes)
    require(sha(frozen) == X_INPUTS, "original X scores")
    scores = {}
    for r in csv.DictReader(frozen.decode().splitlines()):
        if r["key"] not in (*NATIVE, "g16"):
            continue
        s = r["support"]
        p = pairs[r["pair_id"]]
        require(s in SUPPORTS and p["support"][s] == r["support_view"], "frozen reference")
        for side,col in (("visible","v"),("normal","n")):
            k = s,NATIVE.get(r["key"],"g16"),p[side]["view_id"]+"::binary"
            require(k not in scores and k[2] in qs, "duplicate frozen response")
            scores[k] = float(r[col])
    require(len(scores) == 8*len(qs), "frozen coverage")
    return pairs,qs,scores


def parents(root, qs, scores, hashes):
    result = {}
    for model,(folder,lock) in PARENTS.items():
        audit = root/"summary"/folder/"audit.json"
        meta = load(audit,hashes)
        require(hashes[str(audit)] == lock and meta["manifest"] == X_MANIFEST
                and meta["source"] == str(root/"dataset") and meta["n"] == 360, "parent lock")
        wanted = NATIVE if model == "qwen" else AD
        for path,proof in meta["shards"].items():
            src = Path(path)
            require(src.resolve() == src and src.parents[3] == root/"work", "parent location")
            raw = read(src, hashes)
            require(sha(raw) == proof["sha256"], "parent answers changed")
            for line,b in enumerate(raw.splitlines(),1):
                if b"::binary" not in b:
                    continue
                z = json.loads(b)
                a,s,key = z["arm"],z["support"],z["question_id"]
                if a not in wanted:
                    continue
                route = NATIVE[a] if model == "qwen" else "ad"
                variant = "base" if model == "ad" or s == "R1" else "r2"
                require(s in SUPPORTS and z["key"] == [a,variant,key] and z["variant"] == variant
                        and key == z["asked_id"] and (s,route,key) not in result, "parent key")
                value = inc_score.join(z,qs[key])["m"]
                require((model == "ad" and AD[a] == s) or (model == "qwen" and value == scores[s,route,key]),
                        "parent score or support")
                loc = dict(path=path,sha256=proof["sha256"],line=line,key=z["key"],fingerprint=z["fingerprint"])
                result[s,route,key] = z,loc
    require(len(result) == 8*len(qs), "missing original endpoints")
    return result


def geometry(record):
    """Stable H16-only and consensus ranks. Keep FP32 through rank fusion."""
    d,e,cos = [np.asarray(record[k],dtype=np.float32) for k in ("dev16","dev24","cos16")]
    require(all(x.shape == (576,) and np.isfinite(x).all() for x in (d,e,cos)), "invalid geometry")
    g = np.float32(1.) - cos
    require((d-g).min() >= -.0001 and min(d.min(),e.min(),g.min()) >= -.0001
            and max(d.max(),e.max()) <= 2.0001, "impossible local/global distances")
    def order(x):
        return np.argsort(-x, kind="stable")
    def rank(x):
        result = np.empty(576,dtype=np.float32)
        result[order(x)] = np.arange(576,0,-1,dtype=np.float32) / np.float32(576)
        return result
    agreed = np.sqrt(rank(d)*rank(e))
    cells = dict(all28=sorted(order(agreed)[:12].tolist()),full=ALL)
    cells["global"] = sorted(order(d)[:72].tolist())
    return cells,float(g[order(g)[:4]].astype(np.float64).mean())


@lru_cache(maxsize=4096)
def coordinates(lm,model,body,cells):
    info,ids,pos,end = layout(lm,model,body)
    if len(cells) < 576:
        require(model == "qwen" and len(cells) in (12,72), "short route")
        sent = torch.tensor(cells)
        info = dict(info, rows_ref=16,rows_query=len(cells),query_index=(sent+593).tolist(),
                    length=info["text_tokens"]+16+len(cells))
        def visual(i, first):
            return torch.stack((i*0, i//24, i%24)) + first
        def words(first, n):
            return torch.arange(first, first+n).repeat(3,1)
        xyz = torch.cat((words(0,15),visual(torch.tensor(POOL),15),words(39,2),
                         visual(sent,41),words(65,info["text_tokens"]-17)),1)
        pos = tensor_digest(xyz[:,None])
    return info,ids,pos,end


def decode(row,q,lm):
    tokens,logits = row["answer"]["top"]
    require(len(set(tokens)) == len(tokens) == len(logits) == TOP and all(math.isfinite(x) for x in logits)
            and logits == sorted(logits,reverse=True) and logits[0] > logits[-1], "BF16 top list")
    z = verify_decode(row,q,lm)
    library = {YES:"Yes",NO:"No"}.get(z["library"])
    return dict(m=z["m"],truth=z["letter"],pred=z["pred"],strict=z["strict"],period=z["period"],
                library=library,yes=int(z["pred"]=="Yes"),invalid=int(z["invalid"]),tie=int(z["tie"]),
                changed_tie=int(z["changed_tie"]),correct=int(z["correct"]),first_token=z["first"],
                library_token=z["library"],steps=z["steps"],
                answer_sha256=sha(json.dumps(row["answer"],sort_keys=True,allow_nan=False).encode()))


def check_origin(row, old, locator, prior, first):
    """Every 00 must match its old answer, even for the actual replay."""
    cell = row["variant"]
    sel = row["selection"]
    replay = first and cell == "00"
    same = ("template_sha256","pos_sha256","embeds_sha256")
    alias = next((k for k,r in prior.items() if all(r["selection"][a] == sel[a] for a in same)),None)
    require(row["replay"] == replay and row["alias"] == alias
            and row["parent"] == (locator if cell == "00" else None), "reuse provenance")
    source = None
    if cell == "00":
        source = old
        fields = ["row_hashes","query_cells","ref_anchors","template_sha256","pos_sha256","support","support_view_id"]
        if row["model"] == "ad":
            fields.extend(("embeds_sha256","endpoint","query_pixels","ref_pixels","comparison"))
        require(all(sel[k] == old["selection"][k] for k in fields), "original endpoint changed")
    elif alias is not None:
        source = prior[alias]
        require(source["selection"]["row_hashes"] == sel["row_hashes"], "alias rows differ")
    if source is not None:
        require(all(row[k] == source[k] for k in ("answer","scores","margin","input")), "answer drift")
        if not replay:
            require(row["reused_from"] == source["key"] and row["seconds"] == 0., "reuse source")
            return "aliases" if alias is not None else "reused"
    require("reused_from" not in row and 0 <= row["seconds"] < math.inf, "generation")
    return "replays" if replay else "new"


def physical(sel, model, cell, view, ref, pixels, bank):
    """The same physical image must yield the same tower output in every use."""
    rows = sel["row_hashes"]
    anchors,cells = sel["ref_anchors"],sel["query_cells"]
    require(len(rows)==4 and all(re.fullmatch("[0-9a-f]{64}",x) for x in (*rows,sel["embeds_sha256"]))
            and rows[1] == tensor_digest(torch.tensor(anchors)) and rows[3] == tensor_digest(torch.tensor(cells)),
            "physical row indices")
    for tag,key,bit,i,indices in (("query",view,cell[0],2,cells),("ref",ref,cell[1],0,anchors)):
        px = pixels[key]["sha"+bit]
        features = sel[tag+"_features"]
        require(sel[tag+"_pixels"] == px and set(features) == ({"z"} if model=="ad" else {"h16","h24","z"})
                and all(re.fullmatch("[0-9a-f]{64}",x) for x in features.values())
                and bank.setdefault((model,px),features) == features, "pixels or tower output")
        if indices == ALL:
            require(features["z"] == rows[i], "full raster differs from merger output")
        else:
            signature = model,px,tuple(indices)
            require(bank.setdefault(signature,rows[i]) == rows[i], "identical selection, different rows")


def check_record(z, q, model, s, rid, route, cell, fp, lm, cells, g16, pixels, bank):
    key = q["question_id"]
    require(z["status"]=="passed" and z["test"]=="inc-gain" and z["fingerprint"]==fp
            and z["key"]==[route,cell,key] and z["arm"]==route and z["variant"]==cell
            and z["question_id"]==z["asked_id"]==key and z["model"]==model and z["support"]==s
            and q["prefix"]==lm.prefix and all(z[k]==q[k] for k in ("small_batch","defect_code")),
            "answer identity or order")
    info,ids,pos,end = coordinates(lm,model,q["body"],tuple(cells))
    a = z["selection"]
    require(z["input"]==info and a["template_sha256"]==ids and a["pos_sha256"]==pos and a["endpoint"]==end
            and a["support"]==s and a["support_view_id"]==rid and a["query_cells"]==cells
            and a["ref_anchors"]==(POOL if route in ("all28","global") else ALL)
            and a["comparison"]==("off" if model=="ad" else "absent")
            and a["g16"]==g16 and ((a["geometry"] is not None)==(route=="all28")), "pack or geometry")
    physical(a,model,cell,q["view_id"],rid,pixels,bank)
    return decode(z,q,lm)


def shard(root,folder,part,s,files,cmd,hashes):
    from .inc_gain import FILES
    meta = folder/"provenance/gain.json"
    data = load(meta,hashes)
    fp = hashes[str(meta)]
    model = data["model"]
    args = {"--source":str(root/"dataset"),"--pairs":str(folder/"pairs.json"),"--support":s,"--model":model}
    require(len(cmd)==9 and dict(zip(cmd[1::2],cmd[2::2],strict=True))==args, "command")
    require(data == dict(schema="e002/gain-v1",source=str(root/"dataset"),manifest=X_MANIFEST,
                pairs_sha=hashes[args["--pairs"]],model=model,support=s,cells=list(CELLS),
                routes=list(MODELS[model]),parent_sha=PARENTS[model][1],
                input_sha=hashes[str(root/"summary/gain-input/audit.json")],
                files={f:files[f] for f in FILES}), "shard metadata")
    worker = load(folder/"logs/latest.json",hashes)
    require(worker["code"]==0 and Path(worker["log"]).resolve().parent==folder/"logs", "worker")
    end = json.loads(read(folder/"logs/timing.jsonl",hashes).splitlines()[-1])
    path = folder/"answers/gain.jsonl"
    raw = read(path,hashes)
    n = len(part)*2*len(CELLS)*len(MODELS[model])
    counts = end["counts"]
    towers = dict(paired_tower=8*len(part)) if model=="ad" else dict(ref_vision=2*len(part),query_vision=4*len(part))
    require(end["event"]=="end" and end["status"]=="passed" and end["name"]=="inc-gain"
            and end["fingerprint"]==fp and end["pid"]==worker["pid"] and counts["pairs"]==len(part)
            and counts["previous"]+counts.get("records",0)==n and 0<=counts["previous"]<=n
            and all(counts[k]==v for k,v in towers.items())
            and end["notes"]["expected"]==n and end["notes"]["answers_sha"]==hashes[str(path)], "ledger")
    return model,fp,counts,raw


def records(raw, part, model, support, fp, counts, lm, pairs, qs, scores, old, pixels, bank):
    generation = Counter()
    routes = MODELS[model]
    lines = raw.splitlines()
    require(len(lines) == len(part)*2*len(routes)*len(CELLS), "row coverage")
    stream = enumerate(lines,1)
    for i,pid in enumerate(part):
        p = pairs[pid]
        rid = p["support"][support]
        for role in ("normal","visible"):
            view = p[role]["view_id"]
            key = view+"::binary"
            q = qs[key]
            prior = {r:{} for r in routes}
            for cell in CELLS:
                choices,g = {"ad":ALL},None
                for route in routes:
                    line,b = next(stream)
                    z = json.loads(b)
                    a = z["selection"]
                    if route=="all28":
                        choices,g = geometry(a["geometry"])
                        require(cell!="00" or g == scores[support,"g16",key], "original g16 changed")
                    cells = choices[route]
                    value = check_record(z,q,model,support,rid,route,cell,fp,lm,cells,g,pixels,bank)
                    parent,loc = old[support,route,key]
                    origin = check_origin(z,parent,loc,prior[route],i==0)
                    prior[route][cell] = z
                    if line > counts["previous"]:
                        if origin in ("new","replays"):
                            generation.update(generations=1,generated_tokens=value["steps"],replays=int(origin=="replays"))
                        else:
                            generation.update(reused=1)
                    overlap = len(set(cells) & set(parent["selection"]["query_cells"]))
                    yield dict(pair_id=pid,view_id=view,question_id=key,product=p["product"],camera=p["camera"],
                               batch=p["batch"],role=role,support=support,support_view_id=rid,route=route,cell=cell,
                               g16=g,overlap=overlap,rows_query=len(cells),rows_ref=len(a["ref_anchors"]),**value,
                               query_sha256=a["row_hashes"][2],ref_sha256=a["row_hashes"][0],
                               cells_sha256=a["row_hashes"][3],anchors_sha256=a["row_hashes"][1],
                               query_pixels=a["query_pixels"],ref_pixels=a["ref_pixels"],
                               embeds_sha256=a["embeds_sha256"],pos_sha256=a["pos_sha256"],
                               origin=origin,line=line,row_sha256=sha(b))
    require(all(generation[k]==counts.get(k,0) for k in ("generations","generated_tokens","replays","reused")),
            "generation counts")


def run(root,stage,out):
    from .inc_account import verify_source
    root,out = root.resolve(strict=True),out.resolve()
    require(__debug__ and out.parent == root/"summary" and not out.exists()
            and re.fullmatch(r"[a-zA-Z0-9_-]+",stage), "unsafe output, stage or optimized mode")
    hashes = {}
    pairs,qs,scores = baseline(root,hashes)
    dose = root/"summary/gain-input"
    cert = load(dose/"audit.json",hashes)
    pixels = inc_gain_input.index(root)
    require(cert["manifest"]==X_MANIFEST and cert["gain"]==.9 and cert["rate"]>=.95
            and cert["stock_checks"]==len(pixels)==900
            and sha(read(dose/"views.jsonl",hashes))==cert["sha"]["views.jsonl"], "physical input gate")
    spec = load(root/f"config/{stage}.queue.json",hashes)
    snap = verify_source(root,stage,spec)
    hashes[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    old = parents(root,qs,scores,hashes)
    lms = {model:tokenizer(model) for model in MODELS}
    rows,seen,bank,shards = [],set(),{},{}
    counts = Counter()
    for folder,part,s,files,cmd in jobs(root,stage,X_MANIFEST,hashes,"e002.inc_gain"):
        model,fp,ledger,raw = shard(root,folder,part,s,files,cmd,hashes)
        for pid in part:
            require(pid in pairs and (s,model,pid) not in seen, "duplicate shard member")
            seen.add((s,model,pid))
        path = folder/"answers/gain.jsonl"
        shards[str(path)] = dict(sha256=hashes[str(path)],meta=fp,model=model,support=s,counts=ledger)
        for z in records(raw,part,model,s,fp,ledger,lms[model],pairs,qs,scores,old,pixels,bank):
            counts[z["origin"]]+=1
            rows.append(dict(z,shard=folder.name))
    require(len(seen)==len(pairs)*len(MODELS)*len(SUPPORTS) and len(rows)==23040
            and counts["replays"]+counts["reused"]==5760 and counts["new"]+counts["aliases"]==17280,
            "stage coverage")
    out.mkdir(exist_ok=False)
    table(out/"cases.csv",rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=X_MANIFEST,n=len(pairs),
        source=str(root/"dataset"),stage=stage,counts=dict(counts),inputs=hashes,shards=shards,parents=PARENTS,
        sha={"cases.csv":digest(out/"cases.csv")},module=digest(__file__),scorer=digest(inc_score.__file__),
        scope="X binary only. Query bit first. Overlap counts original query cells retained. "
              "Changed-image records retain the original answer menu and labels for paired diagnostics only. "
              "Feature, pooled-row and embedding hashes are worker attestations, not CPU model replays."))
    print(out,len(rows),dict(counts))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--stage",default="gain01")
    parser.add_argument("--out",type=Path,required=True)
    run(**vars(parser.parse_args()))
