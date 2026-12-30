"""N8/S6. CPU acceptance of all X corner substitutions and original endpoints.

Reconstruct the donor cycle and routing, then join H7 digests across all shards.
Hashes of activations and the two relative changes come from the workers.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import shlex
import sys

import numpy as np

from . import inc_gain_check as gain, inc_score
from .config import digest
from .inc_account import table, verify_source
from .inc_cascade import X_MANIFEST
from .inc_cascade_check import jobs, load
from .inc_fuse import read, require, sha
from .inc_gain_check import ALL, PARENTS, POOL, SUPPORTS
from .inc_source_swap_check import tokenizer
from .runlog import write_json

CELLS = ("00", "V", "N", "P")
MODELS = {"qwen": ("all28", "global", "full", "fixed28"), "ad": ("ad",)}
ROLES = ("normal", "visible")
GAIN_INPUT = "4b437cf5851645d24e8be2b31281362a6aefd2326a1e9abf0e84147bb36c3f4b"


def corners(width):
    edge = [i for i in range(24) if min(i,23-i) < width]
    return tuple(24*y+x for y in edge for x in edge)


CORNERS = corners(4)
DIAGNOSTICS = ("h7_corner", "h7_inner", "h7_l2", "h7_cos", "z_fixed", "z_l2", "z_cos")


def allocation(pairs, items):
    """Full product-camera cycles over sorted pair ids, independent of the worker."""
    blocks = defaultdict(list)
    clear = {}
    for pid,p in sorted(pairs.items()):
        blocks[p["product"], p["camera"]].append(pid)
        mask = np.asarray(items[p["visible"]["view_id"]]["coverage"])
        require(mask.shape == (24,24) and np.isfinite(mask).all() and mask.min() >= 0 and mask.max() > 0,
                "visible coverage")
        clear[pid] = not mask.ravel()[list(corners(5))].any()
    result = {}
    for group in blocks.values():
        require(len(group) == 4, "X product-camera block")
        for i,pid in enumerate(group):
            nxt = group[(i+1) % len(group)]
            prev = group[i-1]
            donors = dict(V=pairs[nxt]["visible"]["view_id"], N=pairs[nxt]["normal"]["view_id"],
                          P=pairs[prev]["normal"]["view_id"])
            for role in ROLES:
                view = pairs[pid][role]["view_id"]
                for cell, donor in {"00":view,**donors}.items():
                    result[view,cell] = donor, int(clear[pid] and clear[nxt])
    return result


def inputs(root, pairs, hashes):
    from . import inc_corner_input
    dose = root/"summary/corner-input"
    cert = load(dose/"audit.json", hashes)
    require(cert["manifest"] == X_MANIFEST and cert["n"] == 360
            and sha(read(dose/"views.jsonl",hashes)) == cert["sha"]["views.jsonl"]
            and cert["source"] == str(root/"dataset") and cert["cells"] == list(CELLS)
            and cert["counts"] == dict.fromkeys(CELLS,720)
            and tuple(inc_corner_input.CORNERS) == CORNERS and tuple(inc_corner_input.CELLS) == CELLS,
            "corner input audit")
    index = inc_corner_input.index(root)
    items = {z["view_id"]:z for z in map(json.loads,read(root/"dataset/data/items.jsonl",hashes).splitlines())}
    expected = allocation(pairs,items)
    require(index.keys() == expected.keys() and len(index) == 2880, "corner input coverage")
    # N7 already pinned all 900 original BF16 query and reference tensors.
    base = root/"summary/gain-input"
    proof = load(base/"audit.json",hashes)
    raw = read(base/"views.jsonl",hashes)
    require(hashes[str(base/"audit.json")] == GAIN_INPUT and sha(raw) == proof["sha"]["views.jsonl"],
            "original pixel index")
    clean = {r["view_id"]:r["sha0"] for r in map(json.loads,raw.splitlines())}
    require(len(clean) == 900 and clean.keys() == items.keys() | {v for p in pairs.values() for v in p["support"].values()},
            "original pixel coverage")
    for (view,cell),(donor,clear) in expected.items():
        rec = index[view,cell]
        require((rec["view_id"],rec["cell"],rec["donor"],rec["clear"]) == (view,cell,donor,clear)
                and (rec["pair_id"],rec["role"]) == (items[view]["pair_id"],items[view]["role"])
                and 0 <= rec["changed"] <= 64 and (rec["changed"] == 0) == (rec["sha"] == clean[view])
                and 0 <= rec["seam"] <= 255 and re.fullmatch("[0-9a-f]{64}",rec["sha"])
                and (cell != "00" or rec["sha"] == clean[view]), "corner input or donor")
    require(cert["clear_pairs"] == len({r["pair_id"] for r in index.values() if r["clear"]})
            and cert["unchanged"] == sum(r["cell"] != "00" and not r["changed"] for r in index.values()),
            "corner input summary")
    return index,clean


def unchanged(rows):
    """An exact pixel duplicate must preserve every route and reuse its response."""
    original = {(z["support"],z["view_id"],z["route"]):z for z in rows if z["cell"] == "00"}
    fields = ("query_pixels","ref_pixels","cells_sha256","anchors_sha256","query_sha256","ref_sha256",
              "g16","g4_n","pos_sha256","embeds_sha256","answer_sha256","m",*DIAGNOSTICS)
    n = 0
    for z in rows:
        if z["cell"] == "00" or z["changed"]:
            continue
        clean = original[z["support"],z["view_id"],z["route"]]
        require(z["origin"] == "aliases" and all(z[k] == clean[k] for k in fields),
                "unchanged pixels but different route, features or response")
        n += 1
    return n


def check_h7(rows):
    """The recipient supplies the inner 512 cells, the donor supplies all 64 corners."""
    lookup = {}
    for z in rows:
        model = "ad" if z["route"] == "ad" else "qwen"
        key = model,z["support"],z["view_id"],z["cell"]
        prev = lookup.setdefault(key,z)
        require(all(z[k] == prev[k] for k in DIAGNOSTICS), "route-dependent feature witness")
    for (model,s,view,c),z in lookup.items():
        clean = lookup[model,s,view,"00"]
        donor = lookup[model,s,z["donor"],"00"]
        require(z["h7_inner"] == clean["h7_inner"] and z["h7_corner"] == donor["h7_corner"],
                f"H7 donor or interior mismatch {model} {s} {view} {c}")
        other = lookup[model,"R2" if s == "R1" else "R1",view,c]
        require(all(z[k] == other[k] for k in ("h7_corner","h7_inner"))
                and all(math.isclose(z[k],other[k],abs_tol=1e-12) for k in ("h7_l2","h7_cos")),
                "support-dependent H7")
        for name,field in (("h7","h7_corner"),("z","z_fixed")):
            l2,cos = z[name+"_l2"],z[name+"_cos"]
            require(0 <= l2 < math.inf and 0 <= cos <= 2
                    and ((z[field] == clean[field]) == (l2 == 0)) and (l2 != 0 or cos == 0),
                    "invalid relative change")
    return len(lookup)


def origin(z, parent, loc, prior, first):
    """Resolve aliases only within this question, preferring its current all28."""
    cell = z["variant"]
    if cell == "00" and z["arm"] != "fixed28":
        return gain.check_origin(z,parent,loc,{},first)
    a = z["selection"]
    same = ("template_sha256","pos_sha256","embeds_sha256")
    matches = [r for r in prior if all(r["selection"][k] == a[k] for k in same)]
    source = next((r for r in matches if r["key"][:2] == ["all28",cell]), matches[0] if matches else None)
    require(z["parent"] is None and z["replay"] is False and z["alias"] == (source["key"] if source else None),
            "corner reuse provenance")
    if source:
        require(z["reused_from"] == source["key"] and z["seconds"] == 0
                and a["row_hashes"] == source["selection"]["row_hashes"]
                and all(z[k] == source[k] for k in ("answer","scores","margin","input")), "alias drift")
        return "aliases"
    require(cell != "00" and "reused_from" not in z and 0 <= z["seconds"] < math.inf, "unexpected generation")
    return "new"


def geometry(record):
    choices, g = gain.geometry(record)
    d = np.float32(1.) - np.asarray(record["cos16"],dtype=np.float32)
    first = np.argsort(-d,kind="stable")[:4]
    return choices,g,len(set(first).intersection(CORNERS))


def check_record(z, q, model, s, rid, route, cell, fp, lm, cells, g, fixed, loc, rec, ref_sha, bank):
    key = q["question_id"]
    require(z["status"] == "passed" and z["test"] == "inc-corner" and z["fingerprint"] == fp
            and z["key"] == [route,cell,key] and z["arm"] == route and z["variant"] == cell
            and z["question_id"] == z["asked_id"] == key and z["model"] == model and z["support"] == s
            and q["prefix"] == lm.prefix and all(z[k] == q[k] for k in ("small_batch","defect_code")),
            "answer identity or order")
    info,ids,pos,end = gain.coordinates(lm,model,q["body"],tuple(cells))
    a = z["selection"]
    require(z["input"] == info and a["template_sha256"] == ids and a["pos_sha256"] == pos and a["endpoint"] == end
            and a["support"] == s and a["support_view_id"] == rid and a["query_cells"] == cells
            and a["ref_anchors"] == (ALL if route in ("full","ad") else POOL)
            and a["comparison"] == ("off" if model == "ad" else "absent")
            and a["g16"] == g and ((a["geometry"] is not None) == (route == "all28")), "pack or geometry")
    require(a["donor"] == rec["donor"] and a["z_cells"] == fixed and a["z_source"] == loc
            and all(re.fullmatch("[0-9a-f]{64}",a[k]) for k in ("h7_inner","h7_corner","z_fixed")),
            "donor or original twelve cells")
    view = q["view_id"]
    # Present the already resolved physical query/reference to the N7 consistency checks.
    px = {view:{"sha0":rec["sha"]},rid:{"sha0":ref_sha}}
    gain.physical(a,model,"00",view,rid,px,bank)
    require(bank.setdefault((model,rec["sha"],tuple(fixed)),a["z_fixed"]) == a["z_fixed"],
            "fixed rows disagree with tower")
    signature = model,ids,pos,tuple(a["row_hashes"])
    require(bank.setdefault(signature,a["embeds_sha256"]) == a["embeds_sha256"], "embedding drift")
    return gain.decode(z,q,lm)


def shard(root,folder,part,s,files,cmd,hashes):
    from .inc_corner import FILES
    meta = folder/"provenance/corner.json"
    data = load(meta,hashes)
    fp = hashes[str(meta)]
    model = data["model"]
    args = {"--source":str(root/"dataset"),"--pairs":str(folder/"pairs.json"),"--support":s,"--model":model}
    require(len(cmd) == 9 and dict(zip(cmd[1::2],cmd[2::2],strict=True)) == args, "command")
    require(data == dict(schema="e002/corner-v1",source=str(root/"dataset"),manifest=X_MANIFEST,
                pairs_sha=hashes[args["--pairs"]],model=model,support=s,cells=list(CELLS),
                routes=list(MODELS[model]),parent_sha=PARENTS[model][1],native_sha=PARENTS["qwen"][1],
                input_sha=hashes[str(root/"summary/corner-input/audit.json")],
                files={f:files[f] for f in FILES}), "shard metadata")
    worker = load(folder/"logs/latest.json",hashes)
    require(worker["code"] == 0 and Path(worker["log"]).resolve().parent == folder/"logs", "worker")
    end = json.loads(read(folder/"logs/timing.jsonl",hashes).splitlines()[-1])
    path = folder/"answers/corner.jsonl"
    raw = read(path,hashes)
    n = len(part)*2*len(CELLS)*len(MODELS[model])
    counts = end["counts"]
    towers = dict(paired_tower=8*len(part)) if model == "ad" else dict(ref_vision=len(part),query_vision=8*len(part))
    require(end["event"] == "end" and end["status"] == "passed" and end["name"] == "inc-corner"
            and end["fingerprint"] == fp and end["pid"] == worker["pid"] and counts["pairs"] == len(part)
            and counts["previous"]+counts.get("records",0) == n and 0 <= counts["previous"] <= n
            and all(counts[k] == v for k,v in towers.items())
            and end["notes"]["expected"] == n and end["notes"]["answers_sha"] == hashes[str(path)], "ledger")
    return model,fp,counts,raw


def records(raw, part, model, s, fp, counts, lm, pairs, qs, scores, old, index, clean, bank):
    generation = Counter()
    routes = MODELS[model]
    lines = raw.splitlines()
    require(len(lines) == len(part)*2*len(routes)*len(CELLS), "row coverage")
    stream = enumerate(lines,1)
    for i,pid in enumerate(part):
        p = pairs[pid]
        rid = p["support"][s]
        for role in ROLES:
            view = p[role]["view_id"]
            key = view+"::binary"
            q = qs[key]
            native,locator = old[s,"all28",key]
            fixed = native["selection"]["query_cells"]
            original_g = scores[s,"g16",key]
            prior = []
            for cell in CELLS:
                rec = index[view,cell]
                choices,g,g4 = {"ad":ALL},None,None
                for route in routes:
                    line,b = next(stream)
                    z = json.loads(b)
                    a = z["selection"]
                    if route == "all28":
                        choices,g,g4 = geometry(a["geometry"])
                        if cell == "00":
                            require(g == original_g and choices["all28"] == fixed, "original geometry changed")
                            original_g4 = g4
                    if route == "fixed28":
                        cells,score,top = fixed,original_g,original_g4
                        parent,loc = native,locator
                    else:
                        cells,score,top = choices[route],g,g4
                        parent,loc = old[s,route,key]
                    value = check_record(z,q,model,s,rid,route,cell,fp,lm,cells,score,fixed,locator,rec,clean[rid],bank)
                    kind = origin(z,parent,loc,prior,i == 0)
                    prior.append(z)
                    if line > counts["previous"]:
                        if kind in ("new","replays"):
                            generation.update(generations=1,generated_tokens=value["steps"],replays=int(kind=="replays"))
                        else:
                            generation.update(reused=1)
                    overlap = len(set(cells).intersection(parent["selection"]["query_cells"]))
                    yield dict(pair_id=pid,view_id=view,question_id=key,product=p["product"],camera=p["camera"],
                               batch=p["batch"],role=role,support=s,support_view_id=rid,route=route,cell=cell,
                               donor=a["donor"],seam=rec["seam"],clear=rec["clear"],changed=rec["changed"],
                               corner_n=len(set(cells).intersection(CORNERS)),g4_n=top,g16=score,overlap=overlap,
                               rows_query=len(cells),rows_ref=len(a["ref_anchors"]),**value,
                               **{k:a[k] for k in DIAGNOSTICS},
                               query_sha256=a["row_hashes"][2],ref_sha256=a["row_hashes"][0],
                               cells_sha256=a["row_hashes"][3],anchors_sha256=a["row_hashes"][1],
                               query_pixels=a["query_pixels"],ref_pixels=a["ref_pixels"],
                               embeds_sha256=a["embeds_sha256"],pos_sha256=a["pos_sha256"],
                               origin=kind,line=line,row_sha256=sha(b))
    require(all(generation[k] == counts.get(k,0) for k in ("generations","generated_tokens","replays","reused")),
            "generation counts")


def run(root,stage,out):
    root,out = root.resolve(strict=True),out.resolve()
    require(__debug__ and out.parent == root/"summary" and not out.exists()
            and re.fullmatch(r"[a-zA-Z0-9_-]+",stage), "unsafe output, stage or optimized mode")
    hashes = {}
    pairs,qs,scores = gain.baseline(root,hashes)
    index,clean = inputs(root,pairs,hashes)
    spec = load(root/f"config/{stage}.queue.json",hashes)
    snap = verify_source(root,stage,spec)
    hashes[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    old = gain.parents(root,qs,scores,hashes)
    lms = {model:tokenizer(model) for model in MODELS}
    rows,seen,bank,shards = [],set(),{},{}
    counts = Counter()
    for folder,part,s,files,cmd in jobs(root,stage,X_MANIFEST,hashes,"e002.inc_corner"):
        model,fp,ledger,raw = shard(root,folder,part,s,files,cmd,hashes)
        for pid in part:
            require(pid in pairs and (s,model,pid) not in seen, "duplicate shard member")
            seen.add((s,model,pid))
        path = folder/"answers/corner.jsonl"
        shards[str(path)] = dict(sha256=hashes[str(path)],meta=fp,model=model,support=s,counts=ledger)
        for z in records(raw,part,model,s,fp,ledger,lms[model],pairs,qs,scores,old,index,clean,bank):
            counts[z["origin"]] += 1
            rows.append(dict(z,shard=folder.name))
    require(len(seen) == len(pairs)*len(MODELS)*len(SUPPORTS) and len(rows) == 28800
            and counts["replays"]+counts["reused"] == 5760 and counts["new"]+counts["aliases"] == 23040
            and counts["aliases"] >= 1440, "stage coverage")
    n_duplicates = unchanged(rows)
    n_h7 = check_h7(rows)
    require(n_h7 == 11520, "H7 coverage")
    out.mkdir(exist_ok=False)
    table(out/"cases.csv",rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=X_MANIFEST,n=len(pairs),
        source=str(root/"dataset"),stage=stage,counts=dict(counts),inputs=hashes,shards=shards,parents=PARENTS,
        sha={"cases.csv":digest(out/"cases.csv")},module=digest(__file__),scorer=digest(inc_score.__file__),
        checker=digest(gain.__file__),h7_checks=n_h7,unchanged_answers=n_duplicates,
        scope="X binary only. Comparison spans omitted for AD. Original labels describe the recipient. "
              "Fixed28 retains its original coordinates and g16. Both z shifts use those twelve positions. "
              "H7 checks compare reported digest pairs against recipient and donor originals. "
              "Feature, row, embedding hashes and distances are worker attestations."))
    print(out,len(rows),dict(counts),n_h7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--stage",default="corner01")
    parser.add_argument("--out",type=Path,required=True)
    run(**vars(parser.parse_args()))
