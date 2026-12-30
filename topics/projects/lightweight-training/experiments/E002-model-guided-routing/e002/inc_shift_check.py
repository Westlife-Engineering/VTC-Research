"""N9. Check every X binary endpoint, movement, layout, alias and execution count on CPU."""
import argparse
from collections import Counter
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import re
import shlex
import sys

import numpy as np
from PIL import Image

from . import inc_gain_check as gain, inc_gain_input, inc_score, inc_shift_input
from .config import digest
from .inc_account import table, verify_source
from .inc_cascade import X_MANIFEST
from .inc_cascade_check import jobs, load
from .inc_fuse import read, require, sha
from .inc_source_swap_check import tokenizer
from .runlog import write_json

ROUTES = ("all28", "full")
CELLS = ("00", "10", "01", "11", "rev", "grid14")


@lru_cache(maxsize=57)
def axis(delta):
    """Lengths of the native pixels seen in each shifted cell, in 1/21 native px.

    A 672px translation step spans 32 units on a common 21504-unit axis.
    Each of the 24 output cells spans 896 units. Exclude reflected duplicates.
    """
    starts = np.arange(1024)*21
    edges = np.arange(25)*896 - delta*32
    width = np.minimum(starts+21,edges[1:,None]) - np.maximum(starts,edges[:-1,None])
    return np.maximum(width,0).astype(np.float64)


def mask_mass(mask, dx, dy):
    """Fraction of the original annotation area in each physical cell."""
    require(mask.shape==(1024,1024) and mask.dtype==bool and mask.any(), "mask geometry")
    weight = axis(dy) @ mask.astype(np.float64) @ axis(dx).T
    require(0 <= weight.sum() <= mask.sum()*441, "invalid visible mask mass")
    return (weight / (mask.sum()*441)).ravel()


def mask_reader(root, hashes):
    data = root/"dataset/data"
    items = {z["view_id"]:z for z in map(json.loads,read(data/"items.jsonl",hashes).splitlines())}

    @lru_cache(maxsize=2048)
    def mass(view, dx, dy):
        item = items[view]
        if item["role"]=="normal":
            require(item["mask"] is None, "normal has mask")
            return None
        raw = read(data/item["mask"],hashes)
        require(sha(raw)==item["mask_sha256"], "changed mask")
        with Image.open(BytesIO(raw)) as source:
            mask = np.asarray(source)>0
        require(mask.sum()==item["mask_pixels"], "mask size")
        weights = mask_mass(mask,dx,dy)
        if dx==dy==0:
            area = weights*mask.sum()*576/(1024**2)
            require(abs(weights.sum()-1)<1e-10 and np.allclose(area.reshape(24,24),item["coverage"],
                    rtol=0,atol=5.01e-7), "unshifted coverage differs")
        return weights
    return mass


def check_moves(trial, originals):
    """Derive all six directed moves independently, including exact half-grid ties."""
    x,y = trial["raw_dx"],trial["raw_dy"]
    a,b = trial["original"],trial["proposed"]
    enabled = 0<max(abs(x),abs(y))<=28 and a is not None and b is not None and b>a
    d = (x,y) if enabled else (0,0)
    require((trial["dx"],trial["dy"])==d and enabled==trial["accepted"], "registration gate")
    grid = tuple(int(v) for v in np.rint(np.array(d)/14)*14)
    require(trial["offgrid"]==(d!=grid), "14px grid membership")
    zero, rev = (0,0), (-d[0],-d[1])
    arms = {"00":(zero,zero), "10":(zero,d), "01":(rev,zero), "11":(rev,d),
            "rev":(zero,rev), "grid14":(zero,grid)}
    require(trial["arms"].keys()==arms.keys(), "arm set")
    known = {}
    for cell,(qd,rd) in arms.items():
        for tag,view,delta in (("Q",trial["view_id"],qd),("R",trial["support_id"],rd)):
            rec = trial["arms"][cell][tag]
            require((rec["dx"],rec["dy"])==delta and known.setdefault((tag,delta),rec)==rec,
                    "incorrect or inconsistent movement")
            if delta==zero:
                require(rec["sha"]==originals[view]["sha0"] and rec["rgb"]==originals[view]["rgb"],
                        "changed original pixels")


def inputs(root, pairs, hashes):
    from .inc_shift import GAIN_INPUT, SHIFT_INPUT
    for name, lock in (("gain-input",GAIN_INPUT),("shift-input",SHIFT_INPUT)):
        base = root/"summary"/name
        cert = load(base/"audit.json",hashes)
        require(hashes[str(base/"audit.json")]==lock and cert["manifest"]==X_MANIFEST and cert["gate"]
                and sha(read(base/"views.jsonl",hashes))==cert["sha"]["views.jsonl"], "processor proof")
    originals = inc_gain_input.index(root)
    trials = inc_shift_input.index(root)
    for p in pairs.values():
        for support,rid in p["support"].items():
            for role,side in (("normal","N"),("visible","V")):
                trial = trials[p[role]["view_id"],support]
                require(trial["side"]==side and trial["support_id"]==rid and
                        all(p[k]==trial[k] for k in ("pair_id","batch","product","camera")), "wrong pairing")
                check_moves(trial,originals)
    return trials


def shard(root, folder, part, support, files, cmd, hashes):
    from .inc_shift import FILES, GAIN_INPUT, SHIFT_INPUT
    meta = folder/"provenance/shift.json"
    data = load(meta,hashes)
    fp = hashes[str(meta)]
    args = {"--source":str(root/"dataset"),"--pairs":str(folder/"pairs.json"),"--support":support}
    require(len(cmd)==7 and dict(zip(cmd[1::2],cmd[2::2],strict=True))==args, "worker arguments")
    require(data==dict(schema="e002/shift-v1", source=str(root/"dataset"), manifest=X_MANIFEST,
                pairs_sha=hashes[args["--pairs"]], model="qwen", support=support, cells=list(CELLS),
                routes=list(ROUTES), parent_sha=gain.PARENTS["qwen"][1], original_sha=GAIN_INPUT,
                input_sha=SHIFT_INPUT, files={f:files[f] for f in FILES}), "worker metadata")
    worker = load(folder/"logs/latest.json",hashes)
    require(worker["code"]==0 and Path(worker["log"]).resolve().parent==folder/"logs", "worker log")
    end = json.loads(read(folder/"logs/timing.jsonl",hashes).splitlines()[-1])
    path = folder/"answers/shift.jsonl"
    raw = read(path,hashes)
    n = len(part)*2*len(CELLS)*len(ROUTES)
    counts = end["counts"]
    require(end["event"]=="end" and end["status"]=="passed" and end["name"]=="inc-shift"
            and end["fingerprint"]==fp and end["pid"]==worker["pid"] and counts["pairs"]==len(part)
            and counts["previous"]+counts.get("records",0)==n and 0<=counts["previous"]<=n
            and end["notes"]["expected"]==n and end["notes"]["answers_sha"]==hashes[str(path)], "ledger")
    return fp,counts,raw


def check_record(z, q, trial, route, cell, fp, lm, cells, g, bank):
    key, s, rid = q["question_id"], trial["support"], trial["support_id"]
    require(z["status"]=="passed" and z["test"]=="inc-shift" and z["fingerprint"]==fp
            and z["key"]==[route,cell,key] and z["arm"]==route and z["variant"]==cell
            and z["question_id"]==z["asked_id"]==key and z["model"]=="qwen" and z["support"]==s
            and q["prefix"]==lm.prefix and all(z[k]==q[k] for k in ("small_batch","defect_code")),
            "answer identity or order")
    info, ids, pos, end = gain.coordinates(lm,"qwen",q["body"],tuple(cells))
    a = z["selection"]
    require(z["input"]==info and a["template_sha256"]==ids and a["pos_sha256"]==pos and a["endpoint"]==end
            and a["support"]==s and a["support_view_id"]==rid and a["query_cells"]==cells
            and a["ref_anchors"]==(gain.ALL if route=="full" else gain.POOL) and a["comparison"]=="absent"
            and a["g16"]==g and ((a["geometry"] is not None)==(route=="all28")), "pack or geometry")
    px = trial["arms"][cell]
    require(a["query_move"]==[px["Q"]["dx"],px["Q"]["dy"]]
            and a["ref_move"]==[px["R"]["dx"],px["R"]["dy"]], "wrong movement")
    # N7's physical checker selects by query-first two-bit indices. Supply an
    # already resolved pair in slot 0; never use N9's support-first bit string.
    resolved = {q["view_id"]:{"sha0":px["Q"]["sha"]},rid:{"sha0":px["R"]["sha"]}}
    gain.physical(a,"qwen","00",q["view_id"],rid,resolved,bank)
    return gain.decode(z,q,lm)


def records(raw, part, support, fp, counts, lm, pairs, qs, scores, old, trials, bank, mass):
    lines = raw.splitlines()
    require(len(lines)==len(part)*2*len(ROUTES)*len(CELLS), "record count")
    stream = enumerate(lines,1)
    calls = Counter()
    for i,pid in enumerate(part):
        p = pairs[pid]
        rid = p["support"][support]
        ref_moves = set()
        for role,suffix in (("normal","n"),("visible","v")):
            view = p[role]["view_id"]
            key = view+"::binary"
            q = qs[key]
            trial = trials[view,support]
            prior = {r:{} for r in ROUTES}
            query_moves, matched = set(), {}
            for cell in CELLS:
                px = trial["arms"][cell]
                qd, rd = [(px[t]["dx"],px[t]["dy"]) for t in ("Q","R")]
                query_moves.add(qd)
                ref_moves.add(rd)
                image_key = px["Q"]["sha"],px["R"]["sha"]
                weights = mass(view,*qd)
                for route in ROUTES:
                    line, row = next(stream)
                    z = json.loads(row)
                    a = z["selection"]
                    if route=="all28":
                        choices,g = gain.geometry(a["geometry"])
                        require(cell!="00" or g==scores[support,"g16",key], "00 g16")
                        require(matched.setdefault(image_key,a["geometry"])==a["geometry"],
                                "geometry drift on repeated inputs")
                    cells = choices[route]
                    value = check_record(z,q,trial,route,cell,fp,lm,cells,g,bank)
                    parent,loc = old[support,route,key]
                    origin = gain.check_origin(z,parent,loc,prior[route],i==0)
                    prior[route][cell] = z
                    if line>counts["previous"]:
                        if origin in ("new","replays"):
                            calls.update(generations=1,generated_tokens=value["steps"],replays=int(origin=="replays"))
                        else:
                            calls.update(reused=1)
                    changed = any(px[t]["sha"]!=trial["arms"]["00"][t]["sha"] for t in ("Q","R"))
                    if cell!="00" and not changed:
                        require(origin=="aliases" and z["alias"]=="00", "original input recomputed or changed")
                    overlap = len(set(cells) & set(parent["selection"]["query_cells"]))
                    yield dict(pair_id=pid,view_id=view,question_id=key,product=p["product"],camera=p["camera"],
                               batch=p["batch"],role=role,suffix=suffix,side=suffix.upper(),support=support,
                               support_view_id=rid,route=route,arm=route,cell=cell,transform=cell,
                               code=p["code"],bin=p["bin"],accepted=int(trial["accepted"]),changed=int(changed),
                               offgrid=int(trial["offgrid"]),dx=trial["dx"],dy=trial["dy"],
                               raw_dx=trial["raw_dx"],raw_dy=trial["raw_dy"],
                               qdx=qd[0],qdy=qd[1],rdx=rd[0],rdy=rd[1],g16=g,overlap=overlap,
                               query_cells=json.dumps(cells,separators=(",",":")),
                               coverage=None if weights is None else float(weights[cells].sum()),
                               retained_mask=None if weights is None else float(weights.sum()),
                               rows_query=len(cells),rows_ref=len(a["ref_anchors"]),**value,
                               query_sha256=a["row_hashes"][2],ref_sha256=a["row_hashes"][0],
                               cells_sha256=a["row_hashes"][3],anchors_sha256=a["row_hashes"][1],
                               query_pixels=a["query_pixels"],ref_pixels=a["ref_pixels"],
                               embeds_sha256=a["embeds_sha256"],pos_sha256=a["pos_sha256"],
                               origin=origin,alias=z["alias"],line=line,row_sha256=sha(row))
            calls.update(query_vision=len(query_moves), matches=len(matched))
        calls.update(ref_vision=len(ref_moves))
    require(all(calls[k]==counts.get(k,0) for k in ("query_vision","ref_vision","matches",
                "generations","generated_tokens","replays","reused")), "tower, match or answer count")


def run(root, stage, out):
    root,out = root.resolve(strict=True),out.resolve()
    require(__debug__ and out.parent==root/"summary" and not out.exists()
            and re.fullmatch(r"[a-zA-Z0-9_-]+",stage), "unsafe stage or output")
    hashes = {}
    pairs, qs, scores = gain.baseline(root,hashes)
    trials = inputs(root,pairs,hashes)
    mass = mask_reader(root,hashes)
    spec = load(root/f"config/{stage}.queue.json",hashes)
    snap = verify_source(root,stage,spec)
    hashes[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    old = gain.parents(root,qs,scores,hashes)
    lm = tokenizer("qwen")
    rows,seen,bank,shards = [],set(),{},{}
    counts = Counter()
    for folder,part,s,files,cmd in jobs(root,stage,X_MANIFEST,hashes,"e002.inc_shift"):
        fp,ledger,raw = shard(root,folder,part,s,files,cmd,hashes)
        for pid in part:
            require(pid in pairs and (s,pid) not in seen, "duplicate shard member")
            seen.add((s,pid))
        path = folder/"answers/shift.jsonl"
        shards[str(path)] = dict(sha256=hashes[str(path)],meta=fp,model="qwen",support=s,counts=ledger)
        for z in records(raw,part,s,fp,ledger,lm,pairs,qs,scores,old,trials,bank,mass):
            counts[z["origin"]]+=1
            rows.append(dict(z,shard=folder.name))
    require(len(seen)==720 and len(rows)==17280 and counts["replays"]==4*len(shards)
            and counts["replays"]+counts["reused"]==2880 and counts["new"]+counts["aliases"]==14400,
            "stage coverage")
    out.mkdir(exist_ok=False)
    table(out/"cases.csv",rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=X_MANIFEST,n=len(pairs),
        source=str(root/"dataset"),stage=stage,counts=dict(counts),inputs=hashes,shards=shards,
        parents={"qwen":gain.PARENTS["qwen"]},sha={"cases.csv":digest(out/"cases.csv")},
        module=digest(__file__),helper=digest(gain.__file__),scorer=digest(inc_score.__file__),
        scope="X binary. 10 shifts support by d, 01 query by -d, 11 both. rev and grid14 shift support. "
              "Overlap is the number of original raster indices retained, irrespective of movement. "
              "Coverage and retained_mask are fractions of the original V annotation area landing in "
              "selected cells and in the frame, excluding reflected duplicates. No interpolation footprint. "
              "bin and code label the V of each pair. Feature and embedding hashes are worker attestations."))
    print(out,len(rows),dict(counts))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--stage",default="shift01")
    parser.add_argument("--out",type=Path,required=True)
    run(**vars(parser.parse_args()))
