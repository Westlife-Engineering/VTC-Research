"""CPU acceptance for L9. Original binary question IDs are anchors, never
ground truth for a changed image pair. No task correctness is computed for
the diagnostic cells. Load tokenizers only, without model weights.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import shlex
import sys

import torch

from . import inc_gain_check as gain, inc_gain_input, inc_ownership as worker, scoring
from .config import AD_DIR, EOS, NO, YES, digest, load_pilot
from .inc_ablate_check import positions
from .inc_account import table, verify_source
from .inc_cascade import X_MANIFEST
from .inc_cascade_check import load
from .inc_fuse import read, require, sha
from .inc_order_check import validate_answer
from .inc_score import FIELDS
from .inc_source_swap_check import tokenizer
from .lm import TOP
from .runlog import tensor_digest, write_json
from .scoring import binary_reading

CELLS = ("AV","AN","BV","BN","VA","NA","VB","NB","VV","NN","VN","NV","DV","DN","EV","EN")
MODELS = {"qwen":("all28","global","full"),"ad":("ad","paired")}
AD_ROWS = list(range(676))
AD_INDEX = tensor_digest(torch.arange(676))
RAW_INDEX = tensor_digest(torch.arange(576))
SHA = re.compile("[a-f0-9]{64}")


def design(pairs, qs, pixels):
    """Construct each pair's successor from the full frozen X, independently of worker shards."""
    groups = defaultdict(set)
    for pid,p in pairs.items():
        groups[p["product"],p["camera"]].add(pid)
    require(len(groups)==90 and all(len(v)==4 for v in groups.values()), "X strata")
    plan, images, inputs = {}, set(), set()
    for pid,p in pairs.items():
        ids = groups[p["product"],p["camera"]]
        donor = min((k for k in ids if k>pid), default=min(ids))
        d = pairs[donor]
        refs = p["support"]
        require(refs==d["support"] and donor!=pid, "successor support")
        v,n = p["visible"]["view_id"],p["normal"]["view_id"]
        slots = dict(A=refs["R1"],B=refs["R2"],V=v,N=n,D=d["visible"]["view_id"],E=d["normal"]["view_id"])
        images.update(slots.values())
        require(len(set(slots.values()))==6 and qs[v+"::binary"]["prompt"]==qs[n+"::binary"]["prompt"],
                "source alias or changed prompt")
        inputs.update((slots[a],slots[b]) for a,b in CELLS)
        plan[pid] = donor,slots
    require(len(inputs)==5760 and len(images)==len({p["sha0"] for p in pixels.values()})==900
            and images==pixels.keys() and {d for d,_ in plan.values()}==pairs.keys(), "X design coverage")
    return plan


@lru_cache(maxsize=32)
def paired_layout(lm,body):
    info,ids,_,end = gain.coordinates(lm,"ad",body,tuple(gain.ALL))
    pos = positions(AD_ROWS,AD_ROWS,info["text_tokens"])
    require(int(pos.max())==end, "AD endpoint")
    return dict(info,rows_ref=676,rows_query=676,length=info["length"]+200),ids,tensor_digest(pos),end


def readings(row,q,lm):
    """Check opening logits, stop, decode and all parsers without scoring a replaced slot."""
    require(all(row[k]==q[k] for k in (*FIELDS,"small_batch","defect_code"))
            and row["body_sha256"]==sha(q["body"].encode()) and q["prefix"]==lm.prefix
            and q["prompt"]==lm.prefix+"\n"+q["body"], "question or template")
    validate_answer(row,q)
    a = row["answer"]
    tokens,logits = a["top"]
    require(len(set(tokens))==len(tokens)==len(logits)==TOP and all(map(math.isfinite,logits))
            and logits==sorted(logits,reverse=True) and logits[0]>logits[-1], "BF16 top")
    tied = {i for i,x in zip(tokens,logits,strict=True) if x==logits[0]}
    both = {YES,NO}<=tied
    m = row["scores"]["Yes"]-row["scores"]["No"]
    first,lib = a["first_token"],a["library_token"]
    eos = a["ids"][-1] in EOS
    require(a["text"]==lm.tok.decode(a["ids"],skip_special_tokens=True)
            and a["decode_first"]==(row["selection"]["endpoint"]+1 if a["steps"]>1 else None)
            and a["stop"]==("eos" if eos else "limit") and (eos or a["steps"]==q["max_new_tokens"])
            and not any(i in EOS for i in a["ids"][:-1]) and a["first_in_candidates"]==(first in (YES,NO))
            and lib==min(tied) and a["bf16_tie"]==both and first==((YES if m>=0 else NO) if both else lib),
            "greedy generation or BF16 tie")
    strict,period = (binary_reading(a,k) for k in ("strict","period"))
    return dict(m=m,yes=int(first==YES),tie=int(both),invalid=int(first not in (YES,NO)),
                library=int(lib==YES),library_invalid=int(lib not in (YES,NO)),changed_tie=int(first!=lib),
                strict=int(strict=="Yes"),strict_invalid=int(strict is None),
                period=int(period=="Yes"),period_invalid=int(period is None),
                first_token=first,library_token=lib,steps=a["steps"],
                answer_sha256=sha(json.dumps(a,sort_keys=True,allow_nan=False).encode()))


def origin(z,parent,loc,first):
    replay = first and parent is not None
    repeat = first and z["arm"]=="paired" and z["support"]=="R2"
    require(z["parent"]==loc and z["replay"]==replay and
            z["repeat"]==(worker.output(z) if repeat else None), "replay evidence")
    if parent is not None:
        fields = ["support","support_view_id","ref_anchors","query_cells","template_sha256","pos_sha256"]
        if z["model"]=="ad":
            fields.extend(("ref_pixels","query_pixels","embeds_sha256","comparison","endpoint"))
        fields.extend(("raw_hashes","comparison_hashes") if z["arm"]=="paired" else ("row_hashes",))
        require(all(z["selection"][k]==parent["selection"][k] for k in fields)
                and worker.output(z)==worker.output(parent), "parent endpoint or answer")
        if not replay:
            require(z["reused_from"]==parent["key"] and z["seconds"]==0, "reuse locator")
            return "reused"
    require("reused_from" not in z and 0<=z["seconds"]<math.inf, "generation")
    return "replays" if replay else "new"


def physical(sel,model,route,rid,view,pixels,bank):
    """Single-image outputs are repeatable across all slots, pairs and shards."""
    raw = sel
    if model=="ad":
        cmp = sel["tower_comparison"]
        paired = route=="paired"
        require(len(cmp)==2 and all(SHA.fullmatch(x) for x in cmp) and (rid==view or cmp[0]!=cmp[1])
                and sel["comparison_hashes"]==(cmp if paired else [None,None])
                and sel["raw_hashes"]==[sel["ref_features"]["z"],sel["query_features"]["z"]]
                and bank.setdefault(("ref_cmp",rid),cmp[0])==cmp[0]
                and bank.setdefault(("cmp",rid,view),cmp)==cmp, "AD comparison content")
        if paired:
            row = sel["row_hashes"]
            require(len(row)==4 and row[1::2]==[AD_INDEX,AD_INDEX] and all(SHA.fullmatch(x) for x in row)
                    and all(h!=z for h,z in zip(row[::2],sel["raw_hashes"],strict=True))
                    and bank.setdefault(("paired_ref",rid),row[0])==row[0], "AD packed rows")
            r,q = sel["raw_hashes"]
            raw = dict(sel,row_hashes=[r,RAW_INDEX,q,RAW_INDEX])
    # Both image states are unchanged processor outputs (N7 00).
    gain.physical(raw,model,"00",view,rid,pixels,bank)
    for slot,image in (("ref",rid),("query",view)):
        key = "merger",model,sel[slot+"_features"]["z"]
        require(bank.setdefault(key,image)==image, "merger assigned to distinct images")
    signature = (model,sel["template_sha256"],sel["pos_sha256"],sel["embeds_sha256"])
    physical_rows = (model,sel["template_sha256"],sel["pos_sha256"],*sel["row_hashes"])
    require(signature not in bank and physical_rows not in bank, "inert swap or duplicate input")
    bank[signature] = bank[physical_rows] = True


def check_record(z,q,fp,model,route,cell,donor,rid,view,cells,g,lm,pixels,bank):
    qid = q["question_id"]
    support = {"A":"R1","B":"R2"}.get(cell[0],cell[0])
    a = z["selection"]
    require(z["key"]==[route,cell,qid] and z["question_id"]==z["asked_id"]==qid and z["status"]=="passed"
            and z["arm"]==route and z["variant"]==cell and z["model"]==model and z["test"]=="inc-ownership"
            and z["fingerprint"]==fp and z["diagnostic"]==(cell not in CELLS[:4])
            and z["support"]==a["support"]==support and a["support_view_id"]==rid and a["query_view_id"]==view
            and a["donor_id"]==donor, "row order or slot identities")
    info,ids,pos,end = (paired_layout(lm,q["body"]) if route=="paired"
                        else gain.coordinates(lm,model,q["body"],tuple(cells)))
    cmp = {"ad":"off","paired":"qry"}.get(route,"absent")
    require(z["input"]==info and a["template_sha256"]==ids and a["pos_sha256"]==pos and a["endpoint"]==end
            and a["query_cells"]==cells and a["ref_anchors"]==(gain.POOL if route in ("all28","global") else gain.ALL)
            and a["comparison"]==cmp and a["g16"]==g and (a["geometry"] is not None)==(route=="all28"),
            "template, position, selection or geometry")
    physical(a,model,route,rid,view,pixels,bank)
    return readings(z,q,lm)


def records(lines,part,model,fp,counts,lm,pairs,plan,qs,scores,old,pixels,bank):
    measured = Counter()
    stream = enumerate(lines,1)
    for i,pid in enumerate(part):
        p = pairs[pid]
        donor,slots = plan[pid]
        for cell in CELLS:
            rid,view = (slots[s] for s in cell)
            anchor = view if cell[1] in ("V","N") else rid
            qid = anchor+"::binary"
            q = qs[qid]
            s = {"A":"R1","B":"R2"}.get(cell[0])
            choices,g = {"ad":gain.ALL,"paired":gain.ALL},None
            for route in MODELS[model]:
                line,b = next(stream)
                z = json.loads(b)
                a = z["selection"]
                if route=="all28":
                    choices,g = gain.geometry(a["geometry"])
                    require(s is None or g==scores[s,"g16",qid], "frozen g16")
                    if rid==view:
                        require(abs(g)<1e-4 and all(abs(x)<1e-4 for k in ("dev16","dev24")
                                for x in a["geometry"][k]), "self-match deviation")
                value = check_record(z,q,fp,model,route,cell,donor,rid,view,choices[route],g,lm,pixels,bank)
                parent,loc = (old[s,route,qid] if s and (route!="paired" or s=="R1") else (None,None))
                source = origin(z,parent,loc,i==0)
                if line>counts["previous"]:
                    if source=="reused":
                        measured.update(reused=1)
                    else:
                        measured.update(generations=1,generated_tokens=value["steps"],replays=int(source=="replays"))
                    if z["repeat"] is not None:
                        measured.update(repeats=1,repeat_tokens=value["steps"])
                yield dict(pair_id=pid,donor_id=donor,product=p["product"],camera=p["camera"],batch=p["batch"],
                           code=p["code"],bin=p["bin"],model=model,route=route,cell=cell,**value,g16=g,
                           question_id=qid,ref_view_id=rid,query_view_id=view,diagnostic=int(z["diagnostic"]),
                           rows_ref=z["input"]["rows_ref"],rows_query=z["input"]["rows_query"],
                           ref_pixels=a["ref_pixels"],query_pixels=a["query_pixels"],
                           ref_sha256=a["row_hashes"][0],query_sha256=a["row_hashes"][2],
                           template_sha256=a["template_sha256"],pos_sha256=a["pos_sha256"],
                           embeds_sha256=a["embeds_sha256"],origin=source,line=line,row_sha256=sha(b.rstrip(b"\n")))
    require(next(stream,None) is None and all(measured[k]==counts.get(k,0) for k in
            ("generations","generated_tokens","replays","reused","repeats","repeat_tokens")), "ledger or extra rows")


def shard(root,stage,job,files,hashes):
    folder = Path(job["run"])
    require(folder.resolve()==folder==root/"work"/stage/job["name"] and folder.parent==root/"work"/stage,
            "shard location")
    part = load(folder/"pairs.json",hashes)
    meta = folder/"provenance/ownership.json"
    data = load(meta,hashes)
    fp = hashes[str(meta)]
    model = data["model"]
    cmd = ["e002.inc_ownership","--source",str(root/"dataset"),"--pairs",str(folder/"pairs.json"),"--model",model]
    require(model in MODELS and job["cmd"]==cmd and job["data_sha256"]==X_MANIFEST
            and len(part)==len(set(part))==job["n"]>0 and hashes[cmd[4]]==job["pairs_sha256"], "command or cohort")
    require(data==dict(schema="e002/ownership-v1",source=cmd[2],manifest=X_MANIFEST,pairs_sha=job["pairs_sha256"],
                model=model,cells=list(CELLS),routes=list(MODELS[model]),parent_sha=gain.PARENTS[model][1],
                paired_sha=worker.L6 if model=="ad" else None,input_sha=worker.PIXELS,revisions=load_pilot()["revisions"],
                ad_source=digest(AD_DIR/"modeling_ad_copilot.py") if model=="ad" else None,
                files={f:files[f] for f in worker.FILES}), "worker metadata")
    latest = load(folder/"logs/latest.json",hashes)
    log = Path(latest["log"])
    require(latest["passed"] and latest["code"]==0 and latest["name"]==folder.name and latest["stage"]==stage
            and latest["argv"][-len(cmd):]==cmd and log.resolve().parent==folder/"logs" and log.is_file()
            and load(log.with_suffix(".json"),hashes)==latest, "worker exit")
    end = json.loads(read(folder/"logs/timing.jsonl",hashes).splitlines()[-1])
    path = folder/"answers/ownership.jsonl"
    hashes[str(path)] = digest(path)
    n = len(part)*len(CELLS)*len(MODELS[model])
    counts = end["counts"]
    require(end["event"]=="end" and end["status"]=="passed" and end["name"]=="inc-ownership"
            and end["fingerprint"]==fp and end["pid"]==latest["pid"] and counts["pairs"]==len(part)
            and counts["previous"]+counts.get("records",0)==n and 0<=counts["previous"]<=n
            and counts["images"]==6*len(part) and counts["vision"]==(0 if model=="ad" else 6*len(part))
            and counts.get("paired_tower",0)==(16*len(part) if model=="ad" else 0)
            and end["notes"]==dict(expected=n,answers_sha=hashes[str(path)]), "worker ledger")
    return path,part,model,fp,counts


def run(root,stage,out):
    root,out = root.resolve(strict=True),out.resolve()
    require(__debug__ and out.parent==root/"summary" and not out.exists()
            and re.fullmatch(r"[a-zA-Z0-9_-]+",stage), "unsafe output, stage or optimized mode")
    hashes = {}
    pairs,qs,scores = gain.baseline(root,hashes)
    old = gain.parents(root,qs,scores,hashes)
    old.update(worker.paired_parents(root/"dataset",qs,hashes))
    worker.verify_fingerprints(old,hashes)
    base = root/"summary/gain-input"
    cert = load(base/"audit.json",hashes)
    require(hashes[str(base/"audit.json")]==worker.PIXELS and cert["manifest"]==X_MANIFEST
            and sha(read(base/"views.jsonl",hashes))==cert["sha"]["views.jsonl"], "original pixel audit")
    pixels = inc_gain_input.index(root)
    plan = design(pairs,qs,pixels)
    spec = load(root/f"config/{stage}.queue.json",hashes)
    snap = verify_source(root,stage,spec)
    path = root/f"provenance/{stage}/source.json"
    require(spec["stage"]==stage and spec["run"]==str(root) and load(path,hashes)==snap, "queue snapshot")
    hashes[str(path.with_name("source.tar.gz"))] = snap["tar_sha256"]
    lms = {model:tokenizer(model) for model in MODELS}
    rows,seen,bank,shards = [],set(),{},{}
    counts = Counter()
    for job in spec["jobs"]:
        if job["cmd"][0]!="e002.inc_ownership":
            continue
        path,part,model,fp,ledger = shard(root,stage,job,snap["files"],hashes)
        for pid in part:
            require(pid in pairs and (model,pid) not in seen, "duplicate shard member")
            seen.add((model,pid))
        shards[str(path)] = dict(sha256=hashes[str(path)],meta=fp,model=model,counts=ledger)
        with path.open("rb") as stream:
            for z in records(stream,part,model,fp,ledger,lms[model],pairs,plan,qs,scores,old,pixels,bank):
                counts[z["origin"]]+=1
                rows.append(dict(z,shard=path.parents[1].name))
        require(digest(path)==hashes[str(path)], "answer file changed during audit")
    require(len(seen)==720 and len(rows)==28800 and counts["replays"]+counts["reused"]==len(old)==6480
            and counts["new"]==22320, "stage coverage")
    out.mkdir(exist_ok=False)
    table(out/"cases.csv",rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=X_MANIFEST,n=len(pairs),
        source=str(root/"dataset"),stage=stage,counts=dict(counts),inputs=hashes,shards=shards,
        parents={**gain.PARENTS,"paired":["ablate",worker.L6]},sha={"cases.csv":digest(out/"cases.csv")},
        module=digest(__file__),scorer=digest(scoring.__file__),geometry=digest(gain.__file__),
        scope="X binary only. Reference first, query second. Reversed cells retain the question ID of the "
              "original V/N image now in slot one. No diagnostic correctness. Both AD paths execute the "
              "complete paired tower. CPU verifies worker hashes, positions, ranks and readings without "
              "recomputing visual features or embeddings."))
    print(out,len(rows),dict(counts))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--stage",default="ownership01")
    parser.add_argument("--out",type=Path,required=True)
    run(**vars(parser.parse_args()))
