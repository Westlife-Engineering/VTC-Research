"""N7. Within-question 2x2 contrast intervention. Query bit first.

Each Qwen image state goes through all 32 blocks once per item (per pair
for references). Recompute both matches and all selections for every cell.
AD uses the complete paired tower but omits both comparison spans at readout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from . import inc_cascade, inc_gain_input, inc_hot, inc_native
from .cohort import Sample
from .config import EXP, digest, run_dir
from .inc_ablate import packed_input
from .inc_relay import selected
from .inc_source_swap import read, require
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

CELLS = ("00", "10", "01", "11")
ROUTES = {"qwen": ("all28", "global", "full"), "ad": ("ad",)}
PARENTS = {
    "qwen": ("short", "0e56b7539fb0f89949d94c0945406d843ec86d55aa58a32680a32d9c3d7ed264"),
    "ad": ("source-swap", "9f6a9b589fdb63b89c7a3445a0743eef0297e1dd409c1591d2301341b729ea13"),
}
FILES = ["pilot.json"] + ["e002/"+m+".py" for m in (
    "inc_gain", "inc_gain_input", "inc_tone_float", "inc_tone", "images",
    "inc_hot", "inc_cascade", "inc_cascade_outcomes", "inc_direct", "inc_search",
    "inc_context", "inc_rank", "inc_routes", "features", "signals", "inc_source_swap",
    "inc_native", "inc_ablate", "inc_relay", "adcopilot", "qwen", "cohort",
    "main_table", "config", "lm", "records", "runlog")]


def metadata(sample, pairs, support, model):
    return dict(schema="e002/gain-v1", source=str(sample.run), manifest=sample.manifest_sha256,
                pairs_sha=digest(pairs), model=model, support=support, cells=list(CELLS),
                routes=list(ROUTES[model]), parent_sha=PARENTS[model][1],
                input_sha=digest(sample.run.parent/"summary/gain-input/audit.json"),
                files={f:digest(EXP/f) for f in FILES})


def parents(sample, support, model, qids):
    name, lock = PARENTS[model]
    path = sample.run.parent/f"summary/{name}/audit.json"
    require(digest(path)==lock, "changed parent audit")
    audit = read(path)
    require(audit["source"]==str(sample.run) and audit["manifest"]==sample.manifest_sha256
            and audit["n"]==len(sample.pairs)==360, "parent cohort")
    if model=="ad":
        routes = {"ad.r1" if support=="R1" else "ad.00": "ad"}
        variant = "base"
    else:
        routes = {inc_hot.INPUT[r]:r for r in ROUTES[model]}
        variant = "base" if support=="R1" else "r2"
    found = {}
    for filename,proof in audit["shards"].items():
        path = Path(filename)
        require(path.resolve()==path and path.parents[3]==sample.run.parent/"work"
                and digest(path)==proof["sha256"], "parent raw hash")
        with path.open("rb") as f:
            for i,line in enumerate(f,1):
                if b"::binary" not in line:
                    continue
                row = json.loads(line)
                qid, arm = row["question_id"], row["arm"]
                if qid not in qids or arm not in routes or row["variant"]!=variant:
                    continue
                key = routes[arm],qid
                require(key not in found and row["key"]==[arm,variant,qid] and row["status"]=="passed"
                        and row["support"]==support and row["asked_id"]==qid and row["kind"]=="binary"
                        and row["answer"]["decode_ok"], "parent identity")
                found[key] = row,dict(path=filename,sha256=proof["sha256"],line=i,key=row["key"],
                                      fingerprint=row["fingerprint"])
    require(found.keys()=={(r,q) for r in ROUTES[model] for q in qids}, "incomplete parent")
    return found


def states(host, model, path, record):
    result = {}
    for state,px in inc_gain_input.pixels(path,record).items():
        require(px.device.type=="cpu" and px.dtype==torch.bfloat16 and px.shape==(2304,1176), "input shape")
        px = px.to(host.device)
        sha = tensor_digest(px)
        require(sha==record["sha"+state], "tower input")
        if model=="ad":
            result[state] = sha,px,None
        else:
            f = host.features(px,grid(host.device)[:1],taps=(16,24))
            result[state] = sha,f,{k:tensor_digest(t) for k,t in f.items()}
    require(result.keys()=={"0","1"}, "both states required")
    return result


def native_layouts(ref, qry):
    layers = {}
    for k in (16,24):
        layers[k], diagnostic = inc_cascade.measure(qry[f"h{k}"],ref[f"h{k}"],k)
        if k==16:
            g16 = diagnostic["g16"]["score"]
    geometry = dict(dev16=layers[16]["dev"].tolist(), dev24=layers[24]["dev"].tolist(),
                    cos16=layers[16]["top5_cos"][:,0].tolist())
    layouts = {route:inc_hot.build(route,layers,qry["z"],ref) for route in ROUTES["qwen"]}
    return layouts, g16, geometry


def layouts(host, model, references, queries, cell, ledger):
    rp, ref, rh = references[cell[1]]
    qp, qry, qh = queries[cell[0]]
    if model=="ad":
        z = host.pair(ref,qry,taps=())
        ledger.add(paired_tower=1)
        r,v = z["ref"]["z"], z["qry"]["z"]
        rows = torch.arange(576,device=host.device)
        choices = {"ad":(r,rows,v,rows,None)}
        rh, qh = dict(z=tensor_digest(r)), dict(z=tensor_digest(v))
        g16 = geometry = None
    else:
        choices,g16,geometry = native_layouts(ref,qry)
    for route,(r,ri,v,vi,_) in choices.items():
        inp = r,ri,v,vi,dict(ref_anchors=ri.tolist(),query_cells=vi.tolist())
        info = dict(ref_pixels=rp,query_pixels=qp,ref_features=rh,query_features=qh,
                    comparison="off" if model=="ad" else "absent",row_hashes=inc_native.identity(inp),
                    g16=g16,geometry=geometry if route=="all28" else None)
        yield route, inp, info


def endpoint(parent, sel):
    fields = ("support","support_view_id","ref_anchors","query_cells","template_sha256","pos_sha256","row_hashes")
    if sel["comparison"]=="off":
        fields += ("comparison","ref_pixels","query_pixels","embeds_sha256","endpoint")
    require(all(sel[k]==parent["selection"][k] for k in fields), "00 layout changed")


def answer(lm, packed, q, sel, key, first, old, done, ledger, previous=None):
    route, cell, qid = key
    # Match the complete physical input within a single question and route.
    signature = (route, qid, sel["template_sha256"], sel["pos_sha256"], sel["embeds_sha256"])
    alias, prior = done.get(signature,(None,None))
    replay = first and cell=="00"
    locator = None
    if cell=="00":
        parent,locator = old[route,qid]
        endpoint(parent,sel)
        if not replay:
            prior = parent
    if alias is not None:
        require(sel["row_hashes"]==prior["selection"]["row_hashes"], "ambiguous layout")
    if previous is not None:
        require(previous["selection"]==sel and previous["alias"]==alias and previous["parent"]==locator
                and previous["replay"]==replay and previous["answer"]["decode_ok"], "resume mismatch")
        rec = previous
    elif prior is not None:
        reused = prior["key"] if alias is None else [route,alias,qid]
        rec = {k:v for k,v in prior.items() if k not in ("key","status","diagnostic")}
        rec.update(selection=sel,reused_from=reused,seconds=0.)
        ledger.add(reused=1)
    else:
        rec = answer_record(lm,packed,q,sel,cell,sel["support"])
        require(rec["answer"]["decode_ok"], "decode positions")
        ledger.add(generations=1,replays=int(replay),generated_tokens=rec["answer"]["steps"])
    if replay:
        require(inc_native.same(rec,parent) and json.loads(json.dumps(rec["answer"]))==parent["answer"]
                and rec["margin"]==parent["margin"], "00 answer replay")
    rec.update(arm=route,variant=cell,parent=locator,replay=replay,alias=alias)
    done.setdefault(signature,(cell,rec))
    return rec


@torch.no_grad()
def run(source, pairs, support, model):
    from .adcopilot import ADHost
    from .qwen import QwenHost

    out, src = run_dir(), source.resolve(strict=True)
    root = src.parent
    require(out.parents[1]==root/"work" and src==root/"dataset" and pairs.resolve()==out/"pairs.json",
            "private shard")
    sample = Sample(src)
    batch = selected(sample,pairs)
    qids = {item["view_id"]+"::binary" for pair in batch for _,item in sample.sides(pair)}
    require(len(qids)==2*len(batch) and qids<=sample.by_question.keys(), "binary questions")
    old = parents(sample,support,model,qids)
    meta = metadata(sample,pairs,support,model)
    index = inc_gain_input.index(root)
    require(index.keys()==sample.items.keys()|sample.support_rows.keys(), "input cohort")
    file = out/"provenance/gain.json"
    if not file.exists():
        write_json(file,meta)
    require(read(file)==meta, "changed provenance")
    fp = digest(file)
    store = Store(out/"answers/gain.jsonl")
    expected = {(r,c,q) for r in ROUTES[model] for c in CELLS for q in qids}
    previous = {}
    for row in store.all():
        key = tuple(row["key"])
        require(row["status"]=="passed" and row["fingerprint"]==fp and key in expected, "stale answer")
        previous[key] = row
    ledger = Ledger("inc-gain",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch),previous=len(previous)):
        ad = model=="ad"
        host = ADHost() if ad else QwenHost()
        lm = host.lm
        for i,pair in enumerate(batch):
            rid = pair["support"][support]
            refs = states(host,model,sample.support_image(rid),index[rid])
            if not ad:
                ledger.add(ref_vision=2)
            for _,item in sample.sides(pair):
                view = item["view_id"]
                qid = view+"::binary"
                q = sample.by_question[qid]
                require(q["prefix"]==lm.prefix and q["kind"]=="binary" and q["pair_id"]==pair["pair_id"], "prompt")
                queries = states(host,model,sample.data/item["image"],index[view])
                if not ad:
                    ledger.add(query_vision=2)
                ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
                pos = lm.positions(ids,host.grid(2) if ad else grid(host.device))
                done = {}
                for cell in CELLS:
                    for route,inp,info in layouts(host,model,refs,queries,cell,ledger):
                        key = route,cell,qid
                        info.update(support=support,support_view_id=rid)
                        pack,sel = packed_input(host,q,ids,pos,inp,info)
                        rec = answer(lm,pack,q,sel,key,i==0,old,done,ledger,previous.get(key))
                        if key not in previous:
                            rec.update(test="inc-gain",model=model,fingerprint=fp)
                            store.put(key,rec)
                            ledger.add(records=1)
            progress(f"{model} {support} {i+1}/{len(batch)} {len(store.keys)}/{len(expected)}",run=out)
        require(store.keys==expected, "incomplete answers")
        ledger.notes(expected=len(expected),answers_sha=digest(store.path))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    p.add_argument("--model",choices=tuple(ROUTES),required=True)
    run(**vars(p.parse_args()))
