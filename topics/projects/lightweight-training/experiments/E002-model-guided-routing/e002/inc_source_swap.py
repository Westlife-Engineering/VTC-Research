"""J5. Full raster x full raster. Exchange only the normal source, never the question.

AD keeps the raw merger rows at their original AD positions and drops both
comparison blocks. The two R2 factors are product and camera mismatch.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from . import inc_native as native
from .cohort import Sample, view_key
from .config import EXP, digest, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

CELLS = ("r1", "00", "01", "10", "11")
MODELS = ("ad", "qwen")
FILES = ["pilot.json"] + ["e002/"+m+".py" for m in (
    "inc_source_swap", "inc_native", "inc_ablate", "inc_relay", "adcopilot", "qwen",
    "cohort", "main_table", "images", "config", "lm", "records", "runlog")]
PARENTS = {
    "ad": {"r1": ("ablate", "ad-nocmp", "4f7766d38d71c8dc92852ab871bf1e6cdb414fd16fa71222979363efb07bafc7")},
    "qwen": {"r1": ("x1", "full.full", "7ade7f4147b03966901de63c6ae8f2ca598b74b3767ed350f416190d08e394c4"),
             "00": ("x2", "full.full", "4c5a1dffa9db1458ff039b1f27fb9a23d2e0d2cc246ace2d5a343c5c669cc2c6")}}
CACHE = {"R1":"240b6613ef01deb8333012522c6bfa53a0973527d05d79075194e35f719b62ee",
         "R2":"0e210533dd479c5ae5b649878125e30fb5514b92eebd077d9213470cc2de30c1"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def allocation(pairs):
    products = sorted({p["product"] for p in pairs}, key=lambda s: hashlib.sha256(("J5-"+s).encode()).digest())
    directions = {"expand_1": 1, "expand_2": -1}
    cameras = ["C"+str(i) for i in range(1,6)]
    supports = {(p["product"],p["camera"]): p["support"] for p in pairs}
    require(len(products)==18 and len({v for s in supports.values() for v in s.values()})==180 and
            Counter((p["batch"],p["product"],p["camera"]) for p in pairs)==
            Counter({(b,g,c):2 for b in directions for g in products for c in cameras}), "unbalanced design")
    result = {}
    for p in pairs:
        g,c = p["product"],p["camera"]
        d = directions[p["batch"]]
        other = products[(products.index(g)+d)%18]
        shifted = cameras[(cameras.index(c)+d)%5]
        require(p["support"]==supports[g,c] and p["pair_id"] not in result, "unstable source or duplicate")
        result[p["pair_id"]] = {"r1":p["support"]["R1"], "00":p["support"]["R2"],
                               "01":supports[g,shifted]["R2"], "10":supports[other,c]["R2"],
                               "11":supports[other,shifted]["R2"]}
    return result


def indexes(sample):
    by_view, refs = {}, {}
    for sup, lock in CACHE.items():
        path = sample.run.parent/f"acceptance/cache-{sup}.json"
        require(digest(path)==lock,"cache audit changed")
        data = read(path)
        require(data["manifest"]==sample.manifest_sha256 and len(data["inputs"])==720,"cache cohort")
        for r in data["inputs"]:
            k = sup,r["view"]
            require(k not in by_view and refs.setdefault(r["support"],r["ref_z"])==r["ref_z"],"cache identity")
            by_view[k] = r
    require(len(refs)==180,"reference bank")
    return by_view, refs


def parents(sample, model, qids):
    found = {}
    for cell,(table,arm,lock) in PARENTS[model].items():
        file = sample.run.parent/f"summary/{table}/audit.json"
        require(digest(file)==lock,"parent audit hash")
        audit = read(file)
        sup,variant = ("R1","base") if cell=="r1" else ("R2","r2")
        require(audit["source"]==str(sample.run) and audit["manifest"]==sample.manifest_sha256
                and audit["n"]==360 and arm+(".r2" if cell=="00" else "") in audit["arms"],"parent cohort")
        for path,proof in audit["shards"].items():
            src = Path(path)
            require(src.resolve()==src and src.parents[3]==sample.run.parent/"work"
                    and digest(src)==proof["sha256"],"parent raw hash")
            with src.open("rb") as f:
                for line,raw in enumerate(f,1):
                    if b"::binary" not in raw or arm.encode() not in raw:
                        continue
                    row = json.loads(raw)
                    qid = row["question_id"]
                    if row["arm"]!=arm or qid not in qids:
                        continue
                    require((cell,qid) not in found and row["status"]=="passed" and row["support"]==sup
                            and row["key"]==[arm,variant,qid] and row["variant"]==variant and row["kind"]=="binary"
                            and row["asked_id"]==qid and row["answer"]["decode_ok"],"parent identity")
                    found[cell,qid] = row, dict(path=path,sha256=proof["sha256"],line=line,key=row["key"],
                                               fingerprint=row["fingerprint"])
    require(found.keys()=={(c,q) for c in PARENTS[model] for q in qids},"missing parent")
    return found


def query(sample, pair, item, index):
    view = item["view_id"]
    proof = index["R1",view]
    path = sample.run.parent/"cache/features/qwen"/(view_key(view)+".pt")
    require(digest(path)==proof["file"],"Qwen cache hash")
    obj = torch.load(path,map_location="cpu",weights_only=True)
    z = obj["z"]
    require(obj["view_id"]==view and obj["image"]==item["image_sha256"] and obj["support"]=="R1"
            and obj["support_view_id"]==proof["support"]==pair["support"]["R1"]
            and obj["manifest"]==sample.manifest_sha256 and obj["ref_z"]==proof["ref_z"]
            and obj["pixels_sha256"]==proof["pixels"]==index["R2",view]["pixels"]
            and z.shape==(576,3584) and z.dtype==torch.bfloat16 and torch.isfinite(z).all(),"cache mismatch")
    return z


def metadata(sample, split, model):
    return dict(schema="e002/source-swap-v1", source=str(sample.run), manifest=sample.manifest_sha256,
                model=model, pairs_sha=digest(split), cells=list(CELLS), cache=CACHE,
                parents={k:list(v) for k,v in PARENTS[model].items()},
                files={f:digest(EXP/f) for f in FILES})


def endpoint(model, old, sel):
    s = old["selection"]
    require(all(s[k]==sel[k] for k in ("ref_anchors","query_cells","template_sha256","pos_sha256",
                                       "support","support_view_id")), "parent layout")
    if model=="ad":
        require(s["comparison"]=="off" and s["raw_hashes"]==sel["row_hashes"][::2]
                and all(s[k]==sel[k] for k in ("embeds_sha256","query_pixels","ref_pixels","endpoint")), "AD input")
    else:
        require(s["row_hashes"]==sel["row_hashes"],"Qwen input")


@torch.no_grad()
def run(source, pairs, model):
    from .adcopilot import ADHost
    from .qwen import QwenHost
    root, src = run_dir(), source.resolve(strict=True)
    require(root.parents[1]==src.parent/"work" and pairs.resolve()==root/"pairs.json","private shard")
    sample = Sample(src)
    donors = allocation(sample.pairs)
    batch = selected(sample,pairs)
    index,refhash = indexes(sample)
    qids = {q["question_id"] for p in batch for q in sample.by_pair[p["pair_id"]] if q["kind"]=="binary"}
    old = parents(sample,model,qids)
    meta = metadata(sample,pairs,model)
    file = root/"provenance/source_swap.json"
    if not file.exists():
        write_json(file,meta)
    require(read(file)==meta,"resume changed")
    fp = digest(file)
    store = Store(root/"answers/source_swap.jsonl")
    expected = {(model+"."+c,"base",q) for c in CELLS for q in qids}
    for r in store.all():
        require(r["status"]=="passed" and r["fingerprint"]==fp and tuple(r["key"]) in expected,"stale answer")
    ledger = Ledger("inc-source-swap",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch),previous=len(store.keys)):
        ad = model=="ad"
        host = ADHost() if ad else QwenHost()
        lm = host.lm
        allrows = torch.arange(576,device=host.device)
        for i,p in enumerate(batch):
            sources = donors[p["pair_id"]]
            refs = {c:load(sample.support_image(rid),host.device) for c,rid in sources.items()}
            if not ad:
                rv = {c:host.features(*pixels)["z"] for c,pixels in refs.items()}
                require(all(tensor_digest(rv[c])==refhash[rid] for c,rid in sources.items()),"reference cache")
                ledger.add(ref_vision=len(refs))
            for _,item in sample.sides(p):
                view = item["view_id"]
                qid = view+"::binary"
                q = sample.by_question[qid]
                pixels = index["R1",view]["pixels"]
                if ad:
                    px = load(sample.data/item["image"],host.device)[0]
                    require(tensor_digest(px)==pixels,"query pixels")
                    ids = host.ids(q["body"])
                    pos = lm.positions(ids,host.grid(2))
                else:
                    t = query(sample,p,item,index).to(host.device)
                    ids = lm.ids_for(lm.template(q["body"]),[576,576])
                    pos = lm.positions(ids,grid(host.device))
                    ledger.add(cache_hits=1)
                for c,rid in sources.items():
                    sup = "R1" if c=="r1" else "R2"
                    key = model+"."+c,"base",qid
                    if store.has(*key):
                        continue
                    if ad:
                        z = host.pair(refs[c][0],px,taps=())
                        r,t = z["ref"]["z"],z["qry"]["z"]
                        ledger.add(paired_tower=1)
                    else:
                        r = rv[c]
                    inp = (r,allrows,t,allrows,dict(ref_anchors=allrows.tolist(),query_cells=allrows.tolist()))
                    info = dict(support=sup,support_view_id=rid,query_pixels=pixels,ref_pixels=tensor_digest(refs[c][0]),
                                comparison="off" if ad else "absent",row_hashes=native.identity(inp))
                    pack,sel = packed_input(host,q,ids,pos,inp,info)
                    base = old["r1",qid][0]["selection"]
                    require(sel["row_hashes"][2]==(base["raw_hashes"][1] if ad else base["row_hashes"][2]),
                            "query changed with donor")
                    parent,locator = old.get((c,qid),(None,None))
                    replay = parent is not None and i==0
                    if parent is not None:
                        endpoint(model,parent,sel)
                    if parent is None or replay:
                        rec = answer_record(lm,pack,q,sel,"base",sup)
                        require(rec["answer"]["decode_ok"],"decode position")
                        if replay:
                            require(native.same(rec,parent) and json.loads(json.dumps(rec["answer"]))==parent["answer"]
                                    and rec["margin"]==parent["margin"],"endpoint replay")
                        ledger.add(generations=1,replays=int(replay),generated_tokens=rec["answer"]["steps"])
                    else:
                        rec = {k:v for k,v in parent.items() if k not in ("key","status","reused_from")}
                        rec.update(seconds=0.,reused_from=parent["key"])
                        ledger.add(reused=1)
                    rec.update(test="inc-source-swap",arm=key[0],variant="base",model=model,selection=sel,
                               parent=locator,replay=replay,diagnostic=c in CELLS[2:],fingerprint=fp)
                    store.put(key,rec)
                    ledger.add(records=1)
            progress(f"{model} {i+1}/{len(batch)} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==expected,"incomplete answers")
        ledger.notes(expected=len(expected),answers_sha=digest(store.path))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","pairs"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--model",choices=MODELS,required=True)
    run(**vars(parser.parse_args()))
