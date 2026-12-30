"""J7. Cross the camera and identity of the normal image at selection and reading.

Qwen records four H24 selections per item. AD consumes the CPU-accepted
selections. Both use the actual 24 query rows and their own 8x8 normal pools.
Only aa and cc are one-reference, correct-camera endpoints.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from . import inc_native as native
from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_camera_inputs import (CELLS, PARENTS, SUP, accepted, allocation, cached, endpoint,
                                parents, ranking, token)
from .inc_relay import selected
from .inc_source_swap import CACHE, indexes, read, require
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json
from .signals import local_deviation, pool_reference

FILES = ["pilot.json"]+["e002/"+k+".py" for k in (
    "inc_camera","inc_camera_inputs","inc_cross","inc_source_swap","inc_native","inc_ablate",
    "inc_relay","config","cohort","images","signals","extract","qwen","adcopilot","main_table",
    "lm","records","runlog")]


def arguments(check=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--model",choices=("qwen","ad"),required=True)
    p.add_argument("--selection",type=Path)
    if check:
        p.add_argument("--runs",type=Path,nargs="+",required=True)
        p.add_argument("--out",type=Path,required=True)
    else:
        p.add_argument("--pairs",type=Path,required=True)
    return vars(p.parse_args())


def metadata(sample, split, model, proof):
    return dict(schema="e002/camera-v1",model=model,source=str(sample.run),manifest=sample.manifest_sha256,
                pairs_sha=digest(split),cells=list(CELLS),parents=PARENTS[model],cache=CACHE,
                selection=proof,files={k:digest(EXP/k) for k in FILES})


def qwen_routes(sample,p,item,index,query,features,donors):
    view = item["view_id"]
    z,dev = cached(sample,p,item,index)
    require(torch.equal(query["z"].cpu(),z), "Qwen query changed")
    choices = {}
    for a,ref in features.items():
        distance = local_deviation(query["h24"],ref["h24"],(24,24))[0].cpu()
        if a in dev:
            require(torch.equal(distance,dev[a]), "H24 cache mismatch")
        route = ranking(dev.get(a,distance))
        choices[a] = dict(route,donor=donors[a],ref_h24=tensor_digest(ref["h24"]),
                          cache=index[SUP[a],view]["file"] if a in dev else None,
                          selected_z=tensor_digest(z[route["cells"]]))
    return dict(qid=view+"::binary",query_z=tensor_digest(z),query_h24=tensor_digest(query["h24"]),
                query_pixels=index["R1",view]["pixels"],choices=choices)


def model_rows(raw):
    """Refuse to mix a changed query with a different reference."""
    base = raw["a"]["qry"]["z"]
    pooled = {}
    for a,obj in raw.items():
        z = obj["ref"]["z"]
        require(z.shape==base.shape and z.size(0)==576 and z.dtype==base.dtype==torch.bfloat16
                and torch.isfinite(z).all() and torch.isfinite(base).all()
                and torch.equal(obj["qry"]["z"],base), "invalid or reference-dependent query")
        r,ri = pool_reference(z,(24,24),8,8)
        pooled[a] = r,ri,tensor_digest(z)
    return base,pooled


def input_rows(z, pooled, row, cell):
    a,b = cell
    r,ri,_ = pooled[b]
    qi = torch.tensor(row["choices"][a]["cells"],device=z.device)
    require(len(qi)==24 and len(ri)==64 and (qi.diff()>0).all() and 0<=qi[0] and qi[-1]<576,
            "invalid selected rows")
    return r,ri,z[qi],qi,dict(ref_anchors=ri.tolist(),query_cells=qi.tolist())


def record(lm,pack,q,model,c,sel,old,first,ledger):
    parent,link = old.get((c,q["question_id"]),(None,None))
    replay = parent is not None and first
    if parent is not None:
        endpoint(model,parent,sel)
    if parent is None or replay:
        r = answer_record(lm,pack,q,sel,"base",SUP[c[1]])
        require(r["answer"]["decode_ok"], "bad decode")
        if replay:
            require(native.same(r,parent) and r["margin"]==parent["margin"]
                    and json.loads(json.dumps(r["answer"]))==parent["answer"], "first pair replay")
        ledger.add(generations=1,replays=int(replay),generated_tokens=r["answer"]["steps"])
    else:
        r = {k:v for k,v in parent.items() if k not in (
            "key","status","parent_keys","caches","selection_support","read_support","reused_from")}
        r.update(seconds=0.,reused_from=parent["key"])
        ledger.add(reused=1)
    r.update(arm=model+"."+c,test="inc-camera",model=model,selection=sel,replay=replay,parent=link,
             diagnostic=c not in ("aa","cc"))
    return r


@torch.no_grad()
def run(source,pairs,model,selection=None):
    from .adcopilot import ADHost
    from .qwen import QwenHost
    root,src = run_dir(),source.resolve(strict=True)
    require(root.parents[1]==src.parent/"work" and pairs.resolve()==root/"pairs.json", "private shard required")
    sample = Sample(src)
    batch = selected(sample,pairs)
    donor_map = allocation(sample)
    index,refhash = indexes(sample)
    qids = {q["question_id"] for p in batch for q in sample.by_pair[p["pair_id"]] if q["kind"]=="binary"}
    accepted_routes,proof = accepted(sample,model,selection,qids)
    old = parents(sample,model,qids)
    meta = metadata(sample,pairs,model,proof)
    path = root/"provenance/camera.json"
    if not path.exists():
        write_json(path,meta)
    require(read(path)==meta, "changed resume provenance")
    fp = digest(path)
    ad = model=="ad"
    store = Store(root/"answers/camera.jsonl")
    expected = {(model+"."+c,"base",qid) for c in CELLS for qid in qids}
    for r in store.all():
        require(r["status"]=="passed" and r["fingerprint"]==fp and tuple(r["key"]) in expected, "stale row")
    if not ad:
        routes = Store(root/"answers/camera-selection.jsonl")
        previous = {}
        for r in routes.all():
            require(r["key"]==[r["data"]["qid"]] and r["status"]=="passed" and r["fingerprint"]==fp,
                    "stale selection")
            previous[r["data"]["qid"]] = r["data"]
    ledger = Ledger("inc-camera",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch),previous=len(store.keys)):
        host = ADHost() if ad else QwenHost()
        lm = host.lm
        for i,p in enumerate(batch):
            donors = donor_map[p["pair_id"]]
            refs = {a:load(sample.support_image(k),host.device) for a,k in donors.items()}
            hashes = {a:tensor_digest(px) for a,(px,_) in refs.items()}
            if not ad:
                features = {a:host.features(*px,taps=(24,)) for a,px in refs.items()}
                require(all(tensor_digest(f["z"])==refhash[donors[a]] for a,f in features.items()), "ref tensor")
                ledger.add(ref_vision=4)
            for _,item in sample.sides(p):
                view = item["view_id"]
                qid = view+"::binary"
                q = sample.by_question[qid]
                px = load(sample.data/item["image"],host.device)
                require(tensor_digest(px[0])==index["R1",view]["pixels"], "query pixels")
                if ad:
                    data = accepted_routes[qid]
                    raw = {a:host.pair(ref[0],px[0],taps=()) for a,ref in refs.items()}
                    ids = host.ids(q["body"])
                    pos = lm.positions(ids,host.grid(2))
                    ledger.add(paired_tower=4)
                else:
                    query = host.features(*px,taps=(24,))
                    data = qwen_routes(sample,p,item,index,query,features,donors)
                    if routes.has(qid):
                        require(previous[qid]==data, "changed selection")
                    else:
                        routes.put((qid,),dict(fingerprint=fp,data=data))
                    raw = {a:dict(ref=f,qry=query) for a,f in features.items()}
                    ids = lm.ids_for(lm.template(q["body"]),[576,576])
                    pos = lm.positions(ids,grid(host.device))
                    ledger.add(query_vision=1,cache_hits=2,local_matches=4)
                require(data["qid"]==qid and data["query_pixels"]==index["R1",view]["pixels"]
                        and {a:t["donor"] for a,t in data["choices"].items()}==donors, "selector provenance")
                z,pooled = model_rows(raw)
                zhash,sig = tensor_digest(z),token(data)
                for c in CELLS:
                    a,b = c
                    key = model+"."+c,"base",qid
                    if store.has(*key):
                        continue
                    inp = input_rows(z,pooled,data,c)
                    info = dict(selector_id=donors[a],support_view_id=donors[b],support=SUP[b],
                                query_pixels=data["query_pixels"],ref_pixels=hashes[b],selection_sha=sig,
                                comparison="off" if ad else "absent",query_z=zhash,ref_z=pooled[b][2],
                                row_hashes=native.identity(inp))
                    pack,sel = packed_input(host,q,ids,pos,inp,info)
                    r = record(lm,pack,q,model,c,sel,old,i==0,ledger)
                    store.put(key,dict(r,fingerprint=fp))
                    ledger.add(records=1)
            progress(f"{model} {i+1}/{len(batch)} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==expected and (ad or routes.keys=={(qid,) for qid in qids}), "incomplete")
        ledger.notes(expected=len(expected),answers_sha=digest(store.path),
                     selection_sha=proof["file"] if ad else digest(routes.path))


if __name__=="__main__":
    run(**arguments())
