"""J8. Hold a type menu common within each X product and camera.

R1 normal rows are 576 raster or 64 pooled. Query rows are 576 raster or
24 H24-selected positions. AD runs the paired tower but reads no comparison
rows. The Qwen route is shared by index only.
"""
import argparse
import json
from pathlib import Path

import torch

from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_camera_inputs import token
from .inc_label_inputs import (ARMS, MENUS, PARENTS, endpoint, first_replays, inputs,
                               matching, parents, read, require)
from .inc_native import identity, same
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json
from .signals import pool_reference

FILES = ["pilot.json"]+["e002/"+n+".py" for n in (
    "inc_label_grid","inc_label_inputs","inc_camera_inputs","inc_source_swap","inc_native",
    "inc_ablate","inc_relay","cohort","signals","lm","main_table","images","questions",
    "adcopilot","qwen","config","runlog","records")]


def arguments(check=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    if check:
        parser.add_argument("--runs", type=Path, nargs="+", required=True)
        parser.add_argument("--out", type=Path, required=True)
    else:
        parser.add_argument("--pairs", type=Path, required=True)
        parser.add_argument("--model", choices=PARENTS, required=True)
    return vars(parser.parse_args())


def metadata(sample,split,model,proof):
    return dict(schema="e002/label-grid-v1",source=str(sample.run),manifest=sample.manifest_sha256,
                pairs_sha=digest(split),model=model,arms=list(ARMS),menus=list(MENUS),kind="type",
                menu_source="minimum pair_id within product and camera",support="R1",depth=32,
                comparison="computed but omitted" if model=="ad" else "absent",
                selection=proof,parents=PARENTS[model],files={n:digest(EXP/n) for n in FILES})


def routes(ref,qry,cells):
    require(ref.shape==qry.shape and len(qry)==576 and qry.dtype==ref.dtype==torch.bfloat16
            and torch.isfinite(ref).all() and torch.isfinite(qry).all(), "bad raw slots")
    require(cells==sorted(set(cells)) and len(cells)==24 and min(cells)>=0 and max(cells)<576, "H24 cells")
    full = torch.arange(576,device=qry.device)
    short = torch.tensor(cells,device=qry.device)
    refs = {"D":(ref,full),"S":pool_reference(ref,(24,24),8,8)}
    queries = {"D":(qry,full),"S":(qry[short],short)}
    result = {}
    for arm in ARMS:
        r,ri = refs[arm[0]]
        z,zi = queries[arm[1]]
        result[arm] = r,ri,z,zi,dict(ref_anchors=ri.tolist(),query_cells=zi.tolist())
    return result


def record(lm,pack,q,key,sel,model,old,first,ledger):
    arm,menu,qid = key
    prev,link = matching(old,key,q)
    replay = prev is not None and q["pair_id"]==first[arm,menu]
    if arm in ("DD","SS"):
        endpoint(model,sel,prev or old[arm,"base",qid][0],prev is not None)
    if prev is None or replay:
        r = answer_record(lm,pack,q,sel,menu,"R1")
        require(r["answer"]["decode_ok"], "decode positions")
        if replay:
            require(same(r,prev) and r["margin"]==prev["margin"]
                    and json.loads(json.dumps(r["answer"]))==prev["answer"], "nonidentical endpoint replay")
        ledger.add(generations=1,generated_tokens=r["answer"]["steps"],replays=int(replay))
    else:
        r = {k:v for k,v in prev.items() if k not in ("key","status","fingerprint","selection","reused_from")}
        r.update(seconds=0.,reused_from=prev["key"])
        ledger.add(reused=1)
    r.update(test="inc-label-grid",model=model,arm=arm,selection=sel,parent=link,replay=replay)
    return r


@torch.no_grad()
def run(source,pairs,model):
    from .adcopilot import ADHost
    from .qwen import QwenHost
    root,src = run_dir(),source.resolve(strict=True)
    require(root.parents[1]==src.parent/"work" and pairs.resolve()==root/"pairs.json", "private shard required")
    sample = Sample(src)
    batch = selected(sample,pairs)
    donors,qs,coords,proof = inputs(sample)
    old = parents(sample,model)
    first = first_replays(batch,qs,old)
    meta = metadata(sample,pairs,model,proof)
    path = root/"provenance/label-grid.json"
    if not path.exists():
        write_json(path,meta)
    require(meta==read(path), "resume provenance")
    fp = digest(path)
    store = Store(root/"answers/label-grid.jsonl")
    expected = [(arm,m,item["view_id"]+"::type") for p in batch for _,item in sample.sides(p)
                for m in MENUS for arm in ARMS]
    for i,r in enumerate(store.all()):
        require(r["status"]=="passed" and r["fingerprint"]==fp and tuple(r["key"])==expected[i],
                "stale record or order")
    ledger = Ledger("inc-label-grid",run=root,extra=dict(fingerprint=fp))
    ad = model=="ad"
    with stage(ledger,pairs=len(batch),previous=len(store.keys)):
        host = ADHost() if ad else QwenHost()
        lm = host.lm
        for i,p in enumerate(batch):
            refid = p["support"]["R1"]
            ref = load(sample.support_image(refid),host.device)
            if not ad:
                ref_z = host.features(*ref,taps=())["z"]
                ledger.add(ref_vision=1)
            for _,item in sample.sides(p):
                view = item["view_id"]
                qid = view+"::type"
                px = load(sample.data/item["image"],host.device)
                data = coords[view+"::binary"]
                a = data["choices"]["a"]
                require(a["donor"]==refid and data["query_pixels"]==tensor_digest(px[0]), "J7 input")
                if ad:
                    features = host.pair(ref[0],px[0],taps=())
                    ref_z,qry_z = features["ref"]["z"],features["qry"]["z"]
                    ledger.add(paired_tower=1)
                else:
                    qry_z = host.features(*px,taps=())["z"]
                    ledger.add(query_vision=1)
                    require(data["query_z"]==tensor_digest(qry_z), "Qwen query mismatch")
                rows = routes(ref_z,qry_z,a["cells"])
                info = dict(support_view_id=refid,support="R1",ref_pixels=tensor_digest(ref[0]),
                            query_pixels=data["query_pixels"],comparison="off" if ad else "absent",
                            selector_sha=token(data),menu_pair_id=donors[p["pair_id"]])
                for m,q in qs[qid].items():
                    ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
                    pos = lm.positions(ids,host.grid(2) if ad else grid(host.device))
                    for arm,inp in rows.items():
                        key = arm,m,qid
                        if store.has(*key):
                            continue
                        pack,sel = packed_input(host,q,ids,pos,inp,dict(info,row_hashes=identity(inp)))
                        r = record(lm,pack,q,key,sel,model,old,first,ledger)
                        store.put(key,dict(r,fingerprint=fp))
                        ledger.add(records=1)
            progress(f"{model} {i+1}/{len(batch)} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==set(expected), "incomplete shard")
        ledger.notes(answers_sha=digest(store.path),expected=len(expected),selection_sha=proof["file"])


if __name__=="__main__":
    run(**arguments())
