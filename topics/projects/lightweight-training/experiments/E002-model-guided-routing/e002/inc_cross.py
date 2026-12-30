"""J1. Cross the H24 selector's support and native R1/R2 input reference.

Use the original two diagonal records. Replay the first binary question in
each shard at both budgets under both original supports. All off-diagonal
answers are fresh, binary-only diagnostics. Never creates or updates caches.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from . import inc_native as native, inc_routes as routes
from .cohort import Sample, view_key
from .config import EXP, digest, run_dir
from .images import load
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

BUDGETS = {"late24.pool":16, "late24.avg64":64}
SUPPORTS = ("R1","R2")
CELLS = ("11","22","12","21")
WAVES = {"R1":("fresh01a","fresh01b"), "R2":("fresh02a","fresh02b")}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def arguments(check=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--pairs",type=Path,required=True)
    if check:
        parser.add_argument("--runs",type=Path,nargs="+",required=True)
        parser.add_argument("--output",type=Path,required=True)
        parser.add_argument("--frozen",type=Path,help="Original parent cases.csv, both budgets at R1")
    return parser.parse_args()


def name(b,cell):
    return f"{b}.s{cell[0]}r{cell[1]}"


def parents(sample, ids, choices=False):
    """Check exact queue, pinned source, command, accepted stage and diagonal record IDs."""
    root = sample.run.parent
    rows, provenance = {}, {}
    for sup,waves in WAVES.items():
        for wave in waves:
            queue = root/f"config/{wave}.queue.json"
            snap = root/f"provenance/{wave}/source.json"
            cfg = read(queue)
            require(cfg["stage"] == wave and cfg["run"] == str(root)
                    and digest(snap) == cfg["source_hash"], "source snapshot")
            sources = read(snap)["files"]
            for job in cfg["jobs"]:
                shard = root/"work"/wave/job["name"]
                split = shard/"pairs.json"
                keep = set(read(split))
                if not keep.intersection(ids):
                    continue
                cmd = job["cmd"]
                meta_file = shard/"provenance/native.json"
                m, fp = read(meta_file), digest(meta_file)
                cmd0 = ["e002.inc_native","--source",str(sample.run),"--pairs",str(split),
                        "--cache",str(root/"cache")]
                if sup == "R2":
                    cmd0 += ["--support",sup]
                latest = read(shard/"logs/latest.json")
                end = json.loads((shard/"logs/timing.jsonl").read_text().splitlines()[-1])
                path = shard/"answers/native.jsonl"
                require(str(shard)==job["run"] and latest["passed"] and latest["stage"]==wave and latest["code"]==0
                        and latest["argv"][-len(cmd):] == cmd == cmd0+["--arms",*m["arms"]]
                        and m["kinds"] == ["binary","type","location"] and set(BUDGETS) <= set(m["arms"])
                        and m["support"]==sup and not m["shift"] and m["source"] == str(sample.run)
                        and m["module"]==sources["e002/inc_native.py"] and m["routes"]==sources["e002/inc_routes.py"]
                        and digest(split)==m["pairs_sha"]==job["pairs_sha256"] and len(keep)==job["n"]
                        and sample.manifest_sha256==m["manifest"]==job["data_sha256"]
                        and m["pilot"] == digest(EXP/"pilot.json") and end["fingerprint"]==fp
                        and end["event"]=="end" and end["status"]=="passed"
                        and end["notes"]["answers_sha"]==digest(path), "unverified parent shard")
                provenance[str(shard)] = dict(meta=fp,queue=digest(queue),answers=end["notes"]["answers_sha"],
                                              source=cfg["source_hash"],pairs=m["pairs_sha"])
                with path.open() as stream:
                    for line in stream:
                        r = json.loads(line)
                        b,qid = r["arm"],r["question_id"]
                        if b not in BUDGETS or r["pair_id"] not in ids or (not choices and r["kind"]!="binary"):
                            continue
                        key = (sup,b,qid)
                        variant = "base" if sup=="R1" else "r2"
                        require(key not in rows and r["fingerprint"]==fp and r["status"]=="passed"
                                and r["test"]=="inc-native" and r["pair_id"] in keep and r["support"]==sup
                                and r["variant"]==variant and r["key"]==[b,variant,qid] and r["answer"]["decode_ok"],
                                "bad original answer")
                        rows[key] = r
    expected = {(s,b,q["question_id"]) for s in SUPPORTS for b in BUDGETS for q in sample.questions
                if q["pair_id"] in ids and (choices or q["kind"]=="binary")}
    require(set(rows)==expected, "missing original records")
    return rows,provenance


def cache_file(sample, item, sup):
    folder = "features" if sup=="R1" else "features-r2"
    return sample.run.parent/"cache"/folder/"qwen"/(view_key(item["view_id"])+".pt")


def cache_data(sample, pair, item, device):
    records,meta = {},{}
    for sup in SUPPORTS:
        path = cache_file(sample,item,sup)
        z = torch.load(path,map_location=device,weights_only=True)
        require(z["manifest"]==sample.manifest_sha256 and z["image"]==item["image_sha256"]
                and z["view_id"]==item["view_id"] and z["support"]==sup
                and z["support_view_id"]==pair["support"][sup] and tuple(z["taps"])==native.TAPS
                and z["z"].shape==(576,3584) and z["z"].dtype==torch.bfloat16 and bool(torch.isfinite(z["z"]).all()),
                "cache identity or dtype")
        records[sup] = z
        meta[sup] = dict(source=str(path),source_hash=digest(path),support_view_id=z["support_view_id"],
                         support_image=sample.support_rows[z["support_view_id"]]["image_sha256"],
                         query_z=tensor_digest(z["z"]),ref_z=z["ref_z"],pixels=z["pixels_sha256"])
    a,b = meta.values()
    require(a["support_view_id"]!=b["support_view_id"] and a["pixels"]==b["pixels"]
            and a["query_z"]==b["query_z"] and torch.equal(records["R1"]["z"].view(torch.uint8),
                    records["R2"]["z"].view(torch.uint8)), "different query or identical supports")
    return records,meta


def metadata(sample, ids, parents_meta, pairs_sha):
    return dict(schema="e002/cross-v1",source=str(sample.run),manifest=sample.manifest_sha256,
                pairs=ids,pairs_sha=pairs_sha,parents=parents_meta,budgets=BUDGETS,cells=list(CELLS),
                source_files={fname:digest(EXP/fname) for fname in
                    ("pilot.json","e002/inc_cross.py","e002/inc_native.py","e002/inc_routes.py",
                     "e002/inc_options.py","e002/main_table.py","e002/lm.py","e002/signals.py")})


def keys(rows):
    return {(name(b,c),"base",qid) for s,b,qid in rows if s=="R1" for c in CELLS}


def combine(selected_input, reference_input):
    _,_,v,vi,q = selected_input
    r,ri,_,_,ref = reference_input
    require(q["ref_mode"] == ref["ref_mode"] and q["query_mode"] == ref["query_mode"]=="late24"
            and ref["reference"]["source"]==q["reference"]["source"]=="pool", "invalid crossed routes")
    sel = dict(q,reference=ref["reference"],reference_stats=ref["reference_stats"],ref_anchors=ref["ref_anchors"])
    return r,ri,v,vi,sel


@torch.no_grad()
def run(args):
    from .qwen import QwenHost
    root,src = run_dir(),args.source.resolve(strict=True)
    require(not root.is_relative_to(src) and not root.is_relative_to(src.parent/"cache")
            and all(not root.is_relative_to(src.parent/"work"/w) for waves in WAVES.values() for w in waves),
            "unsafe output")
    sample = Sample(src)
    pairs = selected(sample,args.pairs)
    ids = [p["pair_id"] for p in pairs]
    rows,files = parents(sample,set(ids))
    meta = metadata(sample,ids,files,digest(args.pairs))
    path = root/"provenance/cross.json"
    if path.exists():
        require(read(path)==meta,"resume metadata changed")
    else:
        write_json(path,meta)
    fp = digest(path)
    store = Store(root/"answers/cross.jsonl")
    expected = keys(rows)
    for row in store.all():
        require(tuple(row["key"]) in expected and row["status"]=="passed" and row["fingerprint"]==fp,"stale row")
    ledger = Ledger("inc-cross",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(pairs),previous=len(store.keys)):
        host = QwenHost()
        lm = host.lm
        for i,pair in enumerate(pairs):
            refs = {sup:host.features(*load(sample.support_image(pair["support"][sup]),host.device))["z"]
                    for sup in SUPPORTS}
            hashes = {s:tensor_digest(z) for s,z in refs.items()}
            ledger.add(ref_vision=2)
            for side,item in sample.sides(pair):
                data,info = cache_data(sample,pair,item,host.device)
                require(all(info[s]["ref_z"]==hashes[s] for s in SUPPORTS),"reference tensor changed")
                ledger.add(cache_hits=2)
                q, = [q for q in sample.questions_of(item["view_id"]) if q["kind"]=="binary"]
                qid = q["question_id"]
                full = lm.ids_for(lm.template(q["body"]),[576,576])
                pos = lm.positions(full,grid(host.device))
                for b in BUDGETS:
                    diag = {s:routes.route(b,data[s],refs[s],item["resized_sha256"]) for s in SUPPORTS}
                    for c in CELLS:
                        sel_sup,read_sup = "R"+c[0],"R"+c[1]
                        arm = name(b,c)
                        inp = combine(diag[sel_sup],diag[read_sup])
                        packed = native.assemble(host,q,full,pos,inp)
                        a,r = rows[sel_sup,b,qid],rows[read_sup,b,qid]
                        sel = dict(inp[-1],row_hashes=native.identity(inp),support=read_sup,
                                   support_view_id=pair["support"][read_sup],source=info[sel_sup]["source"],
                                   source_hash=info[sel_sup]["source_hash"],pos_sha256=tensor_digest(packed.pos),
                                   template_sha256=tensor_digest(full))
                        require(sel["row_hashes"] == r["selection"]["row_hashes"][:2]+a["selection"]["row_hashes"][2:]
                                and sel["query_cells"] == a["selection"]["query_cells"]
                                and sel["pos_sha256"]==a["selection"]["pos_sha256"] and
                                sel["template_sha256"]==a["selection"]["template_sha256"], "cross input mismatch")
                        own = sel_sup == read_sup
                        if own:
                            require(sel == a["selection"], "original selection mismatch")
                        replay = own and i==0 and side=="normal"
                        key = (arm,"base",qid)
                        if store.has(*key):
                            continue
                        if own and not replay:
                            record = {k:v for k,v in a.items() if k not in ("key","status","reused_from")}
                            record.update(seconds=0.,reused_from=a["key"])
                            ledger.add(reused=1)
                        else:
                            record = answer_record(lm,packed,q,sel,"base",read_sup)
                            require(record["answer"]["decode_ok"], "decode position")
                            if replay:
                                require(native.same(record,a), "diagonal replay")
                            ledger.add(generations=1,generated_tokens=record["answer"]["steps"],witness=int(replay))
                        record.update(variant="base",arm=arm,test="inc-cross",fingerprint=fp,selection=sel,
                                      selection_support=sel_sup,read_support=read_sup,caches=info,replay=replay,
                                      diagnostic=not own,parent_keys=[a["key"],r["key"]])
                        store.put(key,record)
                        ledger.add(records=1)
            progress(f"{i+1}/{len(pairs)} {pair['pair_id']} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==expected,"missing records")
        ledger.notes(expected=len(expected),answers_sha=digest(store.path))


if __name__=="__main__":
    run(arguments())
