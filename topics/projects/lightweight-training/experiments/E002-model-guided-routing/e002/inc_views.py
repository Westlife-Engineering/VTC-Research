"""P5. Native X/R1 location answers in I, H, V and HV for both menus.

Only I reuses answers. Mirror both original RGB inputs before resizing,
rerank at tap 24 and repool the mirrored support, once for both menus.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .cohort import Sample
from .config import EXP, digest, run_dir
from .extract import TAPS
from .inc_cross import cache_file, read, require
from .inc_mirror import VIEWS, encode, source_image
from .inc_native import assemble, identity, same
from .inc_place import NATIVE, VARIANTS, records
from .inc_relay import pair_list, safe_output, selected
from .inc_score import join
from .main_table import answer_record, asked_questions, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json
from .signals import local_deviation, pool_reference, top5_neighbors, topk_stable

TAP = TAPS.index(24)


def arguments(check=False):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "pairs"):
        parser.add_argument("--"+name, type=Path, required=True)
    if check:
        parser.add_argument("--runs", type=Path, nargs="+", required=True)
        parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def parents(sample, ids):
    root = sample.run.parent
    audit = read(root/"summary/x3/audit.json")
    require(audit["waves"] == ["fresh01a","fresh01b","fresh03b"] and audit["source"] == str(sample.run)
            and audit["manifest"] == sample.manifest_sha256, "wrong parent audit")
    questions = {q["question_id"]:q for q in sample.questions if q["kind"]=="location" and q["pair_id"] in ids}
    rows = {}
    for filename,meta in audit["shards"].items():
        path = Path(filename)
        shard = path.parents[1]
        variant = "shift" if shard.parent.name=="fresh03b" else "base"
        spec = shard/"provenance/native.json"
        config,fp = read(spec),digest(spec)
        require(shard.parent.parent==root/"work" and shard.parent.name in audit["waves"]
                and config["source"]==str(sample.run) and config["manifest"]==sample.manifest_sha256
                and config["support"]=="R1" and config["shift"]==(variant=="shift") and NATIVE in config["arms"]
                and config["pairs_sha"]==digest(shard/"pairs.json") and digest(path)==meta["sha256"],"native shard")
        for row in records(path):
            qid = row["question_id"]
            if row["arm"]!=NATIVE or qid not in questions:
                continue
            require((qid,variant) not in rows and row["support"]=="R1" and row["variant"]==variant
                    and row["key"]==[NATIVE,variant,qid] and row["fingerprint"]==fp
                    and row["test"]=="inc-native" and row["status"]=="passed","parent identity")
            join(row,questions[qid])
            rows[qid,variant] = row
    require(set(rows)=={(qid,k) for qid in questions for k in VARIANTS}
            and {q["pair_id"] for q in questions.values() if q["role"]=="normal"}==set(ids),"missing I answers")
    return rows


def metadata(sample, split):
    files = ("pilot.json", *("e002/"+name+".py" for name in (
        "inc_views","inc_views_check","inc_vote","inc_place","inc_mirror","inc_mirror_check","inc_search",
        "inc_native","inc_cross","signals","images","questions","qwen","lm","main_table")))
    return dict(schema="e002/views-v1",source=str(sample.run),manifest=sample.manifest_sha256,
                pairs_sha=digest(split),parent_audit=digest(sample.run.parent/"summary/x3/audit.json"),
                source_files={name:digest(EXP/name) for name in files},support="R1",route=NATIVE)


def cached(sample, item, refid, old, device):
    path = cache_file(sample,item,"R1")
    require(str(path)==old["source"] and digest(path)==old["source_hash"],"cache changed")
    f = torch.load(path,map_location=device,weights_only=True)
    require(f["manifest"]==sample.manifest_sha256 and f["image"]==item["image_sha256"]
            and f["view_id"]==item["view_id"] and f["support_view_id"]==refid and f["support"]=="R1"
            and tuple(f["taps"])==TAPS and f["z"].shape==(576,3584) and f["z"].dtype==torch.bfloat16,
            "cache identity")
    return f


def replay(f, fresh, ref, px):
    dev,cell,sub,each = local_deviation(fresh["h24"],ref["h24"],(24,24))
    _,cos = top5_neighbors(fresh["h24"],ref["h24"],each.argmax(-1))
    require(px["pixels"]==f["pixels_sha256"] and px["z"]==tensor_digest(f["z"])
            and all(torch.equal(value,f[key][TAP]) for key,value in
                    (("dev",dev),("match_cell",cell),("match_sub",sub),("top5_cos",cos))),"I features differ")


def run_pair(host,sample,pair,old,store,ledger,fp,first):
    refid = pair["support"]["R1"]
    ref_raw = source_image(sample.support_image(refid))
    refs = {}
    for v in VIEWS:
        ref,px = encode(host,ref_raw,v,ledger)
        refs[v] = ref,px,pool_reference(ref["z"],(24,24),8,8)
    ledger.add(ref_vision=len(refs))
    lm = host.lm
    for side,item in sample.sides(pair):
        prompts = {k:q for k in VARIANTS for q in asked_questions(sample,item,k) if q["kind"]=="location"}
        if not prompts:
            continue
        qid = prompts["base"]["question_id"]
        witness = first and side=="normal"
        base = old[qid,"base"]["selection"]
        f = cached(sample,item,refid,base,host.device)
        require(f["ref_z"]==refs["I"][1]["z"],"R1 merger changed")
        ledger.add(cache_hits=1)
        raw = source_image(sample.data/item["image"])
        for v,(ref,rpx,(pool,anchors)) in refs.items():
            if all(store.has(qid,k,v) for k in VARIANTS):
                continue
            if v=="I":
                z,dev = f["z"],f["dev"][TAP]
                qpx = dict(original=item["rgb_sha256"],transformed=item["rgb_sha256"],
                           pixels=f["pixels_sha256"],z=tensor_digest(z))
                if witness:
                    fresh,px = encode(host,raw,v,ledger)
                    replay(f,fresh,ref,px)
                    require(px==qpx,"I pixels differ")
                    ledger.add(query_vision=1,global_matches=1,local_matches=1)
            else:
                fresh,qpx = encode(host,raw,v,ledger)
                z = fresh["z"]
                dev = local_deviation(fresh["h24"],ref["h24"],(24,24))[0]
                ledger.add(query_vision=1,local_matches=1)
            ranked = topk_stable(dev,24)
            cells = torch.tensor(sorted(ranked),device=host.device)
            inputs = pool,anchors,z[cells],cells,{}
            common = dict(ranked=ranked,query_cells=cells.tolist(),ref_anchors=anchors.tolist(),
                          row_hashes=identity(inputs),support_view_id=refid,ref_pixels=rpx,query_pixels=qpx,
                          source_hash=base["source_hash"],deviation=dev.tolist())
            for k,q in prompts.items():
                if store.has(qid,k,v):
                    continue
                ids = lm.ids_for(lm.template(q["body"]),[576,576])
                pack = assemble(host,q,ids,lm.positions(ids,grid(host.device)),inputs)
                sel = dict(common,template_sha256=tensor_digest(ids),pos_sha256=tensor_digest(pack.pos))
                parent = old[qid,k]
                if v=="I":
                    require(all(sel[a]==parent["selection"][a] for a in ("query_cells","ref_anchors","row_hashes",
                            "support_view_id","source_hash","template_sha256","pos_sha256")),"I input mismatch")
                if v=="I" and not witness:
                    row = {a:x for a,x in parent.items() if a not in ("key","status","reused_from")}
                    row.update(seconds=0.,reused_from=parent["key"])
                    ledger.add(reused=1)
                else:
                    row = answer_record(lm,pack,q,sel,k,"R1")
                    require(row["answer"]["decode_ok"] and (v!="I" or same(row,parent)),"decode or witness")
                    ledger.add(generations=1,generated_tokens=row["answer"]["steps"],witness=int(v=="I"))
                if v!="I":
                    row.pop("truth_letter")
                    row.pop("truth_semantic")
                row.update(arm=v,menu=q["menu"],test="inc-views",fingerprint=fp,selection=sel)
                store.put((qid,k,v),row)
                ledger.add(records=1)


@torch.no_grad()
def run(args):
    from .qwen import QwenHost
    root,src = run_dir(),args.source.resolve(strict=True)
    safe_output(src,root)
    require(root.parents[1]==src.parent/"work" and args.pairs.resolve()==root/"pairs.json"
            and all((root/x).resolve()==root/x for x in ("answers/views.jsonl","provenance/views.json")),
            "unsafe shard")
    sample = Sample(src)
    pairs = selected(sample,args.pairs)
    old = parents(sample,{p["pair_id"] for p in pairs})
    path = root/"provenance/views.json"
    meta = metadata(sample,args.pairs)
    if path.exists():
        require(read(path)==meta,"resume metadata changed")
    else:
        write_json(path,meta)
    fp = digest(path)
    store = Store(root/"answers/views.jsonl")
    expected = {(qid,k,v) for qid,k in old for v in VIEWS}
    for row in store.all():
        require(tuple(row["key"]) in expected and row["status"]=="passed" and row["fingerprint"]==fp,"stale row")
    if store.keys==expected:
        return
    ledger = Ledger("inc-views",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,previous=len(store.keys)):
        host = QwenHost()
        for i,pair in enumerate(pairs):
            run_pair(host,sample,pair,old,store,ledger,fp,i==0)
            progress(f"inc-views {i+1}/{len(pairs)} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==expected,"incomplete shard")
        ledger.notes(answers_sha=digest(store.path),expected=len(expected))


if __name__=="__main__":
    run(arguments())
