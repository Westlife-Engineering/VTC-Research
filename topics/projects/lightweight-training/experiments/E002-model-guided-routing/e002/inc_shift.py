"""N9. Single-support integer registration. Bit 1 shifts support, bit 2 query.

Every accepted displacement is re-estimated from the two original RGB arrays.
Unchanged/aliased LM inputs are joined by physical input within question and
route, after re-evaluating the geometry of each distinct pair of images.
"""
import argparse
from pathlib import Path

import torch
from PIL import Image

from . import images, inc_gain, inc_gain_input as original, inc_native, inc_shift_input as shift
from .cohort import Sample
from .config import EXP, digest, run_dir
from .inc_ablate import packed_input
from .inc_cascade import X_MANIFEST
from .inc_relay import selected
from .inc_source_swap import read, require
from .main_table import grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

ROUTES = ("all28", "full")
CELLS = ("00", "10", "01", "11", "rev", "grid14")
FILES = inc_gain.FILES + ["e002/inc_shift.py", "e002/inc_shift_input.py"]
GAIN_INPUT = "4b437cf5851645d24e8be2b31281362a6aefd2326a1e9abf0e84147bb36c3f4b"
SHIFT_INPUT = "b5ca3d3c6507f94268ba98315e48bec64a6f7b7b3f872f98ecd360d78d508d0f"


def metadata(sample, pairs, support):
    folder = sample.run.parent/"summary"
    require(digest(folder/"shift-input/audit.json") == SHIFT_INPUT, "registration audit")
    require(digest(folder/"gain-input/audit.json") == GAIN_INPUT, "original pixel audit")
    return dict(schema="e002/shift-v1", source=str(sample.run), manifest=sample.manifest_sha256,
                pairs_sha=digest(pairs), model="qwen", support=support, cells=list(CELLS),
                routes=list(ROUTES), parent_sha=inc_gain.PARENTS["qwen"][1], original_sha=GAIN_INPUT,
                input_sha=SHIFT_INPUT, files={f:digest(EXP/f) for f in FILES})


def state(host, x, delta, expected, cache, ledger, counter):
    """One cache per source image. Never reuse reference states by support ID alone."""
    require(tuple(expected[k] for k in ("dx","dy")) == delta, "wrong displacement")
    if delta not in cache:
        moved = shift.move(x, delta)
        rgb = original.tone.pixel_hash(moved)
        require(rgb == expected["rgb"], "RGB mismatch")
        px, thw = images.pixels([Image.fromarray(moved)])
        px = px.to(host.device)
        require(thw.tolist()==[[1,48,48]] and px.shape==(2304,1176) and px.dtype==torch.bfloat16
                and tensor_digest(px)==expected["sha"], "processor or transfer mismatch")
        feats = host.features(px, thw.to(host.device), taps=(16,24))
        require(set(feats)=={"h16","h24","z"}, "tower taps")
        cache[delta] = expected, feats, {k:tensor_digest(v) for k,v in feats.items()}
        ledger.add(**{counter:1})
    proof, features, witness = cache[delta]
    require(proof == expected, "inconsistent repeated input")
    return features, witness


def layouts(host, q, r, trial, refs, ledger):
    decision = shift.estimate(q,r)
    require(all(trial[k]==v for k,v in decision.items()), "registration changed")
    moves = shift.arms((decision["dx"],decision["dy"]))
    require(tuple(moves)==CELLS and set(trial["arms"])==set(CELLS), "registration arms")
    queries, used = {}, {}
    for cell, (qd, rd) in moves.items():
        proof = trial["arms"][cell]
        qry, qh = state(host,q,qd,proof["Q"],queries,ledger,"query_vision")
        ref, rh = state(host,r,rd,proof["R"],refs,ledger,"ref_vision")
        key = proof["Q"]["sha"], proof["R"]["sha"]
        if key not in used:
            used[key] = inc_gain.native_layouts(ref,qry)
            ledger.add(matches=1)
        choices, g16, geometry = used[key]
        for route in ROUTES:
            a, ai, v, vi, _ = choices[route]
            inp = a,ai,v,vi,dict(ref_anchors=ai.tolist(),query_cells=vi.tolist())
            info = dict(query_pixels=key[0], ref_pixels=key[1], query_features=qh, ref_features=rh,
                        query_move=list(qd), ref_move=list(rd), comparison="absent",
                        support=trial["support"], support_view_id=trial["support_id"],
                        row_hashes=inc_native.identity(inp), g16=g16,
                        geometry=geometry if route=="all28" else None)
            yield route,cell,inp,info


@torch.no_grad()
def run(source, pairs, support):
    from .qwen import QwenHost

    out, src = run_dir(), source.resolve(strict=True)
    root = src.parent
    require(__debug__ and out.parents[1]==root/"work" and src==root/"dataset"
            and pairs.resolve()==out/"pairs.json", "private shard")
    sample = Sample(src)
    require(sample.manifest_sha256==X_MANIFEST and len(sample.pairs)==360, "X cohort")
    batch = selected(sample,pairs)
    qids = {item["view_id"]+"::binary" for p in batch for _,item in sample.sides(p)}
    require(len(qids)==2*len(batch) and qids<=sample.by_question.keys(), "binary questions")
    old = inc_gain.parents(sample,support,"qwen",qids)
    meta = metadata(sample,pairs,support)
    index, originals = shift.index(root), original.index(root)
    require(index.keys()=={(v,s) for v in sample.items for s in ("R1","R2")}, "input cohort")
    file = out/"provenance/shift.json"
    if not file.exists():
        write_json(file,meta)
    require(read(file)==meta, "changed provenance")
    fp = digest(file)
    store = Store(out/"answers/shift.jsonl")
    expected = [(r,c,item["view_id"]+"::binary") for p in batch for _,item in sample.sides(p)
                for c in CELLS for r in ROUTES]
    previous = {}
    for z in store.all():
        key = tuple(z["key"])
        require(z["status"]=="passed" and z["fingerprint"]==fp and key==expected[len(previous)],
                "stale or non-prefix answer")
        previous[key] = z
    ledger = Ledger("inc-shift",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch),previous=len(previous)):
        host = QwenHost()
        lm = host.lm
        for i,pair in enumerate(batch):
            rid = pair["support"][support]
            r = original.image(sample.support_image(rid),originals[rid])
            refs = {}
            for role,item in sample.sides(pair):
                view = item["view_id"]
                qid = view+"::binary"
                q = sample.by_question[qid]
                trial = index[view,support]
                require(q["prefix"]==lm.prefix and q["kind"]=="binary" and trial["support_id"]==rid
                        and q["pair_id"]==trial["pair_id"]==pair["pair_id"] and role==q["role"]
                        and trial["side"]==("N" if role=="normal" else "V"), "trial identity")
                require(trial["arms"]["00"]["Q"]["sha"]==originals[view]["sha0"]
                        and trial["arms"]["00"]["R"]["sha"]==originals[rid]["sha0"], "00 pixels")
                x = original.image(sample.data/item["image"],originals[view])
                ids = lm.ids_for(lm.template(q["body"]),[576,576])
                pos = lm.positions(ids,grid(host.device))
                done = {}
                for route,cell,inp,info in layouts(host,x,r,trial,refs,ledger):
                    key = route,cell,qid
                    packed,sel = packed_input(host,q,ids,pos,inp,info)
                    rec = inc_gain.answer(lm,packed,q,sel,key,i==0,old,done,ledger,previous.get(key))
                    if key not in previous:
                        rec.update(test="inc-shift",model="qwen",fingerprint=fp)
                        store.put(key,rec)
                        ledger.add(records=1)
            progress(f"shift {support} {i+1}/{len(batch)} {len(store.keys)}/{len(expected)}",run=out)
        require(store.keys==set(expected), "incomplete answers")
        ledger.notes(expected=len(expected),answers_sha=digest(store.path))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    run(**vars(p.parse_args()))
