"""N8 / S6. Transplant four entire corner windows in the BF16 processor output.

H7 is still window-local. Record hashes of its two partitions so acceptance
can check each corner against the donor's own 00, even across shards. Z shifts
refer to the same twelve *original* Qwen cells on both towers. Only fixed28
also uses those coordinates and the original g16 for answering and scoring.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from . import inc_corner_input, inc_gain, inc_gain_input, inc_hot, inc_native
from .cohort import Sample
from .config import EXP, digest, run_dir
from .inc_ablate import packed_input
from .inc_cascade import X_MANIFEST
from .inc_corner_input import CELLS, CORNERS
from .inc_relay import selected
from .inc_source_swap import read, require
from .main_table import grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

ROUTES = {"qwen": (*inc_gain.ROUTES["qwen"], "fixed28"), "ad": ("ad",)}
FILES = inc_gain.FILES + ["e002/inc_corner_input.py", "e002/inc_corner.py"]
GAIN_INPUT = "4b437cf5851645d24e8be2b31281362a6aefd2326a1e9abf0e84147bb36c3f4b"
INNER = tuple(sorted(set(range(576)).difference(CORNERS)))


def metadata(sample, pairs, support, model):
    return dict(schema="e002/corner-v1", source=str(sample.run), manifest=sample.manifest_sha256,
                pairs_sha=digest(pairs), model=model, support=support, cells=list(CELLS),
                routes=list(ROUTES[model]), parent_sha=inc_gain.PARENTS[model][1],
                native_sha=inc_gain.PARENTS["qwen"][1],
                input_sha=digest(sample.run.parent/"summary/corner-input/audit.json"),
                files={f:digest(EXP/f) for f in FILES})


def pixels(path, sha):
    px = inc_hot.load(path)[0]
    require(px.device.type == "cpu" and px.dtype == torch.bfloat16 and px.shape == (2304,1176)
            and tensor_digest(px) == sha, "original BF16 pixels")
    return px


def states(sample, view, index, cache):
    """Keep loaded donor patches only for this pair's two recipients."""
    def original(key):
        if key not in cache:
            cache[key] = pixels(sample.data/sample.items[key]["image"], index[key,"00"]["sha"])
        return cache[key]

    base = original(view)
    for cell in CELLS:
        row = index[view,cell]
        donor = row["donor"]
        require((row["view_id"], row["cell"]) == (view,cell)
                and (donor == view) == (cell == "00"), "corner donor")
        query = base if cell == "00" else inc_corner_input.mix(base, original(donor))
        require(query.shape == base.shape and query.dtype == torch.bfloat16
                and tensor_digest(query) == row["sha"], "transplanted BF16 pixels")
        yield row, query


def shift(original, changed):
    """Relative L2 and cosine distance, both across the entire flattened region."""
    a, b = original.flatten().double(), changed.flatten().double()
    na, nb = a.norm(), b.norm()
    require(float(na) > 0 and float(nb) > 0, "empty region")
    relative = float((b-a).norm()/na)
    cosine = float((1-torch.dot(a,b)/(na*nb)).clamp(0,2)) if relative else 0.
    return relative, cosine


def witness(qry, corner_ids, inner_ids, fixed, clean):
    corner = qry["h7"].index_select(0,corner_ids)
    inner_sha = tensor_digest(qry["h7"].index_select(0,inner_ids))
    z = qry["z"].index_select(0,fixed)
    if not clean:
        clean.update(corner=corner, inner=inner_sha, z=z)
    require(inner_sha == clean["inner"], "H7 outside transplanted windows changed")
    h7_l2, h7_cos = shift(clean["corner"],corner)
    z_l2, z_cos = shift(clean["z"],z)
    return dict(h7_corner=tensor_digest(corner), h7_inner=inner_sha, h7_l2=h7_l2, h7_cos=h7_cos,
                z_fixed=tensor_digest(z), z_l2=z_l2, z_cos=z_cos)


def hashes(features):
    return {k:tensor_digest(features[k]) for k in ("h16","h24","z") if k in features}


def reference(host, model, px, ledger):
    px = px.to(host.device)
    if model == "ad":
        return px, None
    ref = host.features(px,grid(host.device)[:1],taps=(16,24))
    ledger.add(ref_vision=1)
    return ref, hashes(ref)


def layouts(host, model, reference_state, stream, native, ledger):
    """One complete query tower per cell. Reuse it for every decoder layout."""
    parent, locator = native
    cells = parent["selection"]["query_cells"]
    require(len(cells) == 12 and cells == sorted(set(cells)) and 0 <= cells[0] <= cells[-1] < 576,
            "original Qwen cells")
    fixed, corner, inner = [torch.tensor(ids,device=host.device) for ids in (cells,CORNERS,INNER)]
    ref_input, ref_hashes = reference_state
    clean = {}
    for expected, (row, px) in zip(CELLS,stream,strict=True):
        cell = row["cell"]
        require(cell == expected, "corner cell order")
        query = px.to(host.device)
        if model == "ad":
            pair = host.pair(ref_input,query,taps=(7,))
            ledger.add(paired_tower=1)
            ref, qry = pair["ref"], pair["qry"]
            ref_hashes = hashes(ref)
            all_rows = torch.arange(576,device=host.device)
            choices = {"ad":(ref["z"],all_rows,qry["z"],all_rows,None)}
            g16 = geometry = None
        else:
            qry = host.features(query,grid(host.device)[:1],taps=(7,16,24))
            ledger.add(query_vision=1)
            choices,g16,geometry = inc_gain.native_layouts(ref_input,qry)
            r,ri,_,vi,_ = choices["all28"]
            if cell == "00":
                require(torch.equal(fixed,vi), "original consensus changed")
                clean_g16 = g16
            choices["fixed28"] = r,ri,qry["z"].index_select(0,fixed),fixed,None
        proof = witness(qry,corner,inner,fixed,clean)
        info = dict(query_pixels=row["sha"], donor=row["donor"], z_cells=cells, z_source=locator,
                    ref_features=ref_hashes, query_features=hashes(qry),
                    comparison="off" if model=="ad" else "absent", **proof)
        require(tuple(choices) == ROUTES[model], "corner route order")
        for route,(r,ri,v,vi,_) in choices.items():
            inp = r,ri,v,vi,dict(ref_anchors=ri.tolist(),query_cells=vi.tolist())
            yield route,cell,inp,dict(info, row_hashes=inc_native.identity(inp),
                                      g16=clean_g16 if route=="fixed28" else g16,
                                      geometry=geometry if route=="all28" else None)


def answer(lm, packed, q, sel, key, first, old, done, ledger, previous=None):
    """Prefer this cell's all28, then the earliest identical input in this question."""
    route, cell, qid = key
    signature = ("template_sha256","pos_sha256","embeds_sha256")
    preferred = ("all28",cell,qid)
    alias = next((k for k in (preferred,*done) if k in done and k[2] == qid
                  and all(sel[a] == done[k]["selection"][a] for a in signature)),None)
    if route == "fixed28" and cell == "00":
        require(alias == preferred, "original fixed28 differs from all28")
    if alias is None:
        # N7 checks the old row identities, replays each shard's first pair
        # and reuses subsequent endpoints. Cross-route reuse is handled here.
        rec = inc_gain.answer(lm,packed,q,sel,key,first,old,{},ledger,previous)
    else:
        prior = done[alias]
        require(sel["row_hashes"] == prior["selection"]["row_hashes"], "ambiguous input alias")
        rec = {k:v for k,v in prior.items() if k not in ("key","status")}
        rec.update(arm=route,variant=cell,selection=sel,parent=None,replay=False,
                   alias=list(alias),reused_from=list(alias),seconds=0.)
        if previous is None:
            ledger.add(reused=1)
        else:
            require(all(previous[k] == v for k,v in json.loads(json.dumps(rec)).items()),
                    "resumed alias drift")
            rec = previous
    done[key] = rec
    return rec


@torch.no_grad()
def run(source, pairs, support, model):
    from .adcopilot import ADHost
    from .qwen import QwenHost

    out, src = run_dir(), source.resolve(strict=True)
    root = src.parent
    require(__debug__ and out.parents[1] == root/"work" and src == root/"dataset"
            and pairs.resolve() == out/"pairs.json", "private shard")
    sample = Sample(src)
    require(sample.manifest_sha256 == X_MANIFEST and len(sample.pairs) == 360, "X cohort")
    batch = selected(sample,pairs)
    qids = {item["view_id"]+"::binary" for pair in batch for _,item in sample.sides(pair)}
    require(len(qids) == 2*len(batch) and qids <= sample.by_question.keys(), "binary questions")
    native = inc_gain.parents(sample,support,"qwen",qids)
    ad = model == "ad"
    old = inc_gain.parents(sample,support,model,qids) if ad else native
    index = inc_corner_input.index(root)
    require(index.keys() == {(v,c) for v in sample.items for c in CELLS}, "corner cohort")
    require(digest(root/"summary/gain-input/audit.json") == GAIN_INPUT, "original pixel audit")
    originals = inc_gain_input.index(root)
    require(all(originals[v]["sha0"] == index[v,"00"]["sha"] for v in sample.items),
            "original input changed")
    meta = metadata(sample,pairs,support,model)
    file = out/"provenance/corner.json"
    if not file.exists():
        write_json(file,meta)
    require(read(file) == meta, "changed provenance")
    fp = digest(file)
    store = Store(out/"answers/corner.jsonl")
    expected = {(r,c,q) for r in ROUTES[model] for c in CELLS for q in qids}
    previous = {}
    for row in store.all():
        key = tuple(row["key"])
        require(row["status"] == "passed" and row["fingerprint"] == fp and key in expected, "stale answer")
        previous[key] = row
    ledger = Ledger("inc-corner",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch),previous=len(previous)):
        host = ADHost() if ad else QwenHost()
        lm = host.lm
        for i,pair in enumerate(batch):
            rid = pair["support"][support]
            ref_sha = originals[rid]["sha0"]
            ref = reference(host,model,pixels(sample.support_image(rid),ref_sha),ledger)
            cache = {}
            for _,item in sample.sides(pair):
                view = item["view_id"]
                qid = view+"::binary"
                q = sample.by_question[qid]
                require(q["prefix"] == lm.prefix and q["kind"] == "binary"
                        and q["pair_id"] == pair["pair_id"], "prompt")
                ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
                pos = lm.positions(ids,host.grid(2) if ad else grid(host.device))
                done = {}
                stream = states(sample,view,index,cache)
                for route,cell,inp,info in layouts(host,model,ref,stream,native["all28",qid],ledger):
                    key = route,cell,qid
                    info.update(support=support,support_view_id=rid,ref_pixels=ref_sha)
                    pack,sel = packed_input(host,q,ids,pos,inp,info)
                    rec = answer(lm,pack,q,sel,key,i==0,old,done,ledger,previous.get(key))
                    if key not in previous:
                        rec.update(test="inc-corner",model=model,fingerprint=fp)
                        store.put(key,rec)
                        ledger.add(records=1)
            progress(f"{model} {support} {i+1}/{len(batch)} {len(store.keys)}/{len(expected)}",run=out)
        require(store.keys == expected, "incomplete answers")
        ledger.notes(expected=len(expected),answers_sha=digest(store.path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    p.add_argument("--model",choices=tuple(ROUTES),required=True)
    run(**vars(p.parse_args()))
