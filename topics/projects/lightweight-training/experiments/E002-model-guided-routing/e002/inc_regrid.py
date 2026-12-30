"""Z2. Original, broadcast and compact patch means on both sides of core12.pool.

New generations on b/c, and replay of the first pair on a. Every a input is
assembled and fingerprinted for the offline join to the exact native answer.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import inc_context, inc_regrid_vision as vision, signals
from .cohort import Sample
from .config import digest, run_dir
from .features import TAPS
from .images import load
from .inc_cascade import ARM, X_MANIFEST
from .inc_cheapgeo import ORDER, plurality
from .inc_native import assemble, identity
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

SUPPORTS = ("R1", "R2")
MODES = vision.MODES
TAGS = ("dev", "match_cell", "match_sub", "top5_cos", "top5_pos")
QUADS = ("upper-left", "upper-right", "lower-left", "lower-right")


def summarize(value, side):
    """Same top-four and first-tied voting rule as inc_direct, at this tower's scale."""
    x = value.float().cpu().numpy().astype(np.float64)
    assert x.shape == (side * side,) and np.isfinite(x).all()
    top = np.argsort(-x, kind="stable")[:4]
    quadrants = [QUADS[2 * int(i // side >= side // 2) + int(i % side >= side // 2)] for i in top]
    return dict(score=float(x[top].mean()), cells=top.tolist(), quadrant=plurality(quadrants))


def measure(query, ref, side, k):
    q, r = query[f"h{k}"], ref[f"h{k}"]
    dev, cell, sub, distances = signals.local_deviation(q, r, (side, side))
    pos, cos = signals.top5_neighbors(q, r, distances.argmax(-1))
    g = 1. - cos[:, 0]
    assert float((dev - g).min()) >= -1e-4
    layers = dict(dev=dev, match_cell=cell, match_sub=sub, top5_cos=cos, top5_pos=pos)
    geometry = {f"h{k}": summarize(dev, side), f"g{k}": summarize(g, side)}
    return layers, geometry


def anchors(cells, side):
    """Map physical cells to their top-left coordinates on the unmodified LM template."""
    assert side in (12, 24) and cells.dtype == torch.long
    assert 0 <= int(cells.min()) <= int(cells.max()) < side * side and (cells.diff() > 0).all()
    return (24 // side) * (24 * (cells // side) + cells % side)


def route(query, ref, mode):
    side = vision.SIDES[mode]
    geometry, layers, arrays, dev = {}, {}, {}, {}
    for k in (16, 24):
        data, local = measure(query, ref, side, k)
        geometry.update(local)
        layers[str(k)] = {name: tensor_digest(data[name]) for name in TAGS}
        layers[str(k)]["cos"] = tensor_digest(data["top5_cos"][:, 0])
        arrays[str(k)] = dict(dev=data["dev"].tolist(), cos=data["top5_cos"][:, 0].tolist())
        dev[TAPS.index(k)] = data["dev"]

    z = query["z"]
    selected = inc_context.context_rows("core12", dict(z=z, dev=dev), None)
    v = z.index_select(0, selected)
    r, pooled = signals.pool_reference(ref["z"], (side, side))
    vi, ri = anchors(selected, side), anchors(pooled, side)
    assert ri.tolist() == [144 * i + 6 * j for i in range(4) for j in range(4)] and len(vi) == 12
    assert v.dtype == r.dtype == torch.bfloat16 and torch.isfinite(v).all() and torch.isfinite(r).all()
    inputs = r, ri, v, vi, None
    proof = dict(geometry=geometry, vote=plurality([geometry[k]["quadrant"] for k in ORDER]),
                 layers=layers, arrays=arrays, anchors=ri.tolist(), cells=vi.tolist(),
                 selected=selected.tolist(), rows=identity(inputs), questions={})
    return inputs, proof


def read_out(host, q, support, inputs, modes, first, fingerprint, store, ledger):
    lm = host.lm
    assert q["prefix"] == lm.prefix
    ids = lm.ids_for(lm.template(q["body"]), [576, 576])
    pos = lm.positions(ids, grid(host.device))
    variant = "base" if support == "R1" else "r2"
    template = tensor_digest(ids)
    for mode in MODES:
        packed = assemble(host, q, ids, pos, inputs[mode])
        proof = modes[mode]
        key = q["question_id"]
        trace = dict(template_sha256=template, pos_sha256=tensor_digest(packed.pos))
        proof["questions"][key] = trace
        if mode == "a" and not first:
            ledger.add(reuse=1)
            continue
        sel = dict(support=support, query_cells=proof["cells"], ref_anchors=proof["anchors"],
                   row_hashes=proof["rows"], **trace)
        record = answer_record(lm, packed, q, sel, variant, support)
        assert record["answer"]["decode_ok"]
        record.update(arm=ARM, mode=mode, fingerprint=fingerprint, test="inc-regrid")
        store.put((ARM, mode, key), record)
        ledger.add(answers=1, replays=int(mode == "a"), generated=record["answer"]["steps"])


@torch.no_grad()
def run(source, pairs, support):
    from .qwen import QwenHost

    out = run_dir()
    root = out.parents[2]
    source = source.resolve(strict=True)
    assert source == root/"dataset" and pairs.resolve() == out/"pairs.json"
    sample = Sample(source)
    ids = json.loads(pairs.read_bytes())
    by = {p["pair_id"]: p for p in sample.pairs}
    assert sample.manifest_sha256 == X_MANIFEST and len(by) == 360
    assert len(set(ids)) == len(ids) > 0 and set(ids) <= by.keys()
    proof = out/"provenance/regrid.json"
    store = Store(out/"answers/regrid.jsonl")
    cert = Store(out/"provenance/regrid-items.jsonl")
    assert not store.keys and not cert.keys and not proof.exists()
    write_json(proof, dict(source=str(source), manifest=sample.manifest_sha256, input=digest(pairs),
                           module=digest(__file__), vision=digest(vision.__file__), support=support,
                           arm=ARM, modes=MODES, short=digest(root/"summary/short/audit.json")))
    fp = digest(proof)
    ledger = Ledger("inc-regrid", run=out, extra=dict(fingerprint=fp))
    with stage(ledger, pairs=len(ids)):
        host = QwenHost()
        cache = {}
        for j, pid in enumerate(ids):
            pair = by[pid]
            rid = pair["support"][support]
            if rid not in cache:
                cache[rid] = vision.encode(host.vi, load(sample.support_image(rid), host.device))
                ledger.add(supports=1)
            refs, ref_info = cache[rid]
            for role, item in sample.sides(pair):
                view = item["view_id"]
                query, info = vision.encode(host.vi, load(sample.data/item["image"], host.device))
                inputs, modes = {}, {}
                for mode in MODES:
                    inputs[mode], modes[mode] = route(query[mode], refs[mode], mode)
                for q in sample.questions_of(view):
                    read_out(host, q, support, inputs, modes, j == 0, fp, store, ledger)
                cert.put((view,), dict(pair_id=pid, view_id=view, support=support, role=role,
                                       support_view=rid, image=item["image_sha256"], fingerprint=fp,
                                       pixels_sha256=info["pixels_sha256"], ref=ref_info, query=info, modes=modes))
                ledger.add(queries=1)
            if j % 10 == 0:
                progress(f"Z2 {support} {j+1}/{len(ids)}")
        assert len(cert.keys) == 2 * len(ids)
        ledger.notes(certificates=digest(cert.path), sha=digest(store.path), rows=len(store.keys))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--support", choices=SUPPORTS, required=True)
    run(**vars(p.parse_args()))
