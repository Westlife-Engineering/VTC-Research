"""Z3. X-only six-arm bypass experiment on both query and normal support.

Use Z2's native 24x24 consensus, votes, template and evidence schema in all
arms. Replay the first pair in each shard and reconstruct every other control.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from . import inc_regrid, inc_bypass_vision as vision
from .cohort import Sample
from .config import digest, run_dir
from .images import load
from .inc_cascade import ARM, X_MANIFEST
from .inc_native import assemble
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

SUPPORTS = ("R1", "R2")
MODES = vision.MODES


def route(query, ref, mode):
    assert mode in MODES
    # Only temporary compact spans. Every H16/H24 and merger grid has 576 cells.
    return inc_regrid.route(query, ref, "a")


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
        record.update(arm=ARM, mode=mode, fingerprint=fingerprint, test="inc-bypass")
        store.put((ARM, mode, key), record)
        ledger.add(answers=1, replays=int(mode == "a"), generated=record["answer"]["steps"])


@torch.no_grad()
def run(source, pairs, support):
    if not __debug__:
        raise RuntimeError("Z3 generation requires assertions")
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
    proof = out/"provenance/bypass.json"
    store = Store(out/"answers/bypass.jsonl")
    cert = Store(out/"provenance/bypass-items.jsonl")
    assert not store.keys and not cert.keys and not proof.exists()
    write_json(proof, dict(source=str(source), manifest=sample.manifest_sha256, input=digest(pairs),
                           module=digest(__file__), vision=digest(vision.__file__), support=support,
                           routing=digest(inc_regrid.__file__), prefix=digest(vision.vision.__file__),
                           geometry=digest(inc_regrid.vision.__file__),
                           arm=ARM, modes=MODES, short=digest(root/"summary/short/audit.json")))
    fp = digest(proof)
    ledger = Ledger("inc-bypass", run=out, extra=dict(fingerprint=fp))
    with stage(ledger, pairs=len(ids)):
        host = QwenHost()
        cache = {}
        remaining = Counter(by[p]["support"][support] for p in ids)
        for j, pid in enumerate(ids):
            pair = by[pid]
            rid = pair["support"][support]
            if rid not in cache:
                cache[rid] = vision.encode(host.vi, load(sample.support_image(rid), host.device))
                ledger.add(supports=1)
            refs, ref_info = cache[rid]
            # Drop the six-arm support bundle immediately after its final use.
            remaining[rid] -= 1
            if not remaining[rid]:
                del cache[rid]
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
                progress(f"Z3 {support} {j+1}/{len(ids)}")
        assert not cache and len(cert.keys) == 2 * len(ids)
        ledger.notes(certificates=digest(cert.path), sha=digest(store.path), rows=len(store.keys))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--support", choices=SUPPORTS, required=True)
    run(**vars(p.parse_args()))
