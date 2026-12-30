"""Order-only interventions on one frozen native query, retaining physical M-RoPE coordinates.

permutation[j] is the source raster-subset index sent in query slot j. No text or
reference positions move. input.query_index follows transmission order, while
selection.query_cells remains sorted. The control arm reuses verified parent answers
after one bitwise raster replay per shard.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from . import inc_native, inc_routes, signals
from .cohort import Sample
from .config import PILOT, digest, hkey, run_dir
from .extract import TAPS
from .images import load
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

SELECTORS = {"q16": "q16-global", "q24": "q24"}
MODES = ("raster", "top-first", "top-last", "random-first", "random-last")
KEEP, HEAD = 72, 24


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def arm(selector, mode):
    return f"{selector}.pool.{mode}"


def permutations(ranked, checksum):
    require(len(ranked) == len(set(ranked)) == KEEP and min(ranked) >= 0 and max(ranked) < 576,
            "invalid ranking")
    cells = sorted(ranked)
    random_order = sorted(cells, key=lambda i: hkey(42, "e002-control", [checksum, "order", str(i)]))
    result = {"raster": list(range(KEEP))}
    for name, subset in (("top", ranked[:HEAD]), ("random", random_order[:HEAD])):
        group = set(subset)
        a = [i for i, cell in enumerate(cells) if cell in group]
        b = [i for i, cell in enumerate(cells) if cell not in group]
        result[name + "-first"], result[name + "-last"] = a + b, b + a
    return result


def reorder(base, permutation):
    """Move query embeddings, positions and original indices together in an otherwise unchanged Packed."""
    require(sorted(permutation) == list(range(KEEP)) and len(base.query_rows) == KEEP, "invalid permutation")
    device = base.embeds.device
    p = torch.tensor(permutation, device=device)
    slots = base.query_rows
    take = torch.arange(base.embeds.shape[1], device=device)
    take[slots] = slots.index_select(0, p)
    new = replace(base, embeds=base.embeds.index_select(1, take), pos=base.pos.index_select(2, take),
                  index=[base.index[0], base.index[1].index_select(0, p)])
    inverse = take.argsort()
    require(torch.equal(new.embeds.index_select(1, inverse), base.embeds)
            and torch.equal(new.pos.index_select(2, inverse), base.pos)
            and torch.equal(new.index[1][p.argsort()], base.index[1]), "inverse replay failed")
    return new


def load_ids(path, sample):
    ids = json.loads(path.read_bytes())
    available = {pair["pair_id"] for pair in sample.pairs}
    require(isinstance(ids, list) and ids and len(ids) == len(set(ids)) and set(ids) <= available,
            "expected a nonempty JSON list of unique frozen pair IDs")
    return ids


def parent_rows(source, selector, qids):
    result = {}
    with (source / "answers/main.jsonl").open() as f:
        for row in map(json.loads, f):
            qid = row["question_id"]
            if qid in qids and row["arm"] == SELECTORS[selector] and row["variant"] == "base":
                require(qid not in result and row["status"] == "passed" and row["support"] == "R1"
                        and row["input"]["rows_query"] == KEEP and row["input"]["rows_ref"] == 16
                        and row["selection"]["ref_mode"] == "pool16", "bad raster source")
                result[qid] = row
    require(result.keys() == qids, "incomplete raster controls")
    return result


def provenance(source, sample, pairs, selector, kinds):
    return dict(schema="lt-e002/order-v1", source=str(source), manifest=sample.manifest_sha256,
                pair_file=str(pairs.resolve()), pairs_sha=digest(pairs), selector=selector, kinds=kinds,
                support="R1", arms=[arm(selector, m) for m in MODES], top=HEAD, seed=42,
                parent_answers_sha256=digest(source / "answers/main.jsonl"), pilot=digest(PILOT),
                sources={k: digest(Path(__file__).with_name(k+".py")) for k in
                         ("inc_order", "inc_native", "inc_routes", "lm", "signals", "main_table", "qwen")})


def selection(inp, packed, full, permutation, ranking, source, qid, mode):
    r, ri, v, vi, sel = inp
    p = torch.tensor(permutation, device=v.device)
    rows, coords = packed.embeds[0, packed.query_rows], packed.pos[:, 0, packed.query_rows]
    absolute = packed.index[1]
    require(torch.equal(rows, v[p]) and torch.equal(packed.embeds[0, packed.ref_rows], r)
            and torch.unique(absolute-vi[p]).numel() == 1, "sent embeddings or indices changed")
    return dict(sel, order=ranking, permutation=permutation, sent_cells=vi[p].tolist(), order_mode=mode,
                moved=sum(j != i for j, i in enumerate(permutation)), query_positions=coords.tolist(),
                row_hashes=[tensor_digest(t) for t in (r, ri, rows, vi[p])],
                template_sha256=tensor_digest(full), pos_sha256=tensor_digest(packed.pos),
                source_record_key=[SELECTORS[sel["query_mode"]], "base", qid], source=str(source))


@torch.no_grad()
def run(args):
    from .qwen import QwenHost

    root, source = run_dir(), args.source.resolve(strict=True)
    require(root != source and source not in root.parents and root not in source.parents, "need a separate shard")
    require(len(args.kinds) == len(set(args.kinds)), "duplicate kinds")
    sample = Sample(source)
    ids = load_ids(args.pairs, sample)
    lookup = {p["pair_id"]: p for p in sample.pairs}
    qids = {q["question_id"] for q in sample.questions if q["kind"] in args.kinds and q["pair_id"] in ids}
    require(qids, "no valid questions in shard")
    old = parent_rows(source, args.selector, qids)
    meta = provenance(source, sample, args.pairs, args.selector, args.kinds)
    info = root / "provenance/order.json"
    if info.exists():
        require(json.loads(info.read_bytes()) == meta, "shard configuration changed")
    else:
        write_json(info, meta)
    fingerprint = digest(info)
    path = root / "answers/order.jsonl"
    store = Store(path)
    expected = {(a, "base", qid) for a in meta["arms"] for qid in qids}
    for row in store.all():
        require(row["fingerprint"] == fingerprint and tuple(row["key"]) in expected and row["status"] == "passed",
                "incompatible prior record")
    ledger = Ledger("inc-order", run=root, extra=dict(fingerprint=fingerprint))
    with stage(ledger, pairs=len(ids), previous=len(store.keys)):
        host = QwenHost()
        lm = host.lm
        first = True
        for pi, pid in enumerate(ids):
            pair = lookup[pid]
            refid = pair["support"]["R1"]
            ref = host.features(*load(sample.support_image(refid), host.device))
            ledger.add(ref_vision=1)
            for _, item in sample.sides(pair):
                x, fp = inc_native.load_query(host, sample, item, "R1", ref, refid, ledger, None)
                seed = item["resized_sha256"]
                inp = inc_routes.route(args.selector+".pool", x, ref["z"], seed)
                ranking = signals.topk_stable(x["dev"][TAPS.index(int(args.selector[1:]))], KEEP)
                orders = permutations(ranking, seed)
                inp[-1].update(support="R1", support_view_id=refid, source_hash=digest(fp))
                for q in sample.questions_of(item["view_id"]):
                    qid = q["question_id"]
                    if qid not in qids:
                        continue
                    parent = old[qid]
                    require(parent["selection"]["order"] == ranking and parent["selection"]["query_cells"] == inp[3].tolist()
                            and parent["selection"]["ref_anchors"] == inp[1].tolist(), "raster selection changed")
                    full = lm.ids_for(lm.template(q["body"]), [576, 576])
                    pos = lm.positions(full, grid(host.device))
                    base = inc_native.assemble(host, q, full, pos, inp)
                    require(base.index[1].tolist() == parent["input"]["query_index"], "original coordinates differ")
                    for mode, perm in orders.items():
                        name = arm(args.selector, mode)
                        key = (name, "base", qid)
                        replay = mode == "raster" and first
                        if store.has(*key) and not replay:
                            continue
                        packed = reorder(base, perm)
                        sel = selection(inp, packed, full, perm, ranking, fp, qid, mode)
                        if mode == "raster" and not replay:
                            row = {k: v for k, v in parent.items() if k not in ("key", "status")}
                            row.update(selection=sel, reused_from=parent["arm"], seconds=0.)
                            ledger.add(reused=1)
                        else:
                            row = answer_record(lm, packed, q, sel, "base", "R1")
                            require(row["answer"]["decode_ok"], "decode coordinates changed")
                            ledger.add(generations=1, generated_tokens=row["answer"]["steps"])
                            if replay:
                                require(inc_native.same(row, parent), "raster replay differs from parent")
                                first = False
                                if store.has(*key):
                                    continue
                        row.update(arm=name, test="inc-order", fingerprint=fingerprint, replay=replay)
                        store.put(key, row)
                        ledger.add(records=1)
            progress(f"order {pi+1}/{len(ids)} {pid} {len(store.keys)}/{len(expected)} answers", run=root)
        require(store.keys == expected and not first, "incomplete order shard")
        ledger.notes(answers_sha=digest(path), expected=len(expected))


def arguments(cpu=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--selector", choices=SELECTORS, required=True)
    parser.add_argument("--kinds", choices=["binary", "type", "location"], nargs="+", default=["binary"])
    if cpu:
        parser.add_argument("--runs", type=Path, nargs="+", required=True)
        parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(arguments())
