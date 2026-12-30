"""R8. Can the 64 physical reference rows relay a full normal prefix?

S and F are native 64+24 and 576+24. Cache runs S with *only* its 64
reference rows clamped at all layer inputs. The two letters of SS/SF/FS/FF
are the R and Q trajectory sources respectively. These four interventions
always use S positions and always recompute every delimiter, text and decode
row. F is evaluated for every question to measure endpoints and check
causality. This implementation measures no inference-time speedup.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from . import inc_native as native, inc_routes as routes
from .cohort import Sample, view_key
from .config import EXP, digest, load_pilot, run_dir
from .images import load
from .inc_relay import layer_io, same, selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

BASE = "late24.avg64"
CROSS = ("SS", "SF", "FS", "FF")
ARMS = ("S", "F", "Cache", *CROSS)
FILES = ("pilot.json", *("e002/"+name+".py" for name in (
    "inc_prefix", "inc_native", "inc_routes", "inc_options", "inc_relay", "signals",
    "lm", "main_table", "qwen", "extract", "cohort", "images", "config")))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def arguments(check=False):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "pairs", "baseline"):
        parser.add_argument("--"+key, type=Path, required=True)
    if check:
        parser.add_argument("--runs", nargs="+", type=Path, required=True)
        parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def baseline_rows(sample, baseline):
    """The mech03/late shards supply visual identities, native03/a2 supplies binary answers."""
    baseline = baseline.resolve(strict=True)
    root = baseline.parents[1]
    require(baseline in (root/"work/mech03", root/"work/native03")
            and read(root/"provenance/initial.json")["parent"] == str(sample.run), "wrong parent")
    audit = root/"summary/a2full/audit.json"
    accepted = read(audit)
    require(accepted["manifest"] == sample.manifest_sha256 and BASE in accepted["arms"], "baseline audit")
    files = {str(audit): digest(audit)}
    binary, types = {}, {}
    for pat, kind, rows in (("native03/a2-*", "binary", binary), ("mech03/late-*", "type", types)):
        for folder in sorted((root/"work").glob(pat)):
            path = folder/"answers/native.jsonl"
            meta = folder/"provenance/native.json"
            m, fp, sha = read(meta), digest(meta), digest(path)
            require(sha == accepted["shards"][str(path)]["sha256"]
                    and m["source"] == str(sample.run) and m["manifest"] == sample.manifest_sha256
                    and m["pairs_sha"] == digest(folder/"pairs.json") and m["pilot"] == digest(EXP/"pilot.json")
                    and m["support"] == "R1" and not m["shift"] and kind in m["kinds"], "baseline provenance")
            files.update({str(path): sha, str(meta): fp})
            with path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    if row["arm"] != BASE or row["kind"] != kind:
                        continue
                    view = row["view_id"]
                    require(view not in rows and row["fingerprint"] == fp and row["status"] == "passed"
                            and row["key"] == [BASE, "base", view+"::"+kind] and row["support"] == "R1",
                            "missing or duplicate parent")
                    rows[view] = row
    require(set(binary) == set(types) == set(sample.items), "baseline coverage")
    for view, row in binary.items():
        a, b = row["selection"], types[view]["selection"]
        require(all(a[k] == b[k] for k in ("row_hashes", "query_cells", "ref_anchors", "source",
                                          "source_hash", "support_view_id")), "baseline visuals disagree")
    return binary, files


def metadata(sample, args, files, split):
    return dict(schema="e002/normal-prefix-v1", source=str(sample.run), manifest=sample.manifest_sha256,
                baseline=str(args.baseline.resolve()), parents=files, split=digest(split),
                cache_index=digest(args.baseline.resolve().parents[1]/"provenance/parent-cache.json"),
                source_files={name: digest(EXP/name) for name in FILES}, arms=list(ARMS),
                qwen=load_pilot()["revisions"]["qwen"], support="R1", selector="H24", depth=32)


def prepare_inputs(host, q, data, ref, base, witness=False):
    lm = host.lm
    ids = lm.ids_for(lm.template(q["body"]), [576, 576])
    pos = lm.positions(ids, grid(host.device))
    require(ref.shape == data["z"].shape == (576, 3584) and ref.dtype == torch.bfloat16, "visual input")
    pooled = routes.route(BASE, data, ref, None)
    _, idx, v, cells, _ = pooled
    old = base["selection"]
    require(native.identity(pooled) == old["row_hashes"] and ids.numel() == 1208
            and old["template_sha256"] == tensor_digest(ids) and cells.tolist() == old["query_cells"]
            and idx.tolist() == old["ref_anchors"] and len(idx) == 64 and len(cells) == 24,
            "baseline fingerprint")
    if witness:
        x = native.assemble(host, q, ids, pos, pooled)
        probe = answer_record(lm, x, q, old, "base", "R1")
        require(native.same(probe, base) and old["pos_sha256"] == tensor_digest(x.pos),
                "average reference witness")
    packs, selections = {}, {}
    for a, ri in (("S", idx), ("F", torch.arange(576, device=ref.device))):
        inp = (ref[ri], ri, v, cells, {})
        pack = native.assemble(host, q, ids, pos, inp)
        packs[a] = pack
        selections[a] = dict(row_hashes=native.identity(inp), ref_anchors=ri.tolist(),
                             query_cells=cells.tolist(), source=old["source"], source_hash=old["source_hash"],
                             support_view_id=old["support_view_id"], template_sha256=old["template_sha256"],
                             pos_sha256=tensor_digest(pack.pos), embeds_sha256=tensor_digest(pack.embeds))
    s, f = packs["S"], packs["F"]
    # Dropping exactly the non-anchor reference rows must recover *all* S embeddings and coordinates.
    keep = torch.ones(f.pred_row+1, dtype=torch.bool, device=ref.device)
    keep[f.ref_rows] = False
    keep[f.ref_rows[idx]] = True
    require(torch.equal(f.embeds[:, keep], s.embeds) and torch.equal(f.pos[:, :, keep], s.pos)
            and selections["S"]["pos_sha256"] == old["pos_sha256"], "template or row drift")
    return packs, selections, idx


def record_cost(ledger, row):
    ledger.add(generations=1, prefill_tokens=row["input"]["length"],
               reference_tokens=row["input"]["rows_ref"], query_tokens=row["input"]["rows_query"],
               generated_tokens=row["answer"]["steps"], decode_forwards=row["answer"]["steps"]-1)


def measure(host, q, packs, selections, idx, cached, ledger, fingerprint):
    """Cache holds only R rows. Reuse across suffixes requires a fresh bitwise witness."""
    traces, outputs = {}, {}
    for arm in ARMS:
        endpoint = arm in ("S", "F")
        slot = "F" if arm == "F" else "S"
        pack, selection = packs[slot], selections[slot]
        rr = pack.ref_rows[idx] if arm == "F" else pack.ref_rows
        rows = rr if arm == "Cache" else torch.cat((rr, pack.query_rows))
        donor = None
        if arm == "Cache":
            donor = cached["trace"]
        elif arm in CROSS:
            donor = torch.cat((traces[arm[0]][0], traces[arm[1]][1]), 1)
        with layer_io(host.lm, pack, rows, donor) as info:
            row = answer_record(host.lm, pack, q, selection, "prefix", "R1")
        record_cost(ledger, row)
        states = torch.stack(info.pop("trace"))
        require(states.shape == (28, len(rows), pack.embeds.shape[-1]) and states.dtype == torch.bfloat16
                and info["decode_steps"] == row["answer"]["steps"]-1 and row["answer"]["decode_ok"]
                and torch.equal(states[0], pack.embeds[0, rows]) and bool(torch.isfinite(states).all()),
                "layer/decode contract")
        info["R"] = tensor_digest(states[:, :64])
        info["Q"] = None if arm == "Cache" else tensor_digest(states[:, 64:])
        if endpoint:
            traces[arm] = states[:, :64], states[:, 64:]
            if arm == "F":
                gap = [(x != y).any(-1).sum(-1).tolist() for x, y in zip(traces["S"], traces["F"])]
                require(all(g[0] == 0 and any(g) for g in gap), "inert or unaligned S/F inputs")
                info["different_from_S"] = gap
                if not cached:
                    cached.update(trace=traces["F"][0].contiguous(), origin=q["question_id"],
                                  reference=selection["row_hashes"][0])
                else:
                    require(cached["reference"] == selection["row_hashes"][0]
                            and torch.equal(cached["trace"].view(torch.uint8),
                                            traces["F"][0].contiguous().view(torch.uint8)),
                            "reference changed with query suffix")
                    ledger.add(cache_replay=1)
        else:
            require(not info["changed"][0] and torch.equal(states.view(torch.uint8), donor.view(torch.uint8)),
                    "clamped trajectory drift")
            if arm == "Cache":
                info["origin"] = cached["origin"]
            if arm == "SS":
                require(not any(info["changed"]) and same(row, outputs["S"])
                        and row["answer"] == outputs["S"]["answer"], "SS replay differs")
            else:
                require(any(info["changed"]), "empty intervention")
        row.update(arm=arm, fingerprint=fingerprint, test="inc-prefix", intervention=info)
        outputs[arm] = row
    return outputs


@torch.no_grad()
def run(args):
    from .qwen import QwenHost
    shard = run_dir()
    root = args.baseline.resolve(strict=True).parents[1]
    src = args.source.resolve(strict=True)
    require(shard.parent.parent == root/"work" and not shard.is_relative_to(src)
            and args.pairs.resolve() == shard/"pairs.json", "use a private inc_dispatch shard")
    sample = Sample(src)
    pairs = selected(sample, args.pairs)
    bases, files = baseline_rows(sample, args.baseline)
    hashes = read(root/"provenance/parent-cache.json")
    meta = metadata(sample, args, files, args.pairs)
    path = shard/"provenance/prefix.json"
    if path.exists():
        require(read(path) == meta, "stale shard")
    else:
        write_json(path, meta)
    fp = digest(path)
    store = Store(shard/"answers/prefix.jsonl")
    expected = {(a, p[s]["view_id"]+"::binary") for p in pairs for s in ("normal","visible") for a in ARMS}
    prior = {}
    for row in store.all():
        key = tuple(row["key"])
        require(key in expected and row["status"] == "passed" and fp == row["fingerprint"]
                and key == (row["arm"], row["question_id"]), "foreign row")
        prior[key] = row
    ledger = Ledger("inc-prefix", run=shard, extra={"fingerprint": fp})
    with stage(ledger, pairs=len(pairs), previous=len(prior)):
        host = QwenHost()
        for i, pair in enumerate(pairs):
            if i and all(store.has(a, pair[s]["view_id"]+"::binary") for s in ("normal","visible") for a in ARMS):
                continue
            refid = pair["support"]["R1"]
            ref = host.features(*load(sample.support_image(refid), host.device))["z"]
            ledger.add(ref_vision=1)
            cached = {}
            for side, item in sample.sides(pair):
                view = item["view_id"]
                q = sample.by_question[view+"::binary"]
                base = bases[view]
                rel = "features/qwen/"+view_key(view)+".pt"
                old = base["selection"]
                require(str(src/rel) == old["source"] and hashes[rel] == old["source_hash"] == digest(src/rel)
                        and refid == old["support_view_id"], "parent cache changed")
                data, _ = native.load_query(host, sample, item, "R1", {"z": ref}, refid, ledger, None)
                witness = i == 0 and side == "normal"
                packs, selections, idx = prepare_inputs(host, q, data, ref, base, witness)
                if witness:
                    record_cost(ledger, base)
                    ledger.add(witness=1)
                    write_json(shard/"acceptance/prefix.json",
                               dict(question_id=q["question_id"], passed=True, baseline_key=base["key"],
                                    fingerprint=fp, hashes=old["row_hashes"]))
                rows = measure(host, q, packs, selections, idx, cached, ledger, fp)
                for a, row in rows.items():
                    key = (a, q["question_id"])
                    if key in prior:
                        prev = prior[key]
                        require(same(prev, row) and prev["intervention"] == row["intervention"]
                                and prev["selection"] == row["selection"], "resume mismatch")
                        ledger.add(replayed=1)
                    else:
                        store.put(key, row)
                        ledger.add(records=1)
            progress(f"prefix {i+1}/{len(pairs)} {pair['pair_id']} {len(store.keys)}/{len(expected)}", run=shard)
        require(store.keys == expected, "incomplete shard")
        ledger.notes(expected=len(expected), answers_sha=digest(store.path))


if __name__ == "__main__":
    run(arguments())
