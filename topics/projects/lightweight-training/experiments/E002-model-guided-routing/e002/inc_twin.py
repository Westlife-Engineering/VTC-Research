"""AD prefix transfer via two 100-row carriers in fixed slots, within each layout.

The first 476 query rows vary. R = normal rows 476..575, C = normal
comparison rows. RC is the unchanged normal layout, CR swaps content
only, keeping M-RoPE and causal order at their original sequence slots.
The earlier carrier cannot read the later one. To isolate the later
carrier, clamp the earlier one in the source run. In the N receiver,
both carriers are clamped on every prefill layer. Only the designated
100 rows at layer inputs 15..21 can differ from the N baseline.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

from .config import digest, run_dir
from .inc_relay import align, layer_io, pair_list, safe_output, same
from .inc_sem import BAND, dataset, parent_binary, prompts, provenance, records
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest

PARTS = ("base", "shift", "both", "binary", "type", "location")
ORDERS = ("RC", "CR")
SOURCES = ("A", "B", "M")
MODES = ("free", "isolate", "early", "late")
HEAD, SIZE = 476, 100


def choose(part, kind, variant):
    return part in ("both", kind, variant)


def design():
    yield "free", "N"
    yield "identity", "N"
    for source in SOURCES:
        for mode in MODES:
            yield mode, source


def inputs(source, ids):
    groups, questions = dataset(source)
    groups = {pid: groups[pid] for pid in ids}
    coverage = {r["view_id"]: sum(r["coverage"], []) for r in records(source/"data/items.jsonl")
                if r["role"] == "visible"}
    for g in groups.values():
        g["coverage"] = {}
        for side in "AB":
            weights = coverage[g["views"][side]]
            if len(weights) != 576 or sum(weights) <= 0:
                raise ValueError("mask unavailable")
            g["coverage"][side] = sum(weights[:HEAD])/sum(weights)
    return groups, questions


def metadata(source):
    return provenance(source) | dict(twin=digest(__file__), scope="twin-v1")


def build(query, carrier, order, source):
    import torch
    if order not in ORDERS:
        raise ValueError("invalid slot order")
    out = torch.cat((query[source][:HEAD], carrier[order[0]], carrier[order[1]]))
    if len(out) != HEAD + 2*SIZE:
        raise ValueError("bad twin layout")
    return out


def replay(normal, donor, mode):
    """Set both carriers exactly at every layer. Only a single slot can differ."""
    if mode == "identity":
        return normal
    if len(normal) != 28 or len(donor) != 28 or mode not in ("early", "late"):
        raise ValueError("invalid twin trajectory")
    slot = slice(0, SIZE) if mode == "early" else slice(SIZE, 2*SIZE)
    result = list(normal)
    for i in range(BAND[0]-1, BAND[1]):
        result[i] = normal[i].clone()
        result[i][slot] = donor[i]
    return result


def response(actual, normal):
    """Entry-wise changes relative to the fixed N trajectory, by slot and prefill layer."""
    import torch
    out = {}
    for name, sl in (("early", slice(0, SIZE)), ("late", slice(SIZE, 2*SIZE))):
        values = torch.stack([t[sl] for t in actual])
        base = torch.stack([t[sl] for t in normal])
        band = slice(BAND[0]-1, BAND[1])
        denom = base[band].float().norm().clamp_min(1e-8)
        out[name] = dict(count=(values != base).any(-1).sum(-1).tolist(),
                         band_sha=tensor_digest(values[band]),
                         relative_norm=float((values[band].float()-base[band].float()).norm()/denom))
    return out


def run_prompt(host, features, group, prompt, variant, base_rows, writer, previous, ledger, meta):
    import torch
    from .main_table import answer_record
    prefix = (group["pairs"][0], prompt["kind"], variant)
    q = {s: v["qry"]["z"] for s, v in features.items()}
    carriers = dict(R=q["N"][HEAD:], C=features["N"]["cmp_qry"])
    ref = features["N"]["ref"]["z"], features["N"]["cmp_ref"]
    normal = host.pack(prompt["body"], ref, (q["N"], carriers["C"]))
    tail = normal.query_rows[HEAD:]
    if len(tail) != 200 or not bool((normal.query_rows.diff() == 1).all()):
        raise ValueError("unexpected AD query geometry")
    hashes = dict(pos=tensor_digest(normal.pos), ids=tensor_digest(normal.input_ids), ref=tensor_digest(torch.cat(ref)),
                  carriers={k: tensor_digest(v) for k, v in carriers.items()},
                  heads={k: tensor_digest(v[:HEAD]) for k, v in q.items()})
    if hashes["carriers"]["R"] == hashes["carriers"]["C"]:
        raise ValueError("exchange did not change slot contents")
    for order in ORDERS:
        if all(writer.has(*prefix, order, mode, s) for mode, s in design()):
            continue
        packs = {}
        for source in ("N", *SOURCES):
            values = build(q, carriers, order, source)
            p = host.pack(prompt["body"], ref, (values[:576], values[576:]))
            align(normal, p, tail if source == "N" else p.query_rows)
            if source != "N":
                align(packs["N"], p, p.query_rows[:HEAD])
            if (not torch.equal(p.embeds[0, p.query_rows], values)
                    or not torch.equal(p.embeds[0, p.ref_rows], torch.cat(ref))):
                raise ValueError("wrong packed tensor")
            packs[source] = p
        tracks = {}
        for mode, source in design():
            key = (*prefix, order, mode, source)
            is_read = mode in ("early", "late", "identity")
            if is_read and key in previous:
                continue
            recipient = "N" if is_read else source
            pack = packs[recipient]
            sel = dict(layout=order, start=int(tail[0]), mode=mode, source=source, recipient=recipient,
                       band=list(BAND) if mode in ("early", "late") else None, hashes=hashes,
                       block=order[0] if mode == "early" else order[1] if mode == "late" else None)
            with ExitStack() as stack:
                clamp = None
                if mode == "isolate":
                    # Register first. The second hook below observes the post-clamp inputs.
                    clamp = stack.enter_context(layer_io(host.lm, pack, tail[:SIZE], [x[:SIZE] for x in bank]))
                target = replay(bank, tracks.get(mode), mode) if is_read else None
                info = stack.enter_context(layer_io(host.lm, pack, tail, target))
                row = answer_record(host.lm, pack, prompt, sel, variant, "R1")
            ledger.add(answer_forwards=1, decode_forwards=row["answer"]["steps"]-1)
            actual = info.pop("trace")
            if clamp is not None:
                clamp.pop("trace")
                info["clamp"] = clamp
            if info["layers"] != 28 or info["decode_steps"] != row["answer"]["steps"] - 1:
                raise ValueError("incomplete prefill or decode trace")
            if mode == "free" and source == "N":
                bank, endpoint = actual, row
                if (order == "RC" and prefix[1] == "binary" and base_rows
                        and not same(row, base_rows[group["views"]["N"]])):
                    raise ValueError("N endpoint differs from L3 parent")
            elif mode == "free":
                # The later slot lies outside the earlier slot's causal support.
                tracks = {"early": [x[:SIZE].clone() for x in actual]}
            elif mode == "isolate":
                tracks["late"] = [x[SIZE:].clone() for x in actual]
            elif mode == "identity" and (not same(row, endpoint) or any(info["changed"])):
                raise ValueError("full twin identity replay changed")
            info.update(response(actual, bank))
            if info["early"]["count"][0] or info["late"]["count"][0]:
                raise ValueError("tail varied at input")
            if mode == "isolate" and any(info["early"]["count"]):
                raise ValueError("non-target source carrier changed")
            for name in ("early", "late"):
                if is_read and any(v and (name != mode or not BAND[0] <= i <= BAND[1])
                                   for i, v in enumerate(info[name]["count"], 1)):
                    raise ValueError("non-target replay or out-of-band leak")
            for label in ("role", "area_bin", "defect_code", "truth_letter", "truth_semantic", "view_id", "small_batch"):
                del row[label]
            row.update(group=group, test="inc-twin", intervention=info, provenance=meta, menu=prompt["menu"])
            if key in previous:
                old = previous[key]
                if not same(row, old) or row["selection"] != old["selection"] or info != old["intervention"]:
                    raise ValueError("stale trajectory on resume")
            else:
                writer.put(key, row)
                ledger.add(rows=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--pairs", required=True, type=Path)
    p.add_argument("--part", choices=PARTS, default="both")
    args = p.parse_args()
    source, run = args.source.resolve(), run_dir()
    safe_output(source, run)
    path = run/"answers/twin.jsonl"
    if path.resolve() != path:
        raise ValueError("unexpected output link")
    groups, questions = inputs(source, pair_list(args.pairs))
    tasks = {pid: [(k, v, q) for k, v, q in prompts(g, questions) if choose(args.part, k, v)]
             for pid, g in groups.items()}
    wanted = {(pid, k, v, layout, mode, s) for pid, jobs in tasks.items() for k, v, _ in jobs
              for layout in ORDERS for mode, s in design()}
    meta = metadata(source) | dict(shard=digest(args.pairs), part=args.part)
    store = Store(path)
    previous = {tuple(r["key"]): r for r in store.all()}
    if not previous.keys() <= wanted or any(r["provenance"] != meta for r in previous.values()):
        raise ValueError("unexpected shard or modified source")
    if previous.keys() == wanted:
        return
    from .adcopilot import ADHost
    from .cohort import Sample
    from .images import load
    import torch
    sample = Sample(source)
    bases = parent_binary(source, groups)
    ledger = Ledger("inc-twin:"+args.part, run=run)
    with torch.no_grad(), stage(ledger):
        host = ADHost()
        for pid, group in groups.items():
            jobs = [(k, v, q) for k, v, q in tasks[pid] if not all(
                store.has(pid, k, v, order, mode, s) for order in ORDERS for mode, s in design())]
            if not jobs:
                continue
            ref = load(sample.support_image(group["support"]), host.device)[0]
            features = {s: host.pair(ref, load(sample.data/sample.items[v]["image"], host.device)[0], taps=())
                        for s, v in group["views"].items()}
            if any(not torch.equal(f["ref"]["z"], features["N"]["ref"]["z"])
                   or not torch.equal(f["cmp_ref"], features["N"]["cmp_ref"]) for f in features.values()):
                raise ValueError("common R1 changed across donors")
            ledger.add(vision_passes=8, comparison_encodes=4, comparison_aggregates=4)
            for _, variant, prompt in jobs:
                run_prompt(host, features, group, prompt, variant, bases, store, previous, ledger, meta)
            ledger.add(groups=1)
            progress(f"inc-twin {pid} complete", run=run)


if __name__ == "__main__":
    main()
