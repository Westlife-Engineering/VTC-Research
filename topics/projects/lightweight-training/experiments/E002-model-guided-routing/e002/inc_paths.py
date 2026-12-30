"""AD comparator relay from post-merger grafts. Fixed input cmp_N and R1 throughout.

Capture 8 trajectories (NN, VV and VN/NV for three regions), replay each on N
and V, then switch each 7-layer output window in isolation for full N/V donors.
Layers outside a switch receive the receiver's cached trajectory at every step.
All rows are diagnostics. Receiver IDs index prompts and do not imply labels.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from .config import digest, run_dir
from .inc_relay import align, layer_io, pair_list, same, safe_output
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest

REGIONS = ("mask", "matched", "random")
WHOLE = (1, 28)
BANDS = tuple((i, i+6) for i in (1, 8, 15, 22))
TRAJECTORIES = ("end:NN", "end:VV", *(f"{r}:{s}" for r in REGIONS for s in ("VN", "NV")))
SIDES = ("N", "V")


def design():
    for trajectory in TRAJECTORIES:
        yield "capture:"+trajectory, None, trajectory, None
    for receiver, other in (("N", "V"), ("V", "N")):
        for trajectory in TRAJECTORIES:
            yield f"all:{receiver}:{trajectory}", receiver, trajectory, WHOLE
        for lo, hi in BANDS:
            yield f"L{lo}-{hi}:{receiver}", receiver, f"end:{other*2}", (lo, hi)


def window(own, donor, band):
    lo, hi = band
    if len(own) != len(donor) or not 1 <= lo <= hi <= len(own):
        raise ValueError("misaligned trajectory or output window")
    return [b if lo <= i <= hi else a for i, (a, b) in enumerate(zip(own, donor), 1)]


def evidence(root, kind, ids):
    """Read only requested AD rows; permit a stage root or a single shard directory."""
    found, files = defaultdict(dict), {}
    for path in sorted(root.resolve(strict=True).rglob(f"answers/{kind}.jsonl")):
        with path.open() as lines:
            for line in lines:
                row = json.loads(line)
                pid = row["pair_id"]
                if pid not in ids or row["status"] != "passed":
                    continue
                if kind == "graft":
                    if row["model"] != "ad" or row["selection"]["clamp"] != "N":
                        continue
                    key = ":".join(row["key"][-2:])
                    if row["key"] != ["graft", "ad", pid, "N", *key.split(":")]:
                        raise ValueError("wrong graft key")
                else:
                    key = row["setting"]
                    if row["key"] != [pid, key]:
                        raise ValueError("wrong relay key")
                if key in found[pid]:
                    raise ValueError(f"duplicate {kind} evidence {pid} {key}")
                found[pid][key] = row
                files[str(path)] = None
    if set(found) != set(ids):
        raise ValueError(f"missing {kind} evidence under {root}")
    for pid, records in found.items():
        if kind == "graft" and set(records) != set(TRAJECTORIES):
            raise ValueError(f"incomplete {kind} evidence {pid}")
        if kind == "relay" and any(f"cmp:{a}N<-{b}N" not in records for a in SIDES for b in SIDES):
            raise ValueError(f"missing fixed-N relay {pid}")
    return found, {p: digest(p) for p in files}


def parents(args, ids):
    graft, gf = evidence(args.graft, "graft", ids)
    relay, rf = evidence(args.relay, "relay", ids)
    source = args.source.resolve(strict=True)
    main, manifest = digest(source/"answers/main.jsonl"), digest(source/"data/MANIFEST.sha256")
    for pid in ids:
        for rec in graft[pid].values():
            p = rec["provenance"]
            if (p["source"], p["main"], p["manifest"]) != (str(source), main, manifest):
                raise ValueError("graft parent differs")
        for rec in relay[pid].values():
            if (rec["source"], rec["parent_sha256"], rec["manifest_sha256"]) != (str(source), main, manifest):
                raise ValueError("relay parent differs")
        for side in SIDES:
            if not same(graft[pid]["end:"+side*2], relay[pid]["entry:"+side+"N"]):
                raise ValueError("graft and relay endpoints differ")
    provenance = dict(source=str(source), manifest=manifest, main=main, implementation=digest(__file__),
                      graft=gf, relay=rf)
    return graft, relay, provenance


def run_pair(ctx, host, pair, store, ledger, graft, relay, provenance, previous):
    import torch
    from .inc_graft import load_rows, transplant
    from .main_table import answer_record

    pid = pair["pair_id"]
    questions, groups, info, native = ctx.plan(pair)
    reference, raw, cmp = load_rows(host, ctx, info, native, ledger)
    ledger.add(comparison_encodes=2, comparison_aggregates=2)
    hashes = graft["end:NN"]["selection"]["hashes"]
    if (tensor_digest(reference) != hashes["ref"] or tensor_digest(cmp["N"]) != hashes["cmp"]["N"]
            or any(tensor_digest(raw[a]) != hashes["raw"][a] for a in SIDES)):
        raise ValueError("AD inputs differ from graft")
    packs, traces, banks = {}, {}, {}
    for setting, receiver, trajectory, band in design():
        if store.has(pid, setting) and receiver:
            continue
        region, state = trajectory.split(":")
        if receiver is None:
            donor, outer = state
            cells = groups.get(region, [])
            mixed, changed = transplant(raw[outer], raw[donor], cells)
            origin = graft[trajectory]["selection"]
            if (cells != origin["cells"] or changed != origin["changed"] or origin["mixed"] != tensor_digest(mixed)
                    or origin["hashes"] != hashes):
                raise ValueError("graft cells, changed rows or inputs differ")
            packed = host.pack(questions[outer]["body"], (reference[:576], reference[576:]), (mixed, cmp["N"]))
            if (tensor_digest(packed.pos) != hashes["positions"] or tensor_digest(packed.input_ids) != hashes["ids"]
                    or len(packed.query_rows) != 676):
                raise ValueError("packing differs from earlier graft")
            if packs:
                align(packs["N"], packed, packed.query_rows[:576])
            if region == "end":
                packs[outer] = packed
            q, target = questions[outer], None
        else:
            packed = packs[receiver]
            q = questions[receiver]
            own = traces["end:"+receiver*2]
            target = window(own, traces[trajectory], band)
        rows = packed.query_rows[576:]
        select = dict(receiver=receiver, trajectory=trajectory, band=list(band) if band else None,
                      start=int(rows[0]), end=int(rows[-1])+1, clamp="N", donor_raw=graft[trajectory]["selection"]["mixed"],
                      cmp=hashes["cmp"]["N"], pos=hashes["positions"])
        with layer_io(host.lm, packed, rows, target) as hook:
            record = answer_record(host.lm, packed, q, select, "paths", "R1")
        ledger.add(answer_forwards=1, decode_forwards=record["answer"]["steps"] - 1)
        trace = hook.pop("trace")
        if hook["layers"] != 28 or hook["decode_steps"] != record["answer"]["steps"] - 1:
            raise ValueError("incomplete trajectory")
        if receiver is None:
            if not same(record, graft[trajectory]):
                raise ValueError(f"capture differs from graft: {pid} {trajectory}")
            traces[trajectory] = trace
            banks[trajectory] = tensor_digest(torch.stack(trace))
            hook["capture_sha256"] = banks[trajectory]
        else:
            # changed = before -> after within this mixed run (including restores).
            # from_receiver = actual after -> original receiver at the same layer.
            diff = torch.stack([(x != y).any(-1).sum() for x, y in zip(trace, own)]).tolist()
            if diff[0] or any(v and not band[0] <= i <= band[1] for i, v in enumerate(diff, 1)):
                raise ValueError("changed fixed input or non-target layers")
            hook.update(from_receiver=diff, receiver_sha256=banks["end:"+receiver*2], donor_sha256=banks[trajectory])
            if band == WHOLE and region == "end":
                baseline = relay[f"cmp:{receiver}N<-{state[0]}N"]
                if not same(record, baseline) or hook["changed"] != baseline["intervention"]["changed"]:
                    raise ValueError(f"endpoint differs from relay: {pid} {setting}")
                if receiver == state[0] and (any(diff) or any(hook["changed"])):
                    raise ValueError("same-value replay changed")
        del record["truth_letter"], record["truth_semantic"]
        record.update(test="inc-paths", arm="ad-paths", setting=setting, intervention=hook, provenance=provenance)
        if store.has(pid, setting):
            old = previous[pid, setting]
            if not same(record, old) or hook != old["intervention"] or old["selection"] != select:
                raise ValueError("resume trajectory differs")
        else:
            store.put((pid, setting), record)
            ledger.add(rows=1)


def arguments(parser):
    for key in ("source", "pairs", "relay", "graft"):
        parser.add_argument("--"+key, type=Path, required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    args = parser.parse_args()
    run = run_dir()
    for source in (args.source, args.relay, args.graft):
        safe_output(source.resolve(strict=True), run)
    if (run/"answers/paths.jsonl").resolve().parent != run/"answers":
        raise ValueError("unexpected output link")
    ids = pair_list(args.pairs)
    graft, relay, provenance = parents(args, ids)
    provenance["pairs"] = digest(args.pairs)
    store = Store(run/"answers/paths.jsonl")
    previous = {tuple(r["key"]): r for r in store.all()}
    valid = {(pid, x[0]) for pid in ids for x in design()}
    if not previous.keys() <= valid or any(r["provenance"] != provenance for r in previous.values()):
        raise ValueError("stale inputs or different shard")
    if valid == previous.keys():
        return
    import torch
    from .adcopilot import ADHost
    from .inc_graft import Inputs
    ledger = Ledger("inc-paths:ad", run=run)
    with torch.no_grad(), stage(ledger):
        ctx = Inputs(args.source.resolve(), args.pairs, "ad")
        host = ADHost()
        for pair in ctx.pairs:
            pid = pair["pair_id"]
            if all(store.has(pid, s[0]) for s in design()):
                continue
            run_pair(ctx, host, pair, store, ledger, graft[pid], relay[pid], provenance, previous)
            ledger.add(pairs=1)
            progress(f"inc-paths {pid} complete", run=run)


if __name__ == "__main__":
    main()
