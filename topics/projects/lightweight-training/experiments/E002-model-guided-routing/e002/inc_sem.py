"""Do AD comparator outputs transfer which defect, or only prompt an alarm?

Hash order fixes the A/B roles before looking at labels. N and M are their
respective healthy controls. All arms of a question share A's exact menu.
A,B,N,M use a fixed cmp_N input; trueA/trueB are natural paired controls.
toN_* replays only the indicated comparator trajectory in layers 15..21
and restores the N trajectory in every other layer. Mixed rows are unlabeled.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from .config import digest, hkey, run_dir
from .inc_paths import window
from .inc_relay import align, layer_io, pair_list, safe_output, same
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest

SIDES = ("N", "M", "A", "B")
ARMS = (*SIDES, "trueA", "trueB", *("toN_"+s for s in SIDES))
BAND = (15, 21)
NONE = "no-visible-defect"


def records(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def plan(pairs, questions):
    by_group = defaultdict(list)
    for pair in pairs:
        by_group[pair["product"], pair["camera"], pair["support"]["R1"], pair.get("batch")].append(pair)
    result = {}
    for (product, camera, support, batch), entries in by_group.items():
        ordered = sorted(entries, key=lambda p: hkey(42, "sem-order", [p["pair_id"]]))
        for a, b in zip(ordered[::2], ordered[1::2]):
            ids = [a["pair_id"], b["pair_id"]]
            views = dict(A=a["visible"]["view_id"], B=b["visible"]["view_id"],
                         N=a["normal"]["view_id"], M=b["normal"]["view_id"])
            objects = [p[s]["group_id"] for p in (a, b) for s in ("normal", "visible")]
            if len(set(objects)) != 4 or support in views.values():
                raise ValueError("non-independent donors or support")
            kinds = {}
            for k in ("type", "location"):
                x, y = (questions.get((views[s], k)) for s in "AB")
                if x is None or y is None:
                    continue
                labels = [x["truth_semantic"], y["truth_semantic"]]
                if len(set(labels)) != 2 or NONE in labels or not set(labels+[NONE]) <= set(x["menu"].values()):
                    continue
                kinds[k] = labels
            if kinds:
                result[a["pair_id"]] = dict(pairs=ids, views=views, support=support, product=product,
                                            camera=camera, batch=batch, kinds=kinds)
    return dict(sorted(result.items()))


def dataset(source):
    data = Path(source)/"data"
    q = {(x["view_id"], x["kind"]): x for x in records(data/"questions.jsonl")}
    return plan(records(data/"pairs.jsonl"), q), q


def groups(source):
    return dataset(source)[0]


def prompts(group, questions):
    from .questions import reordered
    view = group["views"]["A"]
    yield "binary", "base", questions[view, "binary"]
    for kind in group["kinds"]:
        base = questions[view, kind]
        yield kind, "base", base
        yield kind, "shift", reordered(base)


def jobs(group):
    yield "binary", "base"
    for kind in group["kinds"]:
        for variant in ("base", "shift"):
            yield kind, variant


def parent_binary(source, plans):
    path = Path(source)/"answers/main.jsonl"
    if not path.is_file():
        return {}
    wanted = {v for group in plans.values() for v in group["views"].values()}
    lookup = {}
    for r in records(path):
        if (r["status"] == "passed" and r["arm"] == "ad-paired" and r["kind"] == "binary"
                and r["variant"] == "base" and r["view_id"] in wanted):
            if r["view_id"] in lookup:
                raise ValueError("duplicate binary parent")
            lookup[r["view_id"]] = r
    if lookup and set(lookup) != wanted:
        raise ValueError("partial AD parent binary coverage")
    return lookup


def provenance(source):
    source = Path(source).resolve()
    main = source/"answers/main.jsonl"
    return dict(source=str(source), manifest=digest(source/"data/MANIFEST.sha256"),
                implementation=digest(__file__), parent=digest(main) if main.is_file() else None)


def execute_prompt(host, group, features, prompt, variant, store, ledger, provenance, previous, bases):
    import torch
    from .main_table import answer_record
    lm = host.lm
    group_id = group["pairs"][0]
    kind = prompt["kind"]
    prefix = (group_id, kind, variant)
    if all(store.has(*prefix, s) for s in ARMS):
        return
    ref = features["N"]["ref"]["z"], features["N"]["cmp_ref"]
    query = {s: f["qry"]["z"] for s, f in features.items()}
    cmp = {s: f["cmp_qry"] for s, f in features.items()}
    baseline = host.pack(prompt["body"], ref, (query["N"], cmp["N"]))
    rows = baseline.query_rows[576:]
    if len(rows) != 100 or not bool((baseline.query_rows.diff() == 1).all()):
        raise ValueError("unexpected query layout")
    hashes = dict(pos=tensor_digest(baseline.pos), ids=tensor_digest(baseline.input_ids),
                  ref=tensor_digest(torch.cat(ref)), raw={s: tensor_digest(x) for s, x in query.items()},
                  cmp={s: tensor_digest(x) for s, x in cmp.items()})
    banks, cache = {}, {}
    for arm in ARMS:
        key = prefix+(arm,)
        if arm not in SIDES and store.has(*key):
            continue
        replay = arm.startswith("toN_")
        source = arm[-1]
        raw = "N" if replay else source
        compare = source if arm.startswith("true") else "N"
        pack = baseline if raw == "N" else host.pack(prompt["body"], ref, (query[raw], cmp[compare]))
        align(baseline, pack, baseline.query_rows if compare != "N" else baseline.query_rows[:576])
        if (not torch.equal(pack.embeds[0, pack.query_rows], torch.cat([query[raw], cmp[compare]]))
                or not torch.equal(pack.embeds[0, pack.ref_rows], torch.cat(ref))):
            raise ValueError("unexpected packed rows")
        selection = dict(raw=raw, compare=compare, trajectory=source if replay else None, band=list(BAND) if replay else None,
                         start=int(rows[0]), end=int(rows[-1])+1, hashes=hashes)
        target = window(banks["N"], banks[source], BAND) if replay else None
        with layer_io(lm, pack, rows, target) as info:
            rec = answer_record(lm, pack, prompt, selection, variant, "R1")
        ledger.add(answer_forwards=1, decode_forwards=rec["answer"]["steps"]-1)
        trace = info.pop("trace")
        if info["layers"] != 28 or info["decode_steps"] != rec["answer"]["steps"]-1:
            raise ValueError("incomplete decoder trace")
        if arm in SIDES:
            banks[arm] = trace
            cache[arm] = rec
        if replay:
            info["from_N"] = torch.stack([(x != y).any(-1).sum() for x, y in zip(trace, banks["N"])]).tolist()
            if any(x and not BAND[0] <= i <= BAND[1] for i, x in enumerate(info["from_N"], 1)):
                raise ValueError("switch leaked outside the output window")
            if source == "N" and (any(info["changed"]) or not same(rec, cache["N"])):
                raise ValueError("identity replay changed")
        if kind == "binary" and arm in ("N", "trueA", "trueB") and bases:
            if not same(rec, bases[group["views"][raw]]):
                raise ValueError("natural binary differs from AD parent")
        # The prompt belongs to A. Keep question metadata separate from the recipient.
        for field in ("role", "area_bin", "defect_code", "truth_letter", "truth_semantic", "view_id", "small_batch"):
            del rec[field]
        rec.update(test="inc-sem", arm=arm, group=group, receiver_view=group["views"][raw],
                   menu=prompt["menu"], intervention=info, provenance=provenance)
        if key in previous:
            old = previous[key]
            if not same(rec, old) or old["selection"] != selection or old["intervention"] != info:
                raise ValueError("resumed AD trajectory changed")
        else:
            store.put(key, rec)
            ledger.add(rows=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True, help="JSON list of group keys from groups(source)")
    args = parser.parse_args()
    run, source = run_dir(), args.source.resolve(strict=True)
    safe_output(source, run)
    if (run/"answers/sem.jsonl").resolve().parent != run/"answers":
        raise ValueError("unexpected output link")
    plans, questions = dataset(source)
    plans = {pid: plans[pid] for pid in pair_list(args.pairs)}
    meta = dict(provenance(source), shard_sha256=digest(args.pairs))
    store = Store(run/"answers/sem.jsonl")
    previous = {tuple(r["key"]): r for r in store.all()}
    wanted = {(pid, k, v, a) for pid, group in plans.items() for k, v in jobs(group) for a in ARMS}
    if not previous.keys() <= wanted or any(r["provenance"] != meta for r in previous.values()):
        raise ValueError("stale input or foreign shard")
    if previous.keys() == wanted:
        return
    import torch
    from .adcopilot import ADHost
    from .cohort import Sample
    from .images import load
    sample = Sample(source)
    bases = parent_binary(source, plans)
    ledger = Ledger("inc-sem:ad", run=run)
    with torch.no_grad(), stage(ledger):
        host = ADHost()
        for pid, group in plans.items():
            if all(store.has(pid, k, v, a) for k, v in jobs(group) for a in ARMS):
                continue
            ref = load(sample.support_image(group["support"]), host.device)[0]
            features = {s: host.pair(ref, load(sample.data/sample.items[v]["image"], host.device)[0], taps=())
                        for s, v in group["views"].items()}
            ledger.add(vision_passes=8, comparison_encodes=4, comparison_aggregates=4)
            if any(not torch.equal(features["N"]["ref"]["z"], f["ref"]["z"])
                   or not torch.equal(features["N"]["cmp_ref"], f["cmp_ref"]) for f in features.values()):
                raise ValueError("AD support varies with query")
            for kind, variant, prompt in prompts(group, questions):
                execute_prompt(host, group, features, prompt, variant, store, ledger, meta, previous, bases)
            del features
            ledger.add(groups=1)
            progress(f"inc-sem AD {pid} complete", run=run)


if __name__ == "__main__":
    main()
