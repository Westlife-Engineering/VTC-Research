"""CPU acceptance and paired reporting for the R8 normal-prefix diagnostic.

Rebuild H24 cells and M-RoPE without loading Qwen. Reference features and
layer trajectories are attested by GPU hashes and controlled replays.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from statistics import mean, median

import torch

from . import inc_prefix as worker, inc_score as score, inc_stats
from .cohort import Sample, view_key
from .config import NO, YES, digest
from .inc_order_check import validate_answer
from .inc_parent import baseline_rows, emit
from .inc_prefix import ARMS, BASE, CROSS, read, require
from .inc_relay import selected
from .questions import BINARY_PROMPT
from .runlog import tensor_digest, write_json


def positions(ref, query):
    def text(offset, length):
        return torch.arange(offset, offset+length).repeat(3, 1)

    def visual(offset, rows):
        return offset+torch.stack([torch.zeros_like(rows), rows//24, rows%24])

    return torch.cat((text(0, 15), visual(15, ref), text(39, 2),
                      visual(41, query), text(65, 39)), dim=1)[:, None, :]


def origin(sample, pair, q, base, hashes):
    rel = "features/qwen/"+view_key(q["view_id"])+".pt"
    source = sample.run/rel
    sel = base["selection"]
    require(sel["source"] == str(source) and sel["source_hash"] == hashes[rel] == digest(source), "cache hash")
    data = torch.load(source, weights_only=True, map_location="cpu")
    require(data["view_id"] == q["view_id"] and data["support_view_id"] == pair["support"]["R1"]
            == sel["support_view_id"] and data["support"] == sel["support"] == "R1"
            and tuple(data["taps"]) == worker.native.TAPS and data["z"].dtype == torch.bfloat16
            and data["z"].shape == (576, 3584) and q["body"] == BINARY_PROMPT, "cache identity")
    dev = data["dev"][data["taps"].index(24)].tolist()
    require(len(dev) == 576 and all(map(math.isfinite, dev)), "H24 finite")
    cells = torch.tensor(sorted(sorted(range(576), key=lambda i: (-dev[i], i))[:24]))
    idx = torch.arange(576).reshape(24,24)[::3,::3].flatten()
    require(sel["query_cells"] == cells.tolist() and sel["ref_anchors"] == idx.tolist()
            and sel["row_hashes"][1:] == [tensor_digest(x) for x in (idx, data["z"][cells], cells)]
            and sel["pos_sha256"] == tensor_digest(positions(idx, cells)), "baseline H24 or coordinates")
    return idx, cells


def trajectory(group, origin_qid):
    """Inputs are after the hook, changed counts compare immediately before/after it."""
    tips = {a: group[a]["intervention"] for a in ARMS}
    gaps = tips["F"]["different_from_S"]
    require(len(gaps) == 2, "R and Q differences")
    for slot, n, gap in zip(("R","Q"), (64,24), gaps):
        require(len(gap) == 28 and gap[0] == 0 and any(gap) and all(0 <= x <= n for x in gap)
                and tips["S"][slot] != tips["F"][slot], "inactive S/F difference")
    for a, h in tips.items():
        require(h["layers"] == 28 and h["decode_steps"] == group[a]["answer"]["steps"]-1, "incomplete hook")
        if a in ("S", "F"):
            require("changed" not in h and all(len(h[k]) == 64 for k in ("R","Q")), "endpoint")
            continue
        if a == "Cache":
            require(h["R"] == tips["F"]["R"] and h["Q"] is None and h["origin"] == origin_qid, "free Q")
        else:
            require(h["R"] == tips[a[0]]["R"] and h["Q"] == tips[a[1]]["Q"], "wrong trajectory")
        count = 64 if a == "Cache" else 88
        require(len(h["changed"]) == len(h["max_abs"]) == 28 and h["changed"][0] == 0
                and any(h["changed"]) == (a != "SS")
                and all(0 <= n <= count and math.isfinite(d) and d >= 0 and bool(n) == bool(d)
                        for n,d in zip(h["changed"],h["max_abs"])), "intervention accounting")
    require(all(group["S"][k] == group["SS"][k] for k in ("answer","scores","margin")), "SS mismatch")


def validate_group(group, q, pair, base, idx, cells, supports):
    require(set(group) == set(ARMS), "incomplete question")
    trajectory(group, pair["normal"]["view_id"]+"::binary")
    old = base["selection"]
    reference = old["support_view_id"]
    for arm, row in group.items():
        sel = row["selection"]
        anchors = torch.arange(576) if arm == "F" else idx
        n = len(anchors)
        expected = dict(length=n+80, option_tokens=0, query_index=(cells+593).tolist(), rows_query=24,
                        rows_ref=n, stem_tokens=16, text_tokens=56)
        require(row["input"] == expected and row["key"] == [arm,q["question_id"]]
                and row["support"] == "R1" and row["test"] == "inc-prefix" and row["status"] == "passed"
                and row["variant"] == "prefix" and all(row[k] == q[k] for k in score.FIELDS)
                and row["asked_id"] == q["question_id"], "wrong item or template")
        require(sel["row_hashes"][1] == tensor_digest(anchors)
                and sel["row_hashes"][2:] == old["row_hashes"][2:]
                and sel["ref_anchors"] == anchors.tolist()
                and sel["pos_sha256"] == tensor_digest(positions(anchors, cells))
                and all(sel[k] == old[k] for k in ("source","source_hash","support_view_id",
                                                   "template_sha256","query_cells")), "row identity")
        if arm in ("S", "F"):
            signature = (sel["row_hashes"][0], row["intervention"]["R"])
            require(supports.setdefault((reference, arm), signature) == signature,
                    "causal prefix changed across questions or shards")
        else:
            require(sel == group["S"]["selection"], "short receiver changed")
        validate_answer(row, q)
        a = row["answer"]
        require(a["first_in_candidates"] == (a["first_token"] in (YES, NO))
                and a["decode_first"] == (104 if a["steps"] > 1 else None), "decode contract")


def shard_records(shard, sample, args, files):
    root = args.baseline.resolve().parents[1]
    stage = shard.parent.name
    split, path = shard/"pairs.json", shard/"provenance/prefix.json"
    meta = worker.metadata(sample, args, files, split)
    fp, ids = digest(path), read(split)
    require(meta == read(path) and ids and len(ids) == len(set(ids)), "shard fingerprint")
    queue = root/f"config/{stage}.queue.json"
    snap = root/f"provenance/{stage}/source.json"
    cfg = read(queue)
    job, = [x for x in cfg["jobs"] if x["run"] == str(shard)]
    cmd = ["e002.inc_prefix","--source",str(sample.run),"--pairs",str(split),"--baseline",str(args.baseline.resolve())]
    latest = read(shard/"logs/latest.json")
    archive = read(snap)["files"]
    require(shard.parent.parent == root/"work" and cfg["stage"] == stage and cfg["run"] == str(root)
            and digest(snap) == cfg["source_hash"] and all(archive[k] == v for k,v in meta["source_files"].items())
            and latest["passed"] and latest["code"] == 0 and latest["stage"] == stage
            and latest["argv"][-len(cmd):] == job["cmd"] == cmd and job["name"] == latest["name"] == shard.name
            and job["n"] == len(ids) and job["pairs_sha256"] == meta["split"]
            and job["data_sha256"] == sample.manifest_sha256, "unverified queue or process")
    answers = shard/"answers/prefix.jsonl"
    timing = shard/"logs/timing.jsonl"
    end = json.loads(timing.read_text().splitlines()[-1])
    sha = digest(answers)
    count = len(ids)*2*len(ARMS)
    require(end["status"] == "passed" and end["event"] == "end" and end["fingerprint"] == fp
            and end["notes"] == {"answers_sha":sha, "expected":count} and end["counts"]["witness"] == 1,
            "ledger mismatch")
    groups = defaultdict(dict)
    with answers.open() as stream:
        for line in stream:
            row = json.loads(line)
            key, arm = row["question_id"], row["arm"]
            require(arm not in groups[key] and row["fingerprint"] == fp and row["pair_id"] in ids, "duplicate row")
            groups[key][arm] = row
    require(len(groups) == len(ids)*2 and all(set(g) == set(ARMS) for g in groups.values()), "incomplete shard")
    if end["counts"]["previous"] == 0:
        rows = [r for g in groups.values() for r in g.values()]
        counts = end["counts"]
        require(counts["records"] == count and counts["cache_replay"] == counts["ref_vision"] == len(ids)
                and counts["generations"] == count+1 and counts["cache_hits"] == 2*len(ids)
                and counts["prefill_tokens"] == 144+sum(r["input"]["length"] for r in rows),
                "generation accounting")
    proof = dict(meta=fp, queue=digest(queue), snapshot=digest(snap), answers=sha, timing=digest(timing),
                 records=count, latest_counts=end["counts"], latest=digest(shard/"logs/latest.json"))
    return ids, groups, proof


def contrasts(x):
    ss, sf, fs, ff = (x[k] for k in CROSS)
    return {"F-S": x["F"]-x["S"], "Cache-S": x["Cache"]-x["S"], "F-Cache": x["F"]-x["Cache"],
            "Cache-avg": x["Cache"]-x[BASE], "Cache-FS": x["Cache"]-fs, "FF-F": ff-x["F"],
            "R_at_QS": fs-ss, "R_at_QF": ff-sf, "Q_at_RS": sf-ss, "Q_at_RF": ff-fs,
            "R_mean": (fs-ss+ff-sf)/2, "Q_mean": (sf-ss+ff-fs)/2, "interaction": ff-fs-sf+ss}


def summarize(out, sample, pairs, predictions, geo):
    reports, products, cases, flips = [], [], {}, []
    refs = ["q16.pool", BASE, "S", "F", "Cache"]
    for a, rows in predictions.items():
        require(len(rows) == 2*len(pairs), "missing paired records")
        report, cases[a], group = score.metrics(a, rows, pairs, sample.items, geo[a])
        reports.append(report)
        products.extend(group)
    for a, rows in cases.items():
        for ref in refs:
            if ref != a:
                flips.extend(dict(reference=ref, arm=a, **x) for x in score.compare(cases[ref], rows))
    effects = []
    for metric in ("D","C","v","n"):
        vals = [contrasts({k:cases[k][pid][metric] for k in (*ARMS,BASE)}) for pid in pairs]
        for contrast in vals[0]:
            z = [v[contrast] for v in vals]
            effects.append(dict(metric=metric, contrast=contrast, n=len(z), mean=mean(z), median=median(z),
                                positive=sum(v>0 for v in z), negative=sum(v<0 for v in z), zero=z.count(0)))
    for name, rows in (("main", reports), ("product", products), ("flips", flips), ("effects", effects),
                       ("cases", [c for by in cases.values() for c in by.values()])):
        emit(out/(name+".csv"), rows)
    # Re-read CSV as text so inc_stats treats the string "0" as a real observation.
    emit(out/"ci.csv", inc_stats.estimate(inc_stats.read(out/"cases.csv"), refs, 4000, 42))


def run(args):
    root = args.baseline.resolve(strict=True).parents[1]
    out = args.out.resolve()
    require(out.parent == root/"summary" and (not out.exists() or not any(out.iterdir())), "unsafe output")
    sample = Sample(args.source.resolve(strict=True))
    pairs = {p["pair_id"]:p for p in selected(sample, args.pairs)}
    bases, files = worker.baseline_rows(sample, args.baseline)
    cache = read(root/"provenance/parent-cache.json")
    predictions, geo = defaultdict(dict), defaultdict(dict)
    shards, supports, seen = {}, {}, set()

    def add(a, row):
        qid = row["question_id"]
        require(qid not in predictions[a], "duplicate prediction")
        q = sample.by_question[qid]
        z = score.join(row, q)
        z["budget"] = row["input"]["rows_ref"], row["input"]["rows_query"]
        predictions[a][qid] = z
        geo[a][q["view_id"]] = row["selection"]["query_cells"]

    for path in args.runs:
        shard = path.resolve(strict=True)
        ids, groups, proof = shard_records(shard, sample, args, files)
        require(set(ids) <= pairs.keys() and not seen.intersection(ids), "shard overlap")
        seen.update(ids)
        shards[str(shard)] = proof
        probe = read(shard/"acceptance/prefix.json")
        first = bases[pairs[ids[0]]["normal"]["view_id"]]
        require(probe == dict(question_id=first["question_id"], fingerprint=proof["meta"], passed=True,
                              hashes=first["selection"]["row_hashes"], baseline_key=first["key"]), "wrong witness")
        for pid in ids:
            pair = pairs[pid]
            for side in ("normal","visible"):
                view = pair[side]["view_id"]
                base = bases[view]
                qid = view+"::binary"
                q = sample.by_question[qid]
                idx, cells = origin(sample, pair, q, base, cache)
                validate_group(groups[qid], q, pair, base, idx, cells, supports)
                add(BASE, base)
                for a in ARMS:
                    add(a, groups[qid][a])
    require(seen == set(pairs), "incomplete pair union")
    accepted = read(root/"acceptance/parent.json")["verified_evidence"]
    for name in ("answers/main.jsonl","answers/reference.jsonl"):
        require(digest(sample.run/name) == accepted[name], "original baseline changed")
        files[str(sample.run/name)] = accepted[name]
    for a, row in baseline_rows(sample.run):
        if a in ("q16-global","div","full+q16-global") and row["kind"] == "binary" and row["pair_id"] in pairs:
            add(score.NAMES[a], row)
    require(set(predictions) == {*ARMS, BASE, "q16.pool", "q16.full", "div.pool"}, "comparison arms")
    summarize(out, sample, pairs, predictions, geo)
    counts = {k:sum(t["latest_counts"].get(k, 0) for t in shards.values())
              for k in ("ref_vision","cache_hits","cache_replay","generations","prefill_tokens","generated_tokens",
                        "decode_forwards","witness","records","previous","replayed","reference_tokens","query_tokens")}
    audit = dict(n=len(pairs), source=str(sample.run), manifest=sample.manifest_sha256, pairs=digest(args.pairs),
                 arms=sorted(predictions), records=sum(v["records"] for v in shards.values()), shards=shards,
                 reviewed_sources=files, scorer=digest(__file__), stats=digest(inc_stats.__file__),
                 metrics=digest(score.__file__), sha={f.name:digest(f) for f in out.glob("*.csv")},
                 method="4000 paired product draws, seed 42, refit held-out-product normal thresholds",
                 supports=len(supports)//2, cache_bytes_per_prefix=28*64*3584*2, latest_attempts=counts,
                 prefix_rows=dict(cold=15+576, stored_visual_states=64, short_prefill=144, full_prefill=656),
                 cost="One full 576-row reference per F endpoint. Cache replays 64 rows per layer with "
                      "24 free query rows. Repeated support hashes checked across all items. Cold construction "
                      "would require the full prefix once per support. No separate cached kernel or speed claim.",
                 scope="Qwen R1 binary. SS, SF, FS, FF fix both trajectories and are mechanism diagnostics.")
    write_json(out/"audit.json", audit)
    print("R8", len(pairs), "pairs", audit["records"], "new rows", len(supports)//2, "distinct supports")


if __name__ == "__main__":
    run(worker.arguments(check=True))
