"""CPU audit and score-only G8 screen. No answer generation, no access to another split."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

from . import inc_reverse as rev
from .cohort import Sample
from .config import digest
from .inc_parent import auc, emit
from .inc_reverse import LAYERS, MANIFEST, SUPPORTS, read, require
from .inc_score import folds
from .runlog import now, write_json

ARMS = [m+str(h) for h in LAYERS for m in rev.MODES]
QUADS = ("upper-left", "upper-right", "lower-left", "lower-right")


def inspect_shard(source, cache, run, inputs):
    """Bind each record to the archived worker, dispatch, accepted shard and parent index."""
    top, wave = source.parent, run.parent.name
    require(run == top/"work"/wave/run.name, "not an X shard")
    def file(path):
        inputs[str(path)] = digest(path)
        return read(path)
    queue = file(top/"config"/(wave+".queue.json"))
    snapshot = top/"provenance"/wave/"source.json"
    require(queue["run"] == str(top) and queue["stage"] == wave and
            queue["source_hash"] == digest(snapshot), "wrong queue")
    files = file(snapshot)["files"]
    job, = [j for j in queue["jobs"] if j["run"] == str(run)]
    split = run/"pairs.json"
    ids = file(split)
    cmd = ["e002.inc_reverse", "--source", str(source), "--pairs", str(split), "--cache", str(cache)]
    require(job["name"] == run.name and job["cmd"] == cmd and job["data_sha256"] == MANIFEST and
            job["pairs_sha256"] == digest(split) and len(ids) == len(set(ids)) == job["n"], "invalid job")
    proof = run/"provenance/reverse.json"
    meta = file(proof)
    require(meta == rev.metadata(source, cache, split) and
            all(files[k] == v for k,v in meta["files"].items()), "different worker or rules")
    latest = file(run/"logs/latest.json")
    log = Path(latest["log"])
    require(latest["passed"] and latest["code"] == 0 and latest["stage"] == wave and
            latest["argv"][-len(cmd):] == cmd and latest["name"] == job["name"] and
            log.resolve().parent == run/"logs", "worker did not complete")
    inputs[str(log)] = digest(log)
    timing = run/"logs/timing.jsonl"
    inputs[str(timing)] = digest(timing)
    begin, end = [json.loads(line) for line in timing.read_text().splitlines()[-2:]]
    require(begin["event"] == "start" and begin["gpus"] == [latest["uuid"]] and
            begin["pid"] == end["pid"] == latest["pid"] and end["event"] == "end" and
            begin["fingerprint"] == end["fingerprint"] == digest(proof) and
            end["status"] == "passed" and end["name"] == "inc-reverse", "unverified timing")
    n = len(ids)
    c = end["counts"]
    require(c["records"] == 4*n and c["query_vision"] == c["ref_vision"] == 2*n and c["pairs"] == n,
            "wrong number of calls")
    index = run/"acceptance/reverse.json"
    data = file(index)
    require(digest(index) == end["notes"]["index_sha256"] and data["fingerprint"] == digest(proof) and
            data["bitwise"] == ["z","ref_z","pixels_sha256","dev","match_cell","match_sub","top5_cos","top5_pos"],
            "incomplete acceptance")
    records = {(e["pair_id"], e["side"], e["identity"]["support"]):e for e in data["entries"]}
    require(len(records) == len(data["entries"]) == end["notes"]["entries"] == 4*n and
            set(records) == {(p,t,s) for p in ids for t in ("normal","visible") for s in SUPPORTS}, "shard coverage")
    return records, dict(run=str(run), gpu=latest["gpu"], uuid=latest["uuid"], seconds=end["seconds"],
                         start=latest["start"], end=latest["end"], **c)


def parent_rows(source, inputs):
    rows = {}
    for s in SUPPORTS:
        d = source.parent/"summary"/rev.PARENTS[s][0]
        data = read(d/"audit.json")
        inputs[str(d/"audit.json")] = digest(d/"audit.json")
        path = d/"cases.csv"
        inputs[str(path)] = digest(path)
        require(inputs[str(path)] == data["tables"]["cases.csv"] and
                inputs[str(d/"audit.json")] == rev.PARENTS[s][1], "parent digest")
        with path.open() as f:
            names = {"qwen.h"+str(h)+".24"+(".r2" if s == "R2" else ""):h for h in LAYERS}
            for r in csv.DictReader(f):
                if r["arm"] in names:
                    k = (r["pair_id"], s, names[r["arm"]])
                    require(k not in rows, "duplicate parent")
                    rows[k] = r
    return rows


def vote(cells):
    ids = np.asarray(cells)
    votes = 2*(ids//24 >= 12).astype(int) + (ids % 24 >= 12)
    counts = np.bincount(votes, minlength=4)
    # The earliest cell in route order breaks ties, including in the core+tail arms.
    return QUADS[int(votes[np.argmax(counts[votes])])]


def readout(data, seed):
    scores = {}
    for h in LAYERS:
        layer = data["h"+str(h)]
        for prefix in rev.MODES:
            arm = prefix+str(h)
            cells, strengths = rev.order(data, arm, seed)
            require(len(set(cells)) == len(cells) == len(strengths) == 24 and 0 <= min(cells) <= max(cells) < 576,
                    "invalid selection")
            f = layer["f_local"]["dev"][cells].numpy().astype(float)
            scores[arm] = dict(cells=cells, score=float(np.mean(strengths)), loc=vote(cells),
                               local_mean=float(f.mean()), core=cells[:12])
    return scores


def one_pair(sample, pair, support, cache, index, parent, shifts, loc):
    pid = pair["pair_id"]
    sides = {}
    for side, item in sample.sides(pair):
        view = item["view_id"]
        entry = index[pid, side, support]
        path = rev.path_for(sample.run, view, support)
        require(str(path) == entry["path"] and path.resolve() == path and digest(path) == entry["sha256"],
                "cache hash differs from accepted output")
        refid = pair["support"][support]
        data = rev.load_record(sample.run, item, support, refid, cache)
        require(data["identity"] == entry["identity"] and data["content_sha256"] == entry["content_sha256"],
                "feature contents changed")
        sides[side] = readout(data, item["resized_sha256"])
    v, n = sides["visible"], sides["normal"]
    pos, neg = [pair[key]["view_id"] for key in ("visible", "normal")]
    item = sample.items[pos]
    mask = np.asarray(item["coverage"], dtype=float).reshape(576)
    require(np.isfinite(mask).all() and mask.min() >= 0 and mask.sum() > 0, "invalid coverage")
    truth = loc.get(pos)
    require(truth is None or truth in QUADS, "location vocabulary")
    ref = pair["support"][support]
    rows = {}
    for arm in ARMS:
        a,b = v[arm], n[arm]
        coverage = float(mask[a["cells"]].sum()/mask.sum())
        core = float(mask[a["core"]].sum()/mask.sum())
        correct = None if truth is None else int(a["loc"] == truth)
        if arm.startswith("local"):
            x = parent[pid,support,int(arm[-2:])]
            require((a["loc"], b["loc"], a["score"], b["score"]) ==
                    (x["v_loc"], x["n_loc"], float(x["v"]), float(x["n"])) and
                    abs(coverage-float(x["coverage"])) < 1e-12 and
                    ("" if correct is None else str(correct)) == x["location_rank1"], "local control not reproduced")
        rows[arm] = dict(arm=arm, support=support, pair_id=pid, product=pair["product"], camera=pair["camera"],
                         batch=pair["batch"], code=item["defect_code"], area=item["area_bin"], V=pos, N=neg, ref=ref,
                         shift_v=shifts[pos,ref], shift_n=shifts[neg,ref], coverage=coverage, core_coverage=core,
                         tail_coverage=coverage-core, v=a["score"], n=b["score"],
                         v_local=a["local_mean"], n_local=b["local_mean"],
                         D=a["score"]-b["score"], C=(a["score"]+b["score"])/2,
                         rank=int(a["score"] > b["score"]), location_rank1=correct, truth=truth,
                         loc=a["loc"], n_loc=b["loc"], v_cells=a["cells"], n_cells=b["cells"])
    return rows


def calibrate(records):
    """Fit on normals from the OTHER products of the same batch, support and route, before grouping."""
    groups = defaultdict(list)
    for r in records:
        groups[r["arm"],r["support"],r["batch"]].append(r)
    for rows in groups.values():
        v,n,p = [np.array([r[k] for r in rows]) for k in ("v","n","product")]
        for t in (10,5):
            hit, fp, cuts = folds(v,n,p,t/100)
            for i,r in enumerate(rows):
                r["t"+str(t)] = cuts[r["product"]]
                r["hit"+str(t)] = int(hit[i])
                r["fp"+str(t)] = int(fp[i])


def groups(row):
    yield "all"
    yield row["batch"]
    yield row["area"]
    yield "product-"+row["product"]
    qs = row["code"] == "QS"
    yield "QS" if qs else "non_QS"
    if row["product"] != "toy":
        yield "no_toy"
        if qs:
            yield "QS_no_toy"
    if qs:
        yield "QS_"+row["batch"]
        yield "QS_"+row["area"]
        yield "QS_both_shifts_le1" if row["near"] else "QS_either_shift_gt1"


def report(rows):
    """Label-conditioned slices use only the paired N as a diagnostic control."""
    v,n = (np.asarray([r[k] for r in rows]) for k in ("v","n"))
    products = np.asarray([r["product"] for r in rows])
    macro = np.mean([auc(v[products==k],n[products==k]) for k in sorted(set(products))])
    valid = [r for r in rows if r["location_rank1"] is not None]
    return dict(n=len(rows), products=len(set(products)), mean_coverage=np.mean([r["coverage"] for r in rows]),
                mean_core=np.mean([r["core_coverage"] for r in rows]), mean_tail=np.mean([r["tail_coverage"] for r in rows]),
                low=sum(r["coverage"] < .1 for r in rows), high=sum(r["coverage"] > .9 for r in rows),
                wins=int((v>n).sum()), ties=int((v==n).sum()), auc=auc(v,n), within_auc=macro,
                D=np.mean(v-n), C=np.mean((v+n)/2), local_wins=sum(r["v_local"] > r["n_local"] for r in rows),
                n_mean=n.mean(), v_mean=v.mean(), hit10=sum(r["hit10"] for r in rows),
                fp10=sum(r["fp10"] for r in rows), hit5=sum(r["hit5"] for r in rows), fp5=sum(r["fp5"] for r in rows),
                loc_n=len(valid), loc=sum(r["location_rank1"] for r in valid),
                gated10=sum(r["location_rank1"]*r["hit10"] for r in valid),
                rescue=sum(r["rescue"] for r in rows), loss=sum(r["loss"] for r in rows),
                hit_add=sum(r["hit_delta"] > 0 for r in rows), hit_drop=sum(r["hit_delta"] < 0 for r in rows),
                fp_add=sum(r["fp_delta"] > 0 for r in rows), fp_drop=sum(r["fp_delta"] < 0 for r in rows))


def joint(rows):
    def both(k):
        return sum(a[k] and b[k] for a,b in rows)
    def either(k):
        return sum(a[k] or b[k] for a,b in rows)
    valid = [(a,b) for a,b in rows if a["location_rank1"] is not None]
    return dict(n=len(rows), both_hit10=both("hit10"), any_fp10=either("fp10"),
                both_hit5=both("hit5"), any_fp5=either("fp5"),
                both_rank=both("rank"), both_rescue=both("rescue"), either_loss=either("loss"),
                both_coverage=np.mean([a["common_coverage"] for a,b in rows]),
                n_overlap=np.mean([a["n_overlap"] for a,b in rows]), v_overlap=np.mean([a["v_overlap"] for a,b in rows]),
                location_n=len(valid), both_location=sum(a["location_rank1"] and b["location_rank1"] for a,b in valid))


def summarize(cases, items):
    singles, pairs = defaultdict(list), defaultdict(list)
    for (pid,s,arm), a in cases.items():
        if s != "R1":
            continue
        b = cases[pid,"R2",arm]
        require(a["truth"] == b["truth"] and a["V"] == b["V"] and a["N"] == b["N"], "unpaired support")
        mask = np.asarray(items[a["V"]]["coverage"]).reshape(576)
        common = sorted(set(a["v_cells"]) & set(b["v_cells"]))
        for r in (a,b):
            base = cases[pid,r["support"],"local"+arm[-2:]]
            r.update(common_coverage=float(mask[common].sum()/mask.sum()), v_overlap=len(common),
                     n_overlap=len(set(a["n_cells"]) & set(b["n_cells"])), near=max(a["shift_v"], b["shift_v"]) <= 1,
                     local_coverage=base["coverage"], rescue=int(base["coverage"] < .1 and r["coverage"] >= .5),
                     loss=int(base["coverage"] >= .5 and r["coverage"] < .1),
                     hit_delta=r["hit10"]-base["hit10"], fp_delta=r["fp10"]-base["fp10"])
            for group in groups(r):
                singles[arm,r["support"],group].append(r)
        for group in groups(a):
            pairs[arm,group].append((a,b))
    main = [dict(arm=k, support=s, group=g, **report(values)) for (k,s,g),values in singles.items()]
    both = [dict(arm=k, group=g, **joint(values)) for (k,g),values in pairs.items()]
    return main,both


def audit(args):
    start, when = time.monotonic(), now()
    torch.set_num_threads(1)
    source, cache = args.source.resolve(strict=True), args.cache.resolve(strict=True)
    out = args.out.resolve()
    top = source.parent
    require(source == top/"dataset" and cache == top/"cache" and out.is_relative_to(top/"summary")
            and out.name.startswith("reverse") and digest(source/"data/MANIFEST.sha256") == MANIFEST, "wrong source/output")
    sample = Sample(source)
    ids = read(args.pairs)
    pairs = {r["pair_id"]:r for r in sample.pairs}
    require(set(ids) == set(pairs) and len(ids) == len(set(ids)) == 360 and
            set(ids) == set(read(top/"config/all.json")), "incomplete X roster")
    inputs = {str(path):digest(path) for path in (args.pairs.resolve(),source/"data/MANIFEST.sha256",
              top/"config/all.json", source/"data/qc.json", Path(__file__), Path(rev.__file__))}
    index, runs = {}, []
    for run in args.runs:
        records, timing = inspect_shard(source, cache, run.resolve(strict=True), inputs)
        require(not records.keys() & index.keys(), "shards overlap")
        runs.append(timing)
        index.update(records)
    require(set(index) == {(pid,t,s) for pid in ids for t in ("normal","visible") for s in SUPPORTS}, "missing records")
    parent = parent_rows(source, inputs)
    shifts = {(z["a"],z["b"]):max(map(abs,z["shift_cells"])) for z in read(source/"data/qc.json")["comparisons"]
              if z["relation"] in ("query-vs-R1-support","query-vs-R2-support") and z["same_camera"]}
    loc = {q["view_id"]:q["truth_semantic"] for q in sample.questions if q["kind"] == "location"}
    cases = {}
    for pid in ids:
        for s in SUPPORTS:
            rows = one_pair(sample, pairs[pid], s, cache, index, parent, shifts, loc)
            for arm,r in rows.items():
                cases[pid,s,arm] = r
        for side in ("normal","visible"):
            one,two = [index[pid,side,s]["identity"] for s in SUPPORTS]
            require(all(one[k] == two[k] for k in ("view_id","z","image","pixels_sha256")) and
                    one["support_view_id"] != two["support_view_id"], "query/support not isolated")
    require(len(cases) == 360*2*len(ARMS) and sum(r["location_rank1"] is not None for r in cases.values()) ==
            328*2*len(ARMS), "wrong case count")
    calibrate(cases.values())
    main,both = summarize(cases,sample.items)
    transitions = [r for r in cases.values() if r["code"]=="QS" and (r["rescue"] or r["loss"] or r["hit_delta"])]
    tables = {"main.csv":main, "both.csv":both, "cases.csv":list(cases.values()), "qs_changes.csv":transitions}
    hashes = {}
    for name,rows in tables.items():
        if not rows:
            continue
        emit(out/name, rows)
        hashes[name] = digest(out/name)
    result = dict(command=shlex.join([sys.executable,"-B","-m","e002.inc_reverse_check",*sys.argv[1:]]),
                  inputs=inputs, outputs=hashes, runs=runs, start=when, seconds=time.monotonic()-start, rules=rev.RULES,
                  pairs=len(ids), records=len(index), source=str(source), cache=str(cache), manifest=MANIFEST,
                  note="Score-only. H16 primary. No model answer, no inferred type correctness. "
                       "Each support is evaluated alone. Mean of 24 selected source distances, using forward "
                       "local scores on the random tail. local_wins re-scores all 24 with forward local distances. "
                       "Quadrant plurality, ties to earliest route cell. 10/5% targets use OTHER products' "
                       "normal scores in the same batch, support and arm before slicing. N on labeled subsets "
                       "is the paired diagnostic only. Relative to same-depth local top 24, rescue means coverage "
                       "<10% to >=50%, loss is the converse. Joint hits use both supports, FP either support. "
                       "Global offset is diagnostic only. No registration or access to another query for routing.")
    write_json(out/"audit.json", result)
    print("Verified",len(index),"cache entries.",str(out),digest(out/"audit.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "pairs", "cache", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--runs", nargs="+", required=True, type=Path)
    audit(p.parse_args())
