"""Turn first healthy paired wall runs into question-weighted times and image-cluster CIs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np

from .estimates import cluster_counts, csv_write, paired_latency
from .evidence import MATCH, audit_timing, coverage, index, samples
from .spec import RUNS, SIZES, digest, put, read, sha
from .timing import ALL, prompts


@dataclass(frozen=True)
class Pair:
    dataset: str
    candidate: str
    projection: str
    mode: str
    fixed: int
    preindex: bool = False
    companion: bool = False


def check_causal_cards(kept):
    """Match the explicit and implicit comparisons by physical device, separately for each length."""
    def device(tag, fixed):
        job = kept[tag, fixed]
        return read(RUNS / "jobs" / job / "request.json")["device"]
    for (tag, fixed) in kept:
        if not tag.startswith("causal.explicit."):
            continue
        other = tag.replace("explicit", "implicit")
        if (tag, fixed) == ("causal.explicit.all.8", 1) and (MATCH, 1) in kept:
            assert (other, 1) in kept and device(other, 1) != device(MATCH, 1)
            other = MATCH
        assert device(tag, fixed) == device(other, fixed), (tag, other, fixed)


def admit(families, validate=True):
    """One complete, healthy block per locked key. No substitution of individual trials."""
    if "implicit" in families and set(families) != {"implicit"}:
        raise ValueError("Keep the alternate prefill in its own family and table")
    kept, ledger, missing, active = coverage(families)
    if missing:
        raise ValueError(f"{len(missing)} uncovered pairs, including {next(iter(missing))}")
    assert not [r for r in active if r["status"] == "active" and index()[r["tag"]][0] in families]
    groups = defaultdict(list)
    for (tag, length), job in sorted(kept.items()):
        _, args = index()[tag]
        dataset, candidate, projection, suite = args[1:5]
        kind = "public" if dataset.startswith("public") else dataset
        groups[Pair(kind, candidate, projection, suite, length, tag.startswith("preindex."), tag == MATCH)].append(job)
    if validate:
        check_causal_cards(kept)
        jobs = sorted(set(kept.values()))
        n = sum(audit_timing(RUNS / "jobs" / j) for j in jobs)
        print("Verified", len(jobs), "jobs", n, "raw requests including warmup and rejected lengths")
    return groups, ledger


def read_length(job, fixed):
    with gzip.open(RUNS / "jobs" / job / "timing.jsonl.gz", "rt") as log:
        for line in log:
            row = json.loads(line)
            if row["fixed"] == fixed and not row["warm"]:
                yield row


@lru_cache(None)
def design(dataset):
    images = samples(dataset)[0]
    if dataset == "public":
        strata = [(r["source"], r["category"], r["status"]) for r in images]
        assert set(Counter(strata).values()) == {2} and len(images) == 152
    else:
        strata = [(r["source"], r["gold"]) for r in images]
    return images, cluster_counts(strata)


def pair_rows(pair, jobs):
    """Align two rows per question per round and reassemble hash-interleaved blocks."""
    inputs, weights = design(pair.dataset)
    assert len(jobs) == len(set(jobs)) == (4 if pair.dataset == "public" else 1)
    ordered = {r["id"]: i for i, r in enumerate(inputs)}
    nphases = 1 if pair.mode == "segments" else 2
    slots = {}
    for job in jobs:
        for row in read_length(job, pair.fixed):
            key = row["arm"], row["id"], row["phase"]
            assert key not in slots
            slots[key] = row, job
    owners, full, short, sources = [], [], [], []
    for image, name, *_ in prompts(inputs, False):
        for phase in range(nphases):
            a, fa = slots.pop(("full", name, phase))
            b, fb = slots.pop((pair.candidate, name, phase))
            assert fa == fb and a["image_id"] == b["image_id"] == image["id"]
            assert a["ordinal"] == b["ordinal"] and {a["slot"], b["slot"]} == {0, 1}
            assert a["text_n"] == b["text_n"] and a["reference_n"] == b["reference_n"]
            assert a["projection"] == b["projection"] == pair.projection
            if ALL[pair.candidate].method != "resize":
                for field in ("input_hash", "visual_hash", "pre_position_hash"):
                    assert a[field] == b[field], (pair, name, field)
            if phase:
                assert full[-1]["slot"] == b["slot"]
            owners.append(ordered[image["id"]])
            full.append(a)
            short.append(b)
            sources.append(fa)
    assert not slots and set(owners) == set(ordered.values())
    return full, short, np.array(owners), weights, sources


def describe(rows, prefix):
    q = lambda key, p: float(np.quantile([r[key] for r in rows], p))
    maximum = lambda key: max(r[key] for r in rows)
    minimum = lambda key: min(r[key] for r in rows)
    return {prefix + k: v for k, v in dict(
        ttft50=q("ttft", .5), ttft95=q("ttft", .95), nt_avg=np.mean([r["nt"] for r in rows]),
        nt_min=minimum("nt"), nt_max=maximum("nt"), capped=sum(r["stop"] == "limit" for r in rows),
        n_min=minimum("n"), n_max=maximum("n"), k_min=minimum("k"), k_max=maximum("k"),
        ref_n=maximum("reference_n"), text_min=minimum("text_n"), text_max=maximum("text_n"),
        seq_min=minimum("length"), seq_max=maximum("length"), peak_bytes=maximum("peak"),
        transient_bytes=maximum("transient"), reserved_bytes=maximum("reserved"),
        start_bytes=maximum("start_alloc"), temperature_max=max(r["after"]["temp"] for r in rows),
        sm_median=np.median([r["before"]["sm"] for r in rows]),
        power_w=np.mean([r["after"]["power"] for r in rows])/1000).items()}


def context(pair, owners, jobs):
    names = sorted(set(jobs))
    gpu = [read(RUNS / "jobs" / n / "request.json")["index"] for n in names]
    return dict(dataset=pair.dataset + ("-match" if pair.companion else ""), projection=pair.projection,
                arm=pair.candidate.replace("prefix-", "preindex-") if pair.preindex else pair.candidate,
                fixed=pair.fixed, mode=pair.mode, images=len(set(owners)),
                requests_per_arm=len(owners), blocks=len(names), gpus="|".join(map(str, gpu)))


def task_timings(pair, f, c, owners, weights, order, full, cand):
    from mmad import TASKS
    inputs, _ = design("public")
    labels = {q["id"]: q["task"] for image in inputs for q in image["questions"]}
    assert len(labels) == 736 and not pair.fixed
    tasks = np.array([labels[r["id"]] for r in f])
    assert set(tasks) == set(TASKS)
    for label in TASKS:
        sel = np.flatnonzero(tasks == label)
        assert len(sel) == 2*sum(t == label for t in labels.values())
        meta = context(pair, owners[sel], [order[i] for i in sel])
        metrics = paired_latency(full[sel],cand[sel],owners[sel],weights)
        yield dict(**meta, task=label, questions=len(sel)//2, **metrics,
                   f_nt_avg=np.mean([f[i]["nt"] for i in sel]), c_nt_avg=np.mean([c[i]["nt"] for i in sel]),
                   f_ttft50=np.median([f[i]["ttft"] for i in sel]), c_ttft50=np.median([c[i]["ttft"] for i in sel]))


def aggregate(pair, jobs, by_task=None):
    f, c, owners, weights, order = pair_rows(pair, jobs)
    base = context(pair, owners, order)
    if pair.mode == "segments":
        parts = []
        for name, rows in (("full", f), ("candidate", c)):
            fields = sorted({key for r in rows for key in r["parts"]})
            means = {key: np.mean([r["parts"].get(key, 0) for r in rows]) for key in fields}
            total = np.mean([r["e2e"] for r in rows])
            assert abs(sum(means.values()) - total) < 1e-5
            # The arm's projection policy and its timed vocabulary projection share a name.
            parts.append(dict(**base, side=name, total=total,
                              **{field+"_ms":value for field,value in means.items()}))
        return parts, []
    full = np.array([r["e2e"] for r in f])
    cand = np.array([r["e2e"] for r in c])
    stats = paired_latency(full, cand, owners, weights)
    if by_task is not None and pair.dataset == "public":
        by_task.extend(task_timings(pair, f, c, owners, weights, order, full, cand))
    rows = [dict(**base, **stats, **describe(f, "f_"), **describe(c, "c_"))]
    checks = []
    for job in sorted(set(order)):
        for phase in (0, 1):
            idx = [i for i, r in enumerate(f) if r["phase"] == phase and order[i] == job]
            mf, mc = np.median(full[idx]), np.median(cand[idx])
            checks.append(dict(**base, job=job, phase=phase, n=len(idx),
                               full_p50=mf, cand_p50=mc, ratio=mc/mf,
                               answer_length_differences=sum(f[i]["nt"] != c[i]["nt"] for i in idx)))
    return rows, checks


def freeze_scales(rows, ledger):
    """Select solely from candidate time in the 24-image dev set, before legacy replay."""
    pool, choice = {}, {}
    for r in rows:
        assert r["dataset"] == "cal" and r["fixed"] == 8 and r["images"] == 24
        pool[r["projection"], r["arm"]] = float(r["cand_p50"])
    for (projection, name), latency in pool.items():
        if name.startswith("resize-"):
            continue
        k = min(SIZES, key=lambda scale: (
            abs(latency - pool[projection, f"resize-{scale:g}"]), scale))
        matched = f"resize-{k:g}"
        choice[projection + "." + name] = dict(arm=matched, target=latency, resized=pool[projection, matched])
    assert len(choice) == (len(ALL) - len(SIZES)) * 2
    assert len({r["gpus"] for r in rows}) == 1, "recheck calibration on one card"
    token = dict(method="nearest p50 fixed 8, ties smaller", dev=digest(samples("cal")),
                 choices=choice, jobs=sorted(r["job"] for r in ledger if r["accepted"]))
    path = RUNS / "matrix/scales.json"
    if not path.exists():
        put(path, token)
    assert read(path) == token, "calibration lock differs"
    print("Calibration lock", sha(path), flush=True)


def derive(rows):
    data = {(r["dataset"], r["projection"], r["arm"], r["fixed"]): r for r in rows}
    assert len(rows) == len(data)
    paired, scales = [], []
    for (dataset, column, arm, fixed), r in data.items():
        if column == "last" and (dataset, "all", arm, fixed) in data:
            ref = data[dataset, "all", arm, fixed]
            paired.append(dict(dataset=dataset, arm=arm, fixed=fixed, last_ratio=r["ratio"],
                               all_ratio=ref["ratio"], last_saving=1-r["ratio"],
                               all_saving=1-ref["ratio"], saving_delta_pp=100*(ref["ratio"]-r["ratio"])))
        if dataset == "legacy" and not arm.startswith(("resize", "preindex")):
            lock = read(RUNS / "matrix/scales.json")["choices"][column + "." + arm]
            scaled = data[dataset, column, lock["arm"], fixed]
            distance = scaled["cand_p50"]/r["cand_p50"] - 1
            scales.append(dict(projection=column, arm=arm, fixed=fixed,
                               calibration_target=lock["target"], calibration_resized=lock["resized"],
                               resize=lock["arm"], target_p50=r["cand_p50"], resized_p50=scaled["cand_p50"],
                               full_target=r["full_p50"], full_resized=scaled["full_p50"],
                               discrepancy=distance, same_gpu=int(r["gpus"] == scaled["gpus"]),
                               within_5pct=int(r["gpus"] == scaled["gpus"] and abs(distance) <= .05),
                               target_gpus=r["gpus"], resize_gpus=scaled["gpus"]))
    return paired, scales


def compile_tables(families, out):
    groups, ledger = admit(families)
    walls, segments, diagnostics, by_task = [], [], [], []
    for key, ids in groups.items():
        rows, checks = aggregate(key, ids, by_task)
        (segments if key.mode == "segments" else walls).extend(rows)
        diagnostics.extend(checks)
    if "cal" in families:
        freeze_scales([r for r in walls if r["dataset"] == "cal"],
                      [r for r in ledger if r["family"] == "cal"])
    csv_write(out / "health.csv", ledger)
    for name, observations in (("timing", walls), ("segments", segments), ("timing-by-task", by_task),
                               ("directions", diagnostics)):
        if observations:
            csv_write(out / (name + ".csv"), observations)
    effects, scales = derive(walls)
    if effects:
        csv_write(out / "projections.csv", effects)
    if scales:
        csv_write(out / "matched-resize.csv", scales)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("families", nargs="+")
    opt = a.parse_args()
    compile_tables(opt.families, opt.out)
