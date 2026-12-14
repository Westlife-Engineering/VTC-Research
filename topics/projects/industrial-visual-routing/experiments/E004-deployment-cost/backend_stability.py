"""Conditional cohort effects, threshold transfer, and changes in the joint miss set."""

from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from shared.evidence import prepared, raw_rows, atomic, parentruns, IND
from shared.scoring import rank_scores
from shared.statistics_utils import ci, ratio, weights, read, write
from analysis_core import verified_file
from timing_health import labels

B = ("eager", "sdpa")
BASE = ("D", "U", "V", "N", "Q", "A", "B", "C", "L")
MATCH3 = ("D", "V", "Q", "C")
PAIRS = {
    "7B": [
        ("C", "B"),
        ("C", "L"),
        ("Q", "N"),
        ("UD", "UP"),
        ("LD", "LP"),
        ("C", "Z616"),
        ("V", "Z616"),
    ],
    "3B": [("C", "Z"), ("V", "Z"), ("Q", "Z")],
}


def point(p, name, x):
    c = ci(x)
    p[name] = c["value"]
    p[name + "_low"] = c["low"]
    p[name + "_high"] = c["high"]
    p[name + "_valid"] = c["valid_reps"]


def ranked(y, cats, scores, alarm, w):
    by = defaultdict(list)
    for c in sorted(set(cats)):
        pick = cats == c
        t = y[pick]
        a = alarm[pick]
        v = w[:, pick]
        by["auroc"].append(rank_scores(t, scores[pick], v)[0])
        by["recall"].append(ratio(v @ (t & a), v @ t))
        by["fpr"].append(ratio(v @ (~t & a), v @ ~t))
    return {k: np.mean(v, axis=0) for k, v in by.items()}


def count_rates(y, cats, alarm):
    out = defaultdict(list)
    for c in sorted(set(cats)):
        p = cats == c
        out["recall"].append(alarm[p & y].mean())
        out["fpr"].append(alarm[p & ~y].mean())
    return {k: np.mean(q) for k, q in out.items()}


def drift(meta, y, cats, baseline, carried, recal):
    out = []
    for stage, a, b in (
        ("reuse", baseline, carried),
        ("reestimate", baseline, recal),
        ("update", carried, recal),
    ):
        entry = dict(**meta, stage=stage, n=len(y), positive=y.sum(), negative=(~y).sum())
        for tag, mask in (("positive", y), ("normal", ~y)):
            entry.update({tag + "_off": np.sum(mask & a & ~b), tag + "_on": np.sum(mask & ~a & b)})
        entry.update(
            tp=np.sum(b & y), fp=np.sum(b & ~y), reference_tp=np.sum(a & y), reference_fp=np.sum(a & ~y)
        )
        for metric, v in count_rates(y, cats, b).items():
            base = count_rates(y, cats, a)[metric]
            entry.update({metric: v, metric + "_reference": base, metric + "_delta": v - base})
        out.append(entry)
    return out


def relative(run, d, scale, samples, w, output, visa):
    idx = {s["id"]: i for i, s in enumerate(samples)}
    cats = np.array([s["category"] for s in samples])
    y = np.array([s["gold"] for s in samples], bool)
    names = labels(scale)
    check = {
        (r["arm"], r["metric"]): r for r in read(verified_file(run, "quality.csv")) if r["source"] == d
    }
    keep = {a for pair in PAIRS[scale] for a in pair}
    book = {l: [None] * len(samples) for l in names}
    for raw in raw_rows(verified_file(run, d + "-test.jsonl.gz")):
        a, b = (raw[tag] for tag in B)
        i = idx[a["id"]]
        l = a["arm"]
        assert a["id"] == b["id"] and a["arm"] == b["arm"] and book[l][i] is None
        assert (
            a["gold"] == b["gold"] == samples[i]["gold"]
            and a["group"] == b["group"] == samples[i]["group_id"]
        )
        book[l][i] = (a, b)
    scores = {}
    for l, fixed in book.items():
        assert all(p is not None for p in fixed)
        state = []
        for j, backend in enumerate(B):
            rows = [p[j] for p in fixed]

            def col(k):
                return np.array([r[k] for r in rows])

            if d == "TRODO":
                valid = np.array([s["gold"] is not None for s in samples])
                success = np.array([r.get("ok", 0) for r in rows])
                assert valid.sum() == 1662
                ms = dict(
                    exact=ratio(w @ success, w @ valid),
                    numeric=ratio(w @ col("numeric_ok"), w.sum(axis=1)),
                    cer=ratio(
                        w @ np.array([r.get("edits", 0) for r in rows]),
                        w @ np.array([r.get("chars", 0) for r in rows]),
                    ),
                )
            else:
                alarm = col("s") > col("threshold")
                state.append(alarm)
                if d == "VisA" and l in (BASE if scale == "7B" else MATCH3):
                    visa[scale, backend, l] = alarm
                if j == 1:
                    carried = col("s") > np.array([p[0]["threshold"] for p in fixed])
                    output["transfer"].extend(
                        drift(dict(source=d, scale=scale, arm=l), y, cats, state[0], carried, state[1])
                    )
                if l not in keep:
                    continue
                ms = ranked(y, cats, col("s"), alarm, w)
            for metric, series in ms.items():
                assert abs(series[0] - float(check[l, metric][backend])) < 1e-9
            scores[l, backend] = ms
    for l, ref in PAIRS[scale]:
        for m in scores[l, "eager"]:
            first, second = (scores[l, b][m] - scores[ref, b][m] for b in B)
            meta = dict(source=d, scale=scale, arm=l, reference=ref, metric=m, n_total=len(samples))
            for name, x in (("eager", first), ("sdpa", second), ("interaction", second - first)):
                point(meta, name, x)
            output["contrasts"].append(meta)


def missed(v, primary, samples, w):
    # Only the original positive micro group, not test-time selector predictions.
    idx = {s["id"]: i for i, s in enumerate(samples)}
    nontrivial = np.array([s.get("micro", False) and bool(s["gold"]) for s in samples], bool)
    assert nontrivial.sum() == 722
    benchmark = {}
    for scale, run in primary.items():
        for r in raw_rows(verified_file(run, "VisA.jsonl.gz")):
            a = r["arm"]
            if a not in BASE:
                continue
            z = benchmark.setdefault((scale, a), np.full(len(samples), -1, dtype=int))
            i = idx[r["id"]]
            assert z[i] < 0 and r["gold"] == samples[i]["gold"]
            z[i] = r["alarm"]
    assert len(benchmark) == 18 and all(z.min() >= 0 for z in benchmark.values())
    for (scale, backend, l), p in v.items():
        if backend == "eager":
            assert np.array_equal(p, benchmark[scale, l])
    assert len(v) == 26
    result = []
    for which in ("7B", "3B", "both"):

        def union(b):
            return np.any(
                [z for (scale, t, l), z in v.items() if b == t and which in ("both", scale)], axis=0
            )

        a, b = union("eager"), union("sdpa")
        original = np.any(
            [z for (scale, l), z in benchmark.items() if which in ("both", scale)], axis=0
        )
        old = nontrivial & ~original
        assert np.all(~a | original)
        assert old.sum() == {"7B": 334, "both": 249}.get(which, old.sum())
        p = dict(
            scale=which,
            n=nontrivial.sum(),
            matched_settings={"7B": 9, "3B": 4, "both": 13}[which],
            original_all_missed=old.sum(),
            original_still_missed=np.sum(old & ~b),
            original_any_alarm=np.sum(old & b),
            matched_eager_missed=np.sum(nontrivial & ~a),
            matched_sdpa_missed=np.sum(nontrivial & ~b),
            both_missed=np.sum(nontrivial & ~a & ~b),
            gained=np.sum(nontrivial & ~a & b),
            lost=np.sum(nontrivial & a & ~b),
        )
        point(p, "matched_delta", ratio(w @ (nontrivial & b) - w @ (nontrivial & a), w @ nontrivial))
        point(p, "original_still_fraction", ratio(w @ (old & ~b), w @ old))
        assert p["matched_eager_missed"] - p["matched_sdpa_missed"] == p["gained"] - p["lost"]
        result.append(p)
    return result


def main():
    out = Path(sys.argv[1])
    s7, s3, q7, q3 = parentruns()
    tables = defaultdict(list)
    visa = {}
    for d in IND:
        samples = prepared(d, "test")
        w = weights(samples)
        for scale, p in (("7B", s7), ("3B", s3)):
            print(d, scale, flush=True)
            relative(p, d, scale, samples, w, tables, visa)
        if d == "VisA":
            tables["joint_misses"] = missed(visa, {"7B": q7, "3B": q3}, samples, w)
    assert len(tables["transfer"]) == 180 and len(tables["contrasts"]) == 120
    for name, t in tables.items():
        write(out / (name + ".csv"), t)
    atomic(
        out / "summary.json",
        dict(
            exploratory=True,
            reps=2000,
            seed=42,
            thresholds="frozen",
            tables={name: len(t) for name, t in tables.items()},
        ),
    )


if __name__ == "__main__":
    main()
