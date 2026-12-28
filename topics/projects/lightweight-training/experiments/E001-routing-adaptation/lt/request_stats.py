"""Paired E001 B1 statistics for completed requests. No device or raw data access.

One question per workpiece. Latencies pool the individual requests. Each bootstrap
draw takes all arms and all repeats of every sampled workpiece together. Quality
counts only the first repeat after checking stability. Fixed lengths are diagnostics.
"""
from collections import Counter
from itertools import combinations

import numpy as np

from .score_io import FIELDS, check
from .timing_panel import SEED, arm_order


CLOCKS = {"ttft": "ttft_ns", "last": "last_ns", "e2e": "elapsed_ns"}
QUANTILES = (50, 95)
COUNTS = ("index", "repeat", "order", "generated", "input_length", "kq", "kr",
          "baseline_bytes", "peak_bytes", "peak_reserved", "transfer_bytes",
          "ttft_ns", "last_ns", "elapsed_ns", "cpu_ns")
IDENTITY = ("qid", "group_id", "field", "answer")
STABLE = ("pred", "invalid", "text_ok", "generated", "stop", "input_length", "kq", "kr", "transfer_bytes")
REQUIRED = set(COUNTS + IDENTITY + STABLE + ("arm",))


def _validate(records, names, n, repeats):
    """Accept shuffled rows, but require exactly one correctly ranked entry per cell."""
    check(len(records) == n * repeats * len(names), "wrong request count")
    cells, identities, outcomes = {}, {}, {}
    fixed_lengths = set()
    for x in records:
        check(isinstance(x, dict) and REQUIRED <= x.keys(), "missing request field")
        for key in COUNTS:
            # JSON integers only, rejecting bool, NaN, infinity and out-of-range clocks.
            check(type(x[key]) is int and 0 <= x[key] < 2**63, f"invalid {key}")
        i, r, a = x["index"], x["repeat"], x["arm"]
        check(i < n and r < repeats and a in names, "request outside panel")
        key = i, r, a
        check(key not in cells, f"duplicate request {key}")
        order = arm_order(names, i, r)
        check(x["order"] < len(order) and order[x["order"]] == a, f"wrong rank {key}")
        ident = tuple(x[k] for k in IDENTITY)
        check(all(isinstance(v, str) and v.strip() for v in ident) and x["field"] in FIELDS,
              f"bad question {key}")
        check(identities.setdefault(i, ident) == ident, f"mismatched question {key}")
        check(isinstance(x["pred"], str) and type(x["invalid"]) is bool and type(x["text_ok"]) is bool,
              f"invalid answer types {key}")
        check(not (x["invalid"] and x["pred"] == x["answer"]), f"invalid correct answer {key}")
        check(x["stop"] in ("eos", "limit", "fixed") and x["generated"] > 0, f"bad stop {key}")
        fixed_lengths.add(x["generated"] if x["stop"] == "fixed" else None)
        check(x["input_length"] > x["kq"] + x["kr"] and x["kq"] > 0, f"bad input length {key}")
        check(0 < x["ttft_ns"] <= x["last_ns"] <= x["elapsed_ns"] and
              (x["generated"] == 1 or x["last_ns"] > x["ttft_ns"]), f"bad clock order {key}")
        check(x["baseline_bytes"] <= x["peak_bytes"] <= x["peak_reserved"], f"bad memory {key}")
        outcome = tuple(x[k] for k in STABLE)
        check(outcomes.setdefault((i, a), outcome) == outcome, f"unstable repeat {key}")
        cells[key] = x
    check(len(fixed_lengths) == 1, "mixed fixed lengths or natural and fixed requests")
    check(len({v[0] for v in identities.values()}) == n, "duplicate qid")
    check(len({v[1] for v in identities.values()}) == n, "duplicate workpiece")
    return cells


def _summary(name, rows, first):
    stops = Counter(x["stop"] for x in rows)
    multiple = [x for x in rows if x["generated"] > 1]
    decode_ids = sum(x["generated"] - 1 for x in multiple)
    decode_ns = sum(x["last_ns"] - x["ttft_ns"] for x in multiple)
    out = dict(arm=name, n=len(first), requests=len(rows),
               correct=sum(x["pred"] == x["answer"] for x in first),
               invalid=sum(x["invalid"] for x in first),
               text_correct=sum(x["text_ok"] for x in first),
               eos=stops["eos"], limit=stops["limit"], fixed=stops["fixed"],
               output_ids=sum(x["generated"] for x in rows),
               decode_ids=decode_ids, decode_requests=len(multiple), decode_ms=decode_ns / 1e6,
               tpot_ms=decode_ns / (1e6 * decode_ids) if decode_ids else None,
               decode_ids_per_s=decode_ids * 1e9 / decode_ns if decode_ids else None,
               peak_bytes=max(x["peak_bytes"] for x in rows),
               peak_reserved=max(x["peak_reserved"] for x in rows),
               baseline_bytes=max(x["baseline_bytes"] for x in rows),
               incremental_peak=max(x["peak_bytes"] - x["baseline_bytes"] for x in rows))
    for field in FIELDS:
        group = [x for x in first if x["field"] == field]
        out[field + "_n"] = len(group)
        out[field + "_correct"] = sum(x["pred"] == x["answer"] for x in group)
        out[field + "_text_correct"] = sum(x["text_ok"] for x in group)
    for key in ("input_length", "generated", "kq", "kr", "transfer_bytes"):
        values = [x[key] for x in rows]
        out[key + "_min"] = min(values)
        out[key + "_mean"] = sum(values) / len(rows)
        out[key + "_max"] = max(values)
    for metric, key in {**CLOCKS, "cpu": "cpu_ns"}.items():
        ns = [x[key] for x in rows]
        out[metric + "_total_s"] = sum(ns) / 1e9
        out[metric + "_mean_ms"] = sum(ns) / (1e6 * len(ns))
        for p, value in zip(QUANTILES, np.percentile(np.array(ns) / 1e6, QUANTILES, method="linear")):
            out[f"{metric}_p{p}_ms"] = float(value)
        if metric != "cpu":
            prefix = "" if metric == "e2e" else metric + "_"
            out[prefix + "requests_per_s"] = len(rows) * 1e9 / sum(ns)
    return out


def _transitions(first, a, b):
    for criterion in ("first", "text"):
        def correct(x):
            return x["pred"] == x["answer"] if criterion == "first" else x["text_ok"]
        pairs = Counter((correct(x), correct(y)) for x, y in zip(first[a], first[b], strict=True))
        both, neither = pairs[True, True], pairs[False, False]
        rescued, lost = pairs[False, True], pairs[True, False]
        yield dict(reference=a, arm=b, criterion=criterion, n=len(first[a]),
                   reference_correct=both + lost, correct=both + rescued,
                   rescued=rescued, lost=lost, both_correct=both, both_wrong=neither)


def _contrasts(ms, names, draws):
    """[workpiece, repeat, arm, clock] -> one row for each pair, clock and percentile."""
    n, repeats = ms.shape[:2]
    actual = np.percentile(ms, QUANTILES, axis=(0, 1), method="linear")
    per_repeat = np.percentile(ms, QUANTILES, axis=0, method="linear")
    # Bound temporary memory independently of draw count. All contrasts share draws.
    rng = np.random.default_rng(SEED)
    samples = []
    for start in range(0, draws, 32):
        idx = rng.integers(n, size=(min(32, draws - start), n))
        samples.append(np.percentile(ms[idx], QUANTILES, axis=(1, 2), method="linear"))
    boot = np.concatenate(samples, axis=1)  # percentile, draw, arm, clock
    for i, j in combinations(range(len(names)), 2):
        for k, metric in enumerate(CLOCKS):
            for p, level in enumerate(QUANTILES):
                ref, arm = actual[p, [i, j], k]
                x, y = boot[p, :, i, k], boot[p, :, j, k]
                row = dict(reference=names[i], arm=names[j], metric=metric, percentile=f"p{level}")
                for key, point, values in (("reference_ms", ref, x), ("ms", arm, y),
                                           ("delta_ms", arm - ref, y - x), ("speedup", ref / arm, x / y)):
                    lo, hi = np.percentile(values, (2.5, 97.5), method="linear")
                    row[key], row[key + "_lo"], row[key + "_hi"] = float(point), float(lo), float(hi)
                for r in range(repeats):
                    row[f"repeat_{r}_delta_ms"] = float(per_repeat[p, r, j, k] - per_repeat[p, r, i, k])
                yield row


def summarize(records, names, n, repeats, draws=2000):
    """Summarize one natural or one fixed-length panel, excluding warmup.

    Positive delta_ms means slower. Speedup is reference divided by candidate.
    TPOT pools post-first ID time and count. B1 rates divide by summed durations.
    All percentiles and intervals use linear interpolation.
    """
    check(all(type(v) is int and v > 0 for v in (n, repeats, draws)) and repeats <= 3,
          "invalid panel size, repeats or draws")
    check(isinstance(names, (list, tuple)) and len(names) > 0 and
          all(isinstance(a, str) and a.strip() for a in names) and len(set(names)) == len(names),
          "invalid arm names")
    cells = _validate(records, names, n, repeats)
    rows = {a: [cells[i, r, a] for i in range(n) for r in range(repeats)] for a in names}
    first = {a: rows[a][::repeats] for a in names}
    ms = np.array([[[x[key] for key in CLOCKS.values()] for x in rows[a]] for a in names],
                  dtype=np.float64).transpose(1, 0, 2).reshape(n, repeats, len(names), len(CLOCKS)) / 1e6
    return dict(groups=n, repeats=repeats, requests_per_arm=n * repeats, draws=draws, seed=SEED,
                summary=[_summary(a, rows[a], first[a]) for a in names],
                transitions=[row for a, b in combinations(names, 2) for row in _transitions(first, a, b)],
                contrasts=list(_contrasts(ms, names, draws)))
