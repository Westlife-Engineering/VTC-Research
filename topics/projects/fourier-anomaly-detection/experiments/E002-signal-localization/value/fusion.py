"""Actual two-window fusions on the published frequency development cohort.

All rates and paired deltas are fractions. A fusion uses one RMS-normalized
arithmetic or geometric mean map, not two sets of windows. Coverage and miss
are hierarchical means. Region counts refer to raw >=50% hits among tiny
components. In particular, a component below 50% need not be a zero-overlap
image. The stronger parent is chosen by this arm's published macro coverage.
Its nominal paired CI has no selection or multiplicity correction.

Source definitions: explore/placement.py::blend, explore/analysis.py::fusion,
explore/PLAN.md. No per-image, new response, or private Run access.
"""

import csv
import gzip
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path


_ROOT = Path(__file__).resolve().parents[1] / "results" / "frequency"
SOURCES = [_ROOT / name for name in (
    "main.csv", "contrasts.csv", "timing.csv", "diagnostics/fusion_regions.csv.gz", "evidence.json"
)]
_FUSIONS = {
    "F" + code + tag + rule: (a, b, rule)
    for code, a in (("Phase", "Q11"), ("Lap", "FLapEnergy"))
    for tag, b in (("Graph", "Q19"), ("Chroma", "Q06"))
    for rule in ("Sum", "Product")
}
_CELLS = ("neither", "first_only", "second_only", "both")


def _require(value, context):
    if not value:
        raise ValueError(f"inconsistent published frequency data: {context}")


def _number(value):
    if value in (None, ""):
        return None
    x = float(value)
    _require(isfinite(x), value)
    return x


def _same(x, y):
    return isclose(float(x), float(y), abs_tol=2e-12, rel_tol=0)


def _read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def _index(rows, *fields):
    table = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        _require(key not in table, ("duplicate", key))
        table[key] = row
    return table


def _quality(row):
    support = tuple(int(row[k]) for k in ("images_available", "tiny_images_scored",
                                         "tiny_groups_scored", "tiny_regions_scored"))
    _require(support == (926, 388, 212, 784) and row["family"] == "Q" and row["ref"] == "main",
             (row["method"], support))
    rates = {k: _number(row[k]) for k in ("coverage", "miss", "actual")}
    _require(all(0 <= x <= 1 for x in rates.values()) and rates["actual"] <= .1, row["method"])
    return dict(**rates, covered_regions=int(row["tiny_regions_covered_50_draws"]),
                complete_miss_images=int(row["tiny_complete_miss_draws"]))


def _split(cells, spec, candidate, parents):
    """Cross-check the three region marginals against main.csv and every directional count."""
    counts = []
    for i, row in enumerate(cells):
        _require(tuple(row[k] for k in ("source_a", "source_b", "rule")) == spec, spec)
        n, hit, lost = (int(row[k]) for k in ("regions", "covered", "missed"))
        _require(n == hit + lost and min(hit, lost) >= 0, (spec, i))
        _require(0 <= int(row["groups"]) <= int(row["images"]) <= n, (spec, i))
        for j, which in enumerate(("first", "second")):
            actual = int(row[which + "_gained"]), int(row[which + "_lost"])
            _require(actual == ((0, lost) if i & (1 << j) else (hit, 0)), (spec, which, i))
        counts.append((hit, lost))
    _require(sum(map(sum, counts)) == 784, spec)
    _require(sum(h for h, _ in counts) == candidate["covered_regions"], spec)
    for j, p in enumerate(parents):
        _require(sum(counts[1+j]) + sum(counts[3]) == p["covered_regions"], (spec, j))
    return counts


def _changes(counts, j):
    neither, shared = counts[0], counts[3]
    own, other = counts[1+j], counts[2-j]
    gained, lost = neither[0] + other[0], shared[1] + own[1]
    return dict(both_hit=shared[0]+own[0], parent_only_hit=lost, fusion_only_hit=gained,
                both_below_half=neither[1]+other[1], net_regions=gained-lost,
                parent_exclusive=sum(own), exclusive_kept=own[0], exclusive_lost=own[1],
                exclusive_retention=own[0]/sum(own) if sum(own) else None,
                other_exclusive=sum(other), other_exclusive_gained=other[0],
                other_exclusive_not_gained=other[1], neither_parent_gained=neither[0],
                shared_parent_lost=shared[1])


def _paired(row, fusion, parent):
    delta = _number(row["delta"])
    miss = _number(row["miss"])
    _require(_same(row["candidate_mean"], fusion["coverage"])
             and _same(row["opponent_mean"], parent["coverage"])
             and _same(delta, fusion["coverage"]-parent["coverage"])
             and _same(miss, fusion["miss"]-parent["miss"])
             and _same(fusion["actual"], parent["actual"]), (row["method"], row["control"]))
    counts = {k: int(row[k]) for k in ("paired_groups", "change_groups", "group_increased",
                                        "group_decreased", "group_tied", "bootstrap_valid")}
    up, down = counts["group_increased"], counts["group_decreased"]
    _require(min(counts.values()) >= 0 and up+down == counts["change_groups"]
             and up+down+counts["group_tied"] == counts["paired_groups"] == 212, counts)
    ci = {k: _number(row[k]) for k in ("ci_low", "ci_high", "miss_lo", "miss_hi")}
    for lo, hi in (("ci_low", "ci_high"), ("miss_lo", "miss_hi")):
        _require((ci[lo] is None and ci[hi] is None) or
                 (None not in (ci[lo], ci[hi]) and ci[lo] <= ci[hi]), (lo, hi))
    return dict(delta=delta, miss_delta=miss, net_groups=up-down, status=row["status"],
                **ci, **counts, **{k: _number(row[k]) for k in ("a2", "real", "without_vial",
                                                              "worst_omission")},
                omitted_at_min=row["omitted_at_min"], fixed_support={"True": True, "False": False}[row["fixed_support"]])


def _cost(a, b):
    """Only differences of published quantiles. No paired latency inference."""
    cost = dict(timing_scope="unmatched", gpu=None, samples=None, calls=None)
    for field in ("p50_ms", "p95_ms", "peak_bytes"):
        cost.update({field: None, "parent_"+field: None, "delta_"+field: None})
    if not a or not b or any(a[f] != b[f] for f in ("arm", "gpu", "platform", "family", "samples", "calls")):
        return cost
    if (a["platform"], a["family"], a["samples"], a["calls"]) != ("cuda", "Q", "104", "416"):
        return cost
    if not a["gpu"]:
        return cost
    cost.update(timing_scope="gpu41_RTX3090_same_arm_Q", gpu=int(a["gpu"]), samples=104, calls=416)
    for field in ("p50_ms", "p95_ms", "peak_bytes"):
        x, y = (_number(row[field]) for row in (a, b))
        if x is not None and y is not None:
            _require(min(x, y) > 0, field)
            if field == "peak_bytes":
                _require(x.is_integer() and y.is_integer(), field)
                x, y = int(x), int(y)
            cost.update({field: x, "parent_"+field: y, "delta_"+field: x-y})
    return cost


def _tables(main, contrasts, timing, regions):
    quality = _index(main, "arm", "method")
    pairs = _index(contrasts, "arm", "method", "control")
    costs = _index(timing, "arm", "method")
    cells = _index(regions, "arm", "method", "status")
    _require(set(cells) == {(a, m, k) for a in "LMHN" for m in _FUSIONS for k in _CELLS},
             "expected all eight fusions in four arms with four parent states each")
    summaries, changes = [], []
    for arm in "LMHN":
        for m, spec in _FUSIONS.items():
            a, b, rule = spec
            f, pa, pb = [_quality(quality[arm, name]) for name in (m, a, b)]
            counts = _split([cells[arm, m, k] for k in _CELLS], spec, f, (pa, pb))
            strong = None if pa["coverage"] == pb["coverage"] else a if pa["coverage"] > pb["coverage"] else b
            key = dict(study="frequency", cohort="P2b_full", arm=arm, method=m, source_a=a, source_b=b,
                       rule=rule, strong_parent=strong, area_pct=10, hotspot_pct=1,
                       tiny_images=388, tiny_groups=212, regions=784)
            best = {}
            for j, (p, parent) in enumerate(((a, pa), (b, pb))):
                paired = _paired(pairs[arm, m, p], f, parent)
                cost = _cost(costs.get((arm, m)), costs.get((arm, p)))
                movements = _changes(counts, j)
                row = dict(**key, parent=p, is_strong=p == strong if strong else None,
                           **f, **{"parent_"+k: v for k, v in parent.items()},
                           **paired, **movements, **cost)
                changes.append(row)
                if p == strong:
                    best = row
            lap = m.replace("FPhase", "FLap") if a == "Q11" else None
            matched = _paired(pairs[arm, m, lap], f, _quality(quality[arm, lap])) if lap else {}
            summary = dict(**key, **f, coverage_a=pa["coverage"], coverage_b=pb["coverage"],
                           miss_a=pa["miss"], miss_b=pb["miss"],
                           delta_vs_strong=best.get("delta"), miss_delta_vs_strong=best.get("miss_delta"),
                           lap_control=lap, delta_vs_lap=matched.get("delta"),
                           lap_ci_low=matched.get("ci_low"), lap_ci_high=matched.get("ci_high"),
                           miss_delta_vs_lap=matched.get("miss_delta"))
            for k in ("ci_low", "ci_high", "miss_lo", "miss_hi", "paired_groups", "change_groups",
                      "status", "bootstrap_valid", "net_groups", "net_regions",
                      "group_increased", "group_decreased", "group_tied", "fixed_support",
                      "timing_scope", "gpu", "samples", "calls", "p50_ms", "p95_ms", "peak_bytes",
                      "delta_p50_ms", "delta_p95_ms", "delta_peak_bytes"):
                summary[k] = best.get(k)
            for label, (hit, below) in zip(("neither", "a_only", "b_only", "both"), counts):
                summary[label+"_regions"] = hit+below
                summary[label+"_hit"] = hit
                summary[label+"_below_half"] = below
            summaries.append(summary)
    return {"fusion": summaries, "fusion_changes": changes}


def build() -> "dict[str, list[dict]]":
    """Verify only the published artifacts, returning CSV-ready records."""
    *paths, evidence = SOURCES
    record = json.loads(evidence.read_text(encoding="utf-8"))
    _require(record["study"] == "frequency" and "-gpu41-" in record["run"], "study/run")
    for path in paths:
        rel = path.relative_to(evidence.parent).as_posix()
        _require(hashlib.sha256(path.read_bytes()).hexdigest() == record["published"][rel], rel)
    return _tables(*(_read(path) for path in paths))
