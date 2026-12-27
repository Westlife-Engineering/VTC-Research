"""D135. Exhaustive product-level oracle on frozen alarm counts, with no retuning."""
from collections import defaultdict
import json
from math import comb
from numbers import Integral
from typing import NamedTuple


TABLES = ("summary", "witness", "by_k", "frequency")
RULES = ("guard", "exact", "local")
OBJECTIVES = ("max_A", "max_timed", "max_A_quarter")
COUNTS = ("positive", "normal", "tiny", "timed")
ARMS = ("r", "x", "p")
FIELDS = COUNTS + tuple(a+"_"+k for a in ARMS for k in ("tp", "tiny_tp", "fp"))


class _Point(NamedTuple):
    mask: int
    saved_A: int
    saved_timed: int
    tp: int
    tiny_tp: int
    fp: int


def _fraction(n, d):
    return n/d if d else None


def _index(rows):
    grouped = defaultdict(dict)
    for src in rows:
        ds, product = src.get("dataset"), src.get("product")
        if not all(isinstance(v, str) and v for v in (ds, product)) or product in grouped[ds]:
            raise ValueError("missing or duplicate product identity")
        r = {}
        for key in FIELDS:
            value = src.get(key)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError("invalid count: "+key)
            r[key] = int(value)
        if r["tiny"] > r["positive"] or r["timed"] > r["positive"]+r["normal"]:
            raise ValueError("invalid denominators")
        for a in ARMS:
            tiny_tp, tp, fp = (r[a+"_"+k] for k in ("tiny_tp", "tp", "fp"))
            if tiny_tp > r["tiny"] or not 0 <= tp-tiny_tp <= r["positive"]-r["tiny"] or fp > r["normal"]:
                raise ValueError("inconsistent alarm counts: "+a)
        grouped[ds][product] = r
    if not grouped:
        raise ValueError("empty product roster")
    return grouped


def _limits(r, guard=False):
    if not guard:
        return r["r_tp"], r["r_tiny_tp"], r["r_fp"]
    # Intersect the two fixed-reference constraints independently per endpoint.
    return (max(r["r_tp"], r["p_tp"]) - (2*r["positive"])//100,
            max(r["r_tiny_tp"], r["p_tiny_tp"]) - (2*r["tiny"])//100,
            min(r["r_fp"], r["p_fp"]) + r["normal"]//100)


def _passes(tp, tiny_tp, fp, limits):
    return tp >= limits[0] and tiny_tp >= limits[1] and fp <= limits[2]


def _enumerate(rows, totals, stop):
    guard, exact = _limits(totals, True), _limits(totals)
    forbidden = sum(1 << i for i, r in enumerate(rows)
                    if not _passes(r["x_tp"], r["x_tiny_tp"], r["x_fp"], _limits(r)))
    pools = {k: [] for k in RULES}
    quarter_total = 0
    for mask in range(1 << len(rows)):
        if mask % 256 == 0:
            stop()
        saved, timed = 0, 0
        tp, tiny_tp, fp = exact
        for i, r in enumerate(rows):
            if mask & (1 << i):
                saved += r["positive"] + r["normal"]
                timed += r["timed"]
                tp += r["x_tp"] - r["r_tp"]
                tiny_tp += r["x_tiny_tp"] - r["r_tiny_tp"]
                fp += r["x_fp"] - r["r_fp"]
        point = _Point(mask, saved, timed, tp, tiny_tp, fp)
        quarter_total += 4*timed >= totals["timed"]
        if _passes(tp, tiny_tp, fp, guard):
            pools["guard"].append(point)
        if _passes(tp, tiny_tp, fp, exact):
            pools["exact"].append(point)
        if not (mask & forbidden):
            pools["local"].append(point)
    return pools, quarter_total if totals["timed"] else None


def _scope(points, total, timed):
    return dict(total=total, feasible=len(points), fraction=_fraction(len(points), total),
                quarter=sum(4*p.saved_timed >= timed for p in points) if timed else None,
                half=sum(2*p.saved_timed > timed for p in points) if timed else None)


def _witness(meta, names, objective, points, total):
    def rank(p):
        costs = (p.saved_A, p.saved_timed)
        if objective == "max_timed":
            costs = costs[::-1]
        return (*costs, p.tiny_tp, p.tp, -p.fp, -p.mask)

    best = max(points, key=rank, default=None)
    row = dict(meta, objective=objective, total=total, feasible=len(points) if total is not None else None)
    if best is None:
        return dict(row, **dict.fromkeys((*_Point._fields, "names", "k", "recall", "tiny_recall", "fpr",
                                          "saved_A_fraction", "saved_timed_fraction")))
    products = [name for i, name in enumerate(names) if best.mask & (1 << i)]
    return dict(row, **best._asdict(), names=json.dumps(products, ensure_ascii=False, separators=(",", ":")),
                k=len(products), recall=_fraction(best.tp, meta["positive"]),
                tiny_recall=_fraction(best.tiny_tp, meta["tiny"]), fpr=_fraction(best.fp, meta["normal"]),
                saved_A_fraction=_fraction(best.saved_A, meta["A"]),
                saved_timed_fraction=_fraction(best.saved_timed, meta["timed"]))


def _report(out, ds, names, totals, rule, points, quarter_total):
    n = len(names)
    size, timed = 1 << n, totals["timed"]
    params = dict(dataset=ds, rule=rule)
    meta = dict(params, products=n, A=totals["positive"]+totals["normal"], **{k: totals[k] for k in COUNTS})
    limits = (None, None, None) if rule == "local" else _limits(totals, rule == "guard")
    best_A = max((p.saved_A for p in points), default=None)
    best = [p for p in points if p.saved_A == best_A]  # before all secondary preferences
    counts = _scope(points, size, timed)
    out["summary"].append(dict(meta, **counts, min_tp=limits[0], min_tiny_tp=limits[1], max_fp=limits[2],
                               best_A_count=len(best), **{k: totals[k] for k in FIELDS if k not in COUNTS}))
    for objective in OBJECTIVES:
        candidates, total = points, size
        if objective == "max_A_quarter":
            candidates = [p for p in points if timed and 4*p.saved_timed >= timed]
            total = quarter_total
        out["witness"].append(_witness(meta, names, objective, candidates, total))
    for k in range(n+1):
        part = [p for p in points if p.mask.bit_count() == k]
        out["by_k"].append(dict(params, k=k, **_scope(part, comb(n, k), timed)))
    for i, product in enumerate(names):
        inc = sum(bool(p.mask & (1 << i)) for p in points)
        opt = sum(bool(p.mask & (1 << i)) for p in best)
        out["frequency"].append(dict(params, product=product, bit=i, total=size, feasible=len(points),
                                     included=inc, frequency=_fraction(inc, len(points)), best_A_count=len(best),
                                     best_A_included=opt, best_A_frequency=_fraction(opt, len(best))))


def analyze(rows, stop=lambda: None):
    """Return separate per-dataset bounds. Saved counts are images, never elapsed time."""
    out = {name: [] for name in TABLES}
    grouped = _index(rows)
    for ds in sorted(grouped):
        names = sorted(grouped[ds])
        ordered = [grouped[ds][name] for name in names]
        totals = {k: sum(r[k] for r in ordered) for k in FIELDS}
        pools, quarter_total = _enumerate(ordered, totals, stop)
        for rule in RULES:
            stop()
            _report(out, ds, names, totals, rule, pools[rule], quarter_total)
    return out
