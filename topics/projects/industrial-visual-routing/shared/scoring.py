"""Industrial outcomes. Numeric equality never substitutes for display verification."""

from decimal import Decimal
import re, math
from functools import lru_cache
import numpy as np
from shared.statistics_utils import *

try:
    from Levenshtein import distance as edit
except ImportError:

    def edit(a, b):
        prev = list(range(len(b) + 1))
        for i, x in enumerate(a):
            cur = [i + 1]
            for j, y in enumerate(b):
                cur.append(min(cur[-1] + 1, prev[j + 1] + 1, prev[j] + (x != y)))
            prev = cur
        return prev[-1]


NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")
HALF = {i: i - 0xFEE0 for i in range(0xFF01, 0xFF5F)}


def reading(r):
    text = r["raw"].translate(HALF).strip()
    reason = (
        "limit"
        if r["stop"] == "limit"
        else "empty"
        if not text
        else "format"
        if not NUMBER.fullmatch(text)
        else ""
    )
    pred = text if not reason else ""
    numeric = int(bool(pred) and Decimal(pred) == Decimal(r["numeric"]))
    result = dict(prediction=pred, invalid=reason, valid=int(not reason), numeric_ok=numeric)
    g = r["gold"]
    if g is not None:
        assert NUMBER.fullmatch(g) and Decimal(g) == Decimal(r["numeric"])
        result.update(
            ok=int(pred == g),
            edits=edit(g, pred),
            chars=len(g),
            point_missing=int("." in g and "." not in pred),
            point_spurious=int("." not in g and "." in pred),
            point_shift=int(
                "." in g and "." in pred and len(g.split(".")[1]) != len(pred.split(".")[1])
            ),
            point_shift_left=int("." in g and "." in pred and g.index(".") != pred.index(".")),
            leading_dropped=int(
                g.startswith("0") and not g.startswith("0.") and bool(pred) and pred[0] != "0"
            ),
        )
    return result


def defect(r):
    assert np.all(np.isfinite([r["s"], r["yes"], r["no"]]))
    assert r["yes"] <= 1e-5 and r["no"] <= 1e-5 and abs(r["s"] - r["yes"] + r["no"]) < 1.0e-6
    word = r["raw"].strip().lower()
    valid = bool(re.fullmatch(r"(yes|no)[.!]?", word)) and r["stop"] != "limit"
    yes = int(valid and word.startswith("yes"))
    return dict(
        natural=int(yes == r["gold"] and valid),
        natural_yes=yes,
        invalid="" if valid else r["stop"] if not word or r["stop"] == "limit" else "format",
        valid=int(valid),
        s=r["s"],
        yes=r["yes"],
        no=r["no"],
    )


def cutoff(cal):
    vals = np.array(cal, dtype=float)
    assert len(vals) > 0 and np.all(np.isfinite(vals))
    pos = (95 * len(vals) + 99) // 100
    return float(np.partition(vals, pos - 1)[pos - 1])


def calibrate(samples, values):
    assert len(samples) == len(values) and len({s["id"] for s in samples}) == len(samples)
    assert all(s["split"] == "cal" and s["gold"] == 0 and s["official"] == "train" for s in samples)
    assert len(set((s["category"], s["source"]) for s in samples)) == 1
    return cutoff(values)


def rank_scores(y, p, w):
    """Weighted staircase AP and trapezoidal ROC area. Score ties enter as one block."""
    y = np.asarray(y, dtype=bool)
    p = np.asarray(p, float)
    assert p.ndim == 1 and y.shape == p.shape and np.isfinite(p).all() and w.shape[1] == len(y)
    idx = np.argsort(-p, kind="stable")
    y = y[idx]
    q = p[idx]
    ends = np.r_[np.where(np.diff(q) != 0)[0], len(q) - 1]
    au = []
    ap = []
    for start in range(0, len(w), 128):
        batch = w[start : start + 128, idx]
        t = np.cumsum(batch * y, axis=1)[:, ends]
        f = np.cumsum(batch * ~y, axis=1)[:, ends]
        dt = np.diff(t, axis=1, prepend=0)
        df = np.diff(f, axis=1, prepend=0)
        precision = ratio(t, np.maximum(t + f, 1))
        au.extend(ratio(((t - 0.5 * dt) * df).sum(axis=1), t[:, -1] * f[:, -1]))
        ap.extend(ratio((dt * precision).sum(axis=1), t[:, -1]))
    return np.array(au), np.array(ap)


def sparse_fraction(keep, target):
    ids, mass = target
    assert len(ids) == len(mass) > 0 and min(mass) > 0
    return sum(v for i, v in zip(ids, mass, strict=True) if i in keep) / sum(mass)


@lru_cache(maxsize=16)
def union_map(width, height, boxes):
    """Exact union of continuous character rectangles, integrated on the native grid."""
    xs = np.linspace(0, width, 25)
    ys = np.linspace(0, height, 25)
    walls = sorted({x for l, t, r, b in boxes for x in (l, r)})
    hits = np.zeros((24, 24), dtype=float)
    for xl, xr in zip(walls, walls[1:]):
        intervals = sorted((t, b) for l, t, r, b in boxes if l <= xl and r >= xr)
        ends = []
        for t, b in intervals:
            if ends and t <= ends[-1][1]:
                ends[-1] = (ends[-1][0], max(b, ends[-1][1]))
            else:
                ends.append((t, b))
        dx = np.maximum(0, np.minimum(xr, xs[1:]) - np.maximum(xl, xs[:-1]))
        for t, b in ends:
            dy = np.maximum(0, np.minimum(b, ys[1:]) - np.maximum(t, ys[:-1]))
            hits += np.outer(dy, dx)
    assert hits.max() <= width * height / 576 + 1e-7
    idx = np.nonzero(hits.ravel() > 1e-10)[0]
    return idx.tolist(), hits.ravel()[idx].tolist()


def coverage(s, r):
    if "target" not in s or r["n"] != 576:
        return {}
    if r.get("arm") in ("Wrong", "ROI", "Pad", "HiPad", "Hi"):
        return {}
    ids = r.get("focus", r["selected"])
    cells = set(ids)
    assert len(ids) == len(cells)
    frac = sparse_fraction(cells, s["target"])
    hits = cells.intersection(s["target"][0])
    objects = s["char_maps"] if s["source"] == "TRODO" else [a["grid"] for a in s["components"]]
    rates = [sparse_fraction(cells, v) for v in objects]
    near = 1e-8
    out = dict(
        coverage=frac,
        hit=int(frac > near),
        half=int(frac >= 0.5 - near),
        fine=len(cells),
        bg=len(cells) - len(hits),
        target_cells=len(s["target"][0]),
        hits=len(hits),
        target_share=len(hits) / len(cells),
        cell_lift=len(hits) * 576 / len(cells) / len(s["target"][0]),
        lift=frac * 576 / len(cells),
        slots=r["k"] - len(cells),
        object_count=len(rates),
        object_sum=sum(rates),
        object_missed=sum(v <= near for v in rates),
        object_half=sum(v >= 0.5 - near for v in rates),
        all_hit=int(min(rates) > near),
    )
    if "verified_chars" in s:
        union = union_map(*s["size"], tuple(tuple(b) for _, b in s["verified_chars"]))
        value = sparse_fraction(cells, union)
        mult = sum(s["target"][1]) / sum(union[1])
        assert mult >= 1 - 1e-9 and abs(frac - value) <= mult - 1 + 1e-8
        out["union_coverage"] = value
        out["box_overlap"] = int(mult > 1 + 1e-9)
    if s.get("point"):
        out["point_coverage"] = rates[s["gold"].index(".")]
    return out
