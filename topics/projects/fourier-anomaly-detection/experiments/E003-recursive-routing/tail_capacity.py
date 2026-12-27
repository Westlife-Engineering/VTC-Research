"""D134. Strict score cuts at the R69 observed false-alarm budget. Offline only."""
from __future__ import annotations

import math
from numbers import Real

import numpy as np

from oracle_core import combine
import paired as p
from paired import check


ARMS = ("r69_mad", "pool69", "ag_random_16", "Full")
BASE = ARMS[0]
MODES = ("own", "fixed", "pooled")
TABLES = ("products", "summary", "pairs", "omission", "frontier")
METRICS = {"tiny_recall": ("tiny", "tiny_tp"), "recall": ("positive", "tp"),
           "fpr": ("normal", "fp")}
TOTALS = ("normal", "positive", "tiny", "groups", "cal", "fp", "tp", "tiny_tp",
          "q", "slack", "cal_over", "cal_equal")


def _index(rows):
    required = {"id", "group_id", "dataset", "product", "role", "label", "tiny", *ARMS}
    ids, groups = set(), {}
    for r in rows:
        check(isinstance(r, dict) and required <= r.keys(), "missing row fields")
        p.identifiers(r)
        role = r["role"]
        check(role in ("A", "calibration") and (role == "A" or not r["label"]), "invalid split")
        check(r["id"] not in ids, "duplicate image ID")
        ids.add(r["id"])
        key = (*p.product(r), role)
        check(groups.setdefault(r["group_id"], key) == key, "group crosses role or product")
        for arm in ARMS:
            x = r[arm]
            check(isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)
                  and float(x) == x, "invalid or lossy score")
    check(ids, "empty study")
    cells = p.bucket(sorted(rows, key=lambda r: r["id"]), lambda r: (*p.product(r), r["role"]))
    keys = sorted({key[:2] for key in cells})
    check(len(cells) == 2*len(keys), "missing A or calibration product")
    return cells, p.bucket(keys, lambda key: key[0])


class _Product:
    def __init__(self, a, c):
        self.groups = len({r["group_id"] for r in a})
        self.y = np.array([r["label"] for r in a], bool)
        self.tiny = np.array([r["tiny"] for r in a], bool)
        self.normal = ~self.y
        self.masks = {"fpr": self.normal, "recall": self.y, "tiny_recall": self.tiny}
        self.x = {arm: np.array([r[arm] for r in a], float) for arm in ARMS}
        self.cal = {arm: np.array([r[arm] for r in c], float) for arm in ARMS}
        rank = len(c) - len(c)//20 - 1
        self.own = {arm: float(np.partition(v, rank)[rank]) for arm, v in self.cal.items()}
        self.goal = self.counts(self.x[BASE] > self.own[BASE])
        self.q = self.goal[0]

    def counts(self, alarm):
        return tuple(int((alarm & mask).sum()) for mask in (self.normal, self.y, self.tiny))

    def fixed(self, arm):
        # No A positive scores enter this boundary. With no negatives the cap is vacuous.
        v = self.x[arm][self.normal]
        if self.q == len(v):
            return -math.inf
        j = len(v)-1-self.q
        return float(np.partition(v, j)[j])

    def options(self, arm):
        x = self.x[arm]
        # For any other cutoff, lower it to the greatest non-alarmed normal score.
        # This preserves the false positives and can only increase either recall.
        for cut in [-math.inf, *np.unique(x[self.normal]).tolist()]:
            yield (*self.counts(x > cut), cut.hex())

    def record(self, arm, mode, cut):
        x, cal = self.x[arm], self.cal[arm]
        alarm = x > cut
        fp, tp, tiny_tp = self.counts(alarm)
        equal = int(((x == cut) & self.normal).sum())
        over, ties = int((cal > cut).sum()), int((cal == cut).sum())
        if mode == "own":
            check(over <= len(cal)//20 < over+ties, "invalid own rank")
        if mode == "fixed":
            if self.q == self.normal.sum():
                check(cut == -math.inf and alarm.all(), "unrestricted fixed cut")
            else:
                check(fp <= self.q < fp+equal, "invalid normal percentile")
            if arm == BASE:
                check(fp == self.q and cut <= self.own[BASE], "R69 fixed must cover own")
        return dict(normal=int(self.normal.sum()), positive=int(self.y.sum()), tiny=int(self.tiny.sum()),
                    cal=len(cal), groups=self.groups, fp=fp, tp=tp, tiny_tp=tiny_tp,
                    q=self.q, slack=self.q-fp, cut_hex=cut.hex(), cal_over=over,
                    cal_equal=ties, normal_equal=equal), alarm


def _priority(point, floor):
    fp, tp, tiny, _ = point
    return (0, -tiny, -tp, fp) if tp >= floor else (1, -tp, -tiny, fp)


def _pairs(out, ds, products, records, calls):
    masks = {k: np.concatenate([part.masks[k] for part in products.values()]) for k in METRICS}
    whole = {(a, m): np.concatenate([calls[name][a, m] for name in products])
             for a in ARMS for m in MODES}
    for arm in ARMS:
        for mode in MODES:
            for ref in ("own", "fixed"):
                a, b = (arm, mode), (BASE, ref)
                for metric, (_, field) in METRICS.items():
                    x, y = whole[a][masks[metric]], whole[b][masks[metric]]
                    n, hits, ref_hits = len(x), int(x.sum()), int(y.sum())
                    cx, cy = (~x, ~y) if metric == "fpr" else (x, y)
                    change = hits-ref_hits
                    point = change/n*100 if n else None
                    head = dict(dataset=ds, arm=arm, reference=ref, metric=metric)
                    out["pairs"].append(dict(**head, mode=mode, n=n, hits=hits, ref_hits=ref_hits,
                        rescued=int((cx & ~cy).sum()), lost=int((~cx & cy).sum()),
                        both_correct=int((cx & cy).sum()), both_wrong=int((~cx & ~cy).sum()), point=point))
                    if mode != "fixed":
                        continue
                    for name, part in products.items():
                        m = n-int(part.masks[metric].sum())
                        u, v = hits-records[name][a][field], ref_hits-records[name][b][field]
                        out["omission"].append(dict(**head, removed=name, n=m, hits=u, ref_hits=v,
                            original=point, point=(u-v)/m*100 if m else None,
                            reversal=change*(u-v) < 0 if m else None,
                            to_zero=bool(change and u == v) if m else None))


def analyze(rows, stop=lambda: None):
    """Return aggregate rows only. The two hindsight modes may never be used for deployment."""
    out = {name: [] for name in TABLES}
    cells, datasets = _index(list(rows))
    for ds, keys in datasets.items():
        products = {name: _Product(cells[ds, name, "A"], cells[ds, name, "calibration"])
                    for _, name in keys}
        records, calls = ({name: {} for name in products} for _ in range(2))
        cap, floor, goal = (sum(v.goal[k] for v in products.values()) for k in range(3))
        for arm in ARMS:
            stop()
            front = combine({k: list(v.options(arm)) for k, v in products.items()}, max_fp=cap)
            best = min(front, key=lambda z: _priority(z, floor))
            for fp, tp, tiny, _ in front:
                out["frontier"].append(dict(dataset=ds, arm=arm, fp=fp, tp=tp, tiny_tp=tiny,
                                            selected=(fp, tp, tiny) == best[:3]))
            for name, part in products.items():
                cuts = (part.own[arm], part.fixed(arm), float.fromhex(best[3][name]))
                for mode, cut in zip(MODES, cuts, strict=True):
                    info, alarm = part.record(arm, mode, cut)
                    records[name][arm, mode] = info
                    calls[name][arm, mode] = alarm
                    out["products"].append(dict(dataset=ds, product=name, arm=arm, mode=mode, **info))
            for mode in MODES:
                totals = {k: sum(r[arm, mode][k] for r in records.values()) for k in TOTALS}
                fp, tp, tiny = (totals[k] for k in ("fp", "tp", "tiny_tp"))
                if mode == "pooled":
                    check((fp, tp, tiny) == best[:3] and fp <= cap, "pooled witness mismatch")
                out["summary"].append(dict(dataset=ds, arm=arm, mode=mode, products=len(products),
                    **totals, goal_tp=floor, goal_tiny=goal, meets_tp=tp >= floor,
                    meets=fp <= cap and tp >= floor and tiny >= goal))
        _pairs(out, ds, products, records, calls)
    return out
