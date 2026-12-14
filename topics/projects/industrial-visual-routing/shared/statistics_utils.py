"""Matched group inference. Rows 0 and 1..B are observed and paired resamples."""

from __future__ import annotations
import numpy as np
from collections import defaultdict
from pathlib import Path
import csv, os

REPLICATES = 2000


def weights(rows, reps=REPLICATES, seed=42):
    """All questions in a group move together. Mixed categories form joint strata."""
    keys = defaultdict(set)
    for r in rows:
        keys[r["group_id"]].add(r["category"])
    strata = defaultdict(list)
    for g in sorted(keys):
        strata[tuple(sorted(keys[g]))].append(g)
    rng = np.random.default_rng(seed)
    m = np.ones((reps + 1, len(keys)), dtype=np.int32, order="C")
    lookup = {k: i for i, k in enumerate(keys)}
    for s, gs in sorted(strata.items()):
        n = len(gs)
        m[1:, [lookup[g] for g in gs]] = rng.multinomial(n, np.full(n, 1.0 / n), size=reps)
    return m[:, [lookup[r["group_id"]] for r in rows]].astype(np.float64, order="C")


def ratio(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b != 0)


def ci(v):
    v = np.asarray(v, dtype=float)
    values = v[1:][np.isfinite(v[1:])]
    lo, hi = np.quantile(values, [0.025, 0.975]) if len(values) > 0 else (np.nan, np.nan)
    return dict(value=float(v[0]), low=float(lo), high=float(hi), valid_reps=len(values))


def transfer(base, new):
    x, y = np.asarray(base).astype(bool), np.asarray(new).astype(bool)
    assert x.shape == y.shape and x.ndim == 1
    n10 = int((x & ~y).sum())
    n01 = int((~x & y).sum())
    safe = lambda a, b: a / b if b else np.nan
    return dict(
        n=len(x),
        both_right=int((x & y).sum()),
        loss=n10,
        gain=n01,
        both_wrong=int((~x & ~y).sum()),
        n_right=int(x.sum()),
        n_wrong=int((~x).sum()),
        loss_rate=safe(n10, x.sum()),
        gain_rate=safe(n01, (~x).sum()),
    )


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_name(path.name + ".part")
    fields = list(dict.fromkeys(k for row in rows for k in row))

    def formatv(v):
        if isinstance(v, (float, np.floating)):
            return "NA" if not np.isfinite(v) else f"{float(v):.12g}"
        return v

    with part.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: formatv(v) for k, v in r.items()})
    part.replace(path)


def read(path):
    with Path(path).open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))
