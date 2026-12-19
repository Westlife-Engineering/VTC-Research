"""Paired, stratified resampling with the source image as the smallest sampling unit."""
from __future__ import annotations

from collections import defaultdict
import csv
import math
from pathlib import Path

import numpy as np

from .spec import SEED


def csv_write(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError(f"Refusing to publish an empty table {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = dict.fromkeys(k for row in rows for k in row)
    with path.open("x", encoding="utf-8", newline="") as writer:
        out = csv.DictWriter(writer, keys, lineterminator="\n")
        out.writeheader()
        for row in rows:
            line = {}
            for k, x in row.items():
                if isinstance(x, (float, np.floating)):
                    if not math.isfinite(x):
                        raise ValueError(f"Not finite {k}={x} in {path}")
                    x = format(x, ".9g")
                line[k] = x
            out.writerow(line)


def cluster_counts(strata, repeats=2000, seed=SEED):
    """Column i is the multiplicity of the original image i, not of a question or phase."""
    bins = defaultdict(list)
    for n, group in enumerate(strata):
        bins[group].append(n)
    if not bins or repeats <= 0:
        raise ValueError("No sampling units or bootstrap draws")
    rng = np.random.default_rng(seed)
    weights = np.zeros((repeats, len(strata)), dtype=np.int32)
    for key in sorted(bins):
        cols = np.array(bins[key], dtype=int)
        weights[:, cols] = rng.multinomial(len(cols), np.full(len(cols), 1 / len(cols)), repeats)
        assert np.all(weights[:, cols].sum(axis=1) == len(cols))
    assert np.all(weights.sum(axis=1) == len(strata))
    return weights


def weighted_quantiles(values, owners, weights, q=(.50, .95), batch=256):
    """Exact ordinary linear quantiles of the expanded bootstrap sample, in chunks."""
    values = np.asarray(values, dtype=np.float64)
    owners = np.asarray(owners, dtype=np.int64)
    weights = np.asarray(weights)
    assert values.shape == owners.shape and values.ndim == 1
    assert np.all(np.isfinite(values)) and len(owners) and owners.min() >= 0
    assert weights.ndim == 2 and owners.max() < weights.shape[1] and np.all(weights >= 0)
    assert weights.dtype.kind in "iu" and all(0 <= p <= 1 for p in q)
    order = np.argsort(values, kind="stable")
    xs, groups = values[order], owners[order]
    result = np.empty((len(q), len(weights)))
    for start in range(0, len(weights), batch):
        cumulative = weights[start:start + batch, groups].cumsum(axis=1, dtype=np.int64)
        assert cumulative[:, -1].min() > 0
        for row, p in enumerate(q):
            at = p * (cumulative[:, -1] - 1)
            lower = np.floor(at).astype(int)
            upper = np.ceil(at).astype(int)
            idx0 = np.argmax(cumulative > lower[:, None], axis=1)
            idx1 = np.argmax(cumulative > upper[:, None], axis=1)
            result[row, start:start + batch] = xs[idx0] + (xs[idx1]-xs[idx0]) * (at-lower)
    return result


def ci(sample):
    if not len(sample) or not np.isfinite(sample).all():
        raise ValueError("An empty or non-finite interval is undefined")
    return np.quantile(sample, [.025, .975]).tolist()


def paired_latency(full, short, owners, weights):
    """Millisecond timings, no winsorization or averaging out reversed rounds."""
    f = np.asarray(full, dtype=np.float64)
    c = np.asarray(short, dtype=np.float64)
    assert f.shape == c.shape and f.min() > 0 and c.min() > 0
    f50, f95 = np.quantile(f, [.50, .95])
    c50, c95 = np.quantile(c, [.50, .95])
    b50, b95 = weighted_quantiles(f, owners, weights)
    a50, a95 = weighted_quantiles(c, owners, weights)
    plo, phi = ci(a50 / b50)
    slo, shi = ci(b50 / a50)
    tlo, thi = ci(a95 / b95)
    delta_lo, delta_hi = ci(a95 - b95)
    return dict(full_p50=f50, cand_p50=c50, ratio=c50/f50, ratio_lo=plo, ratio_hi=phi,
                speedup=f50/c50, speedup_lo=slo, speedup_hi=shi, full_p95=f95, cand_p95=c95,
                tail_ratio=c95/f95, tail_lo=tlo, tail_hi=thi, tail_ms=c95-f95,
                tail_ms_lo=delta_lo, tail_ms_hi=delta_hi,
                point_10=int(c50/f50 <= .9), speed_evidence=int(slo > 1),
                ci_10=int(phi <= .9), tail_bound=int(thi <= 1.05))


def paired_binary(left, right, weights):
    """One outcome per sampling unit, or None on both sides if ineligible."""
    assert len(left) == len(right) == weights.shape[1]
    assert all((a is None) == (b is None) for a, b in zip(left, right, strict=True))
    eligible = np.array([v is not None for v in left], dtype=bool)
    a, b = [np.asarray(x, dtype=object)[eligible].astype(np.int32) for x in (left, right)]
    assert np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all()
    if not a.size:
        return dict(n=0)
    recovered = int(np.sum((a == 0) & (b == 1)))
    lost = int(np.sum((a == 1) & (b == 0)))
    assert recovered - lost == b.sum() - a.sum()
    d = dict(n=a.size, full=int(a.sum()), cand=int(b.sum()), regained=recovered, lost=lost,
             retention=(1 - lost/a.sum()) if a.sum() else None, delta=(b-a).mean())
    w = weights[:, eligible]
    den = w.sum(axis=1)
    if den.min() > 0:
        d["lo"], d["hi"] = ci((w @ (b-a))/den)
    d["empty_draws"] = int(np.sum(den == 0))
    return d
