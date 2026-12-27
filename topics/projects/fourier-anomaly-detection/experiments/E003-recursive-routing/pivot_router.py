"""R73. Seven independent merger pivots over three FP32 direction Grams."""
from __future__ import annotations

import numpy as np
import torch

from control import digest
from direction_router import directions
import low_prototype as lp
import pivot_core as core
from route_arms import row_signature


DESIGN = (("one", "span", "a"), ("one", "line", "a"), ("one", "frozen", "a"),
          ("x", "span", "a"), ("x", "line", "a"), ("one", "span", "one"), ("ten", "span", "a"))
MODES = {"r73_" + "_".join(spec): spec for spec in DESIGN}
ARMS = list(MODES)
PRIMARY = ARMS[0]
CHECK = "r73_oracle"
ALL = [*ARMS, CHECK]
N, K, PREFIX = 576, 192, 12
TAU = 64.*np.finfo(np.float32).eps
SOURCES = ("one", "x", "ten")
SEQUENCES = ("score", "novelty", "active", "final_novelty")
SCALARS = ("steps", "rank", "fallback_steps", "first_fallback", "fallback_reason",
           "zero_score_steps", "min_raw", "max_raw", "max_abs_corr")


def needs(arm):
    if arm not in ALL:
        raise KeyError(arm)
    return (), ("merger",)


def geometry(f):
    a = f.a.cpu().numpy()
    q, bank, nn = f.query, f.normal, f.indices
    assert q.dtype == bank.dtype == torch.float32 and nn.shape == (N, 10)
    one, fb1 = lp.direction(q, bank.index_select(0, nn[:, 0]))
    ten, fb10 = directions(q, bank, nn)
    ten = ten @ ten.T
    assert np.array_equal(ten.cpu().numpy(), f.residual)
    grams = {"one": one.cpu().numpy(), "x": f.gram, "ten": f.residual}
    return a, grams, nn.cpu().numpy(), {"one": fb1, "x": 0, "ten": fb10}


def correlation(gram):
    assert gram.shape == (N, N) and gram.dtype == np.float32 and np.isfinite(gram).all()
    g = gram.astype(np.float64)
    norm2 = g.diagonal().copy()
    assert norm2.min() > 0
    b = (.5 * (g + g.T)) / np.sqrt(np.outer(norm2, norm2))
    np.fill_diagonal(b, 1.)
    return b


def terminal(b, order, final, mode, trace):
    """Rebuild the last unselected energies in FP64 without incremental updates."""
    assert final.shape == (N,) and np.all(final[order] == 0)
    if mode == "span" and trace["fallback_reason"] == "rank":
        return None
    left = np.ones(N, dtype=bool)
    left[order] = False
    active = order[:1] if mode == "frozen" else order[:K-trace["fallback_steps"]]
    cross = b[active][:, left]
    if mode == "span":
        assert len(active) == trace["rank"]
        coefficients = np.linalg.solve(b[np.ix_(active, active)], cross)
        raw = 1. - (cross * coefficients).sum(0)
        tol = 1.e-8
    else:
        raw = 1. - np.square(cross).max(0)
        tol = 1.e-12
    got = final[left]
    assert np.isfinite(raw).all() and raw.min() >= -TAU-tol and raw.max() <= 1.+TAU+tol
    # Compare to the interval represented by a clipped zero. A near-threshold
    # mathematical energy may land on either side under a different factorization.
    residual = np.where(got == 0., np.maximum(raw - TAU, 0.), np.abs(got - np.minimum(1., raw)))
    gap = float(residual.max())
    assert gap <= tol, (mode, gap)
    return gap


def validate(a, order, trace, mode, weight):
    assert order.shape == (K,) and order.dtype == np.int64 and len(np.unique(order)) == K
    assert order.min() >= 0 and order.max() < N and order[0] == a.argmax()
    score, novelty, active, final = (np.asarray(trace[k]) for k in SEQUENCES)
    assert score.shape == novelty.shape == active.shape == (K,) and final.shape == (N,)
    assert np.isfinite(score).all() and novelty[0] == 1. and active[0] == N
    assert all(((x == 0.) | ((x > TAU) & (x <= 1.))).all() for x in (novelty, final))
    assert active.dtype.kind == "i" and np.all(active >= 0) and np.all(active <= N-np.arange(K))
    assert np.all(np.diff(score) <= 0.) and np.all(np.diff(active) <= 0)
    assert np.array_equal(score, a[order].astype(float)*novelty if weight == "a" else novelty)
    assert not np.any(final[order]) and np.count_nonzero(final) <= active[-1]
    assert trace["steps"] == (2 if mode == "frozen" else K)
    fb = trace["fallback_steps"]
    assert type(fb) is int and 0 <= fb < K
    assert trace["rank"] == (K-fb if mode == "span" else None)
    assert trace["zero_score_steps"] == np.count_nonzero(score == 0) == fb+int(score[0] == 0.)
    assert trace["first_fallback"] == (K-fb+1 if fb else None)
    reason = None
    if fb:
        reason = "weight" if active[-fb] else ("rank" if mode == "span" else "coverage")
        rest = np.setdiff1d(np.arange(N), order[:-fb])
        assert np.array_equal(order[-fb:], rest[:fb]) and not np.any(score[-fb:])
    assert trace["fallback_reason"] == reason
    assert -TAU <= trace["min_raw"] <= 1. <= trace["max_raw"] <= 1.+TAU
    assert 0 <= trace["max_abs_corr"] and trace["max_abs_corr"]**2 <= 1.+TAU+1.e-14
    return score, novelty, active, final


def certificate(a, order, t, mode, weight):
    score, novelty, active, final = validate(a, order, t, mode, weight)
    meta = {k: t[k] for k in SCALARS}
    for key, series in zip(SEQUENCES, (score, novelty, active, final), strict=True):
        meta[key+"_sha"] = row_signature(series.astype("<i8" if key == "active" else "<f8", copy=False))
    metrics = dict(first_a=float(a[order[0]]), last_a=float(a[order[-1]]),
                   selected_a=float(a[order].sum(dtype=np.float64)), total_a=float(a.sum(dtype=np.float64)),
                   first_score=float(score[0]), last_score=float(score[-1]), score_sum=float(score.sum()),
                   last_novelty=float(novelty[-1]), novelty_sum=float(novelty.sum()),
                   last_active=int(active[-1]), active_sum=int(active.sum()),
                   remaining=int(np.count_nonzero(final)), energy=float(final.sum()),
                   weighted_energy=float((a*final).sum()), peak_energy=float(final.max()))
    return meta, metrics


def _neighbors(nn, order):
    x = nn[order]
    return dict(first_rows=len(np.unique(x[:, 0])), first_images=len(np.unique(x[:, 0]//N)),
                ten_rows=len(np.unique(x)), ten_images=len(np.unique(x//N)))


def _coverage(b, order):
    # Same best-one-dimensional comparison for all seven selected sets.
    residual = 1. - np.square(b[order]).max(0)
    residual[order] = 0.
    return float(residual[residual > TAU].sum())


def compute(a, grams, nn, fallback):
    assert a.shape == (N,) and a.dtype == np.float32 and 0 <= a.min() <= a.max() <= 2
    assert nn.shape == (N, 10) and nn.dtype == np.int64 and nn.min() >= 0
    assert np.all(np.diff(np.sort(nn, axis=1), axis=1) > 0)
    assert set(grams) == set(fallback) == set(SOURCES)
    hashes = {src: row_signature(g) for src, g in grams.items()}
    common = dict(maps_sha=row_signature(a), gram_sha=hashes["x"], full_nn=row_signature(nn),
                  first_nn=row_signature(nn[:, 0]), nearest_rows=len(np.unique(nn[:, 0])),
                  nearest_images=len(np.unique(nn[:, 0]//N)))
    parts = {}
    for arm, (src, mode, weight) in MODES.items():
        order, trace = core.select(a, grams[src], K, mode, weight=weight)
        meta, metrics = certificate(a, order, trace, mode, weight)
        metrics.update(_neighbors(nn, order))
        info = dict(common, direction_sha=hashes[src], fallback=fallback[src], source=src,
                    mode=mode, weight=weight, pivot=meta, metrics=metrics, steps=trace["steps"])
        parts[arm] = (order, trace, info)
    for src in SOURCES:
        b = correlation(grams[src])
        for order, _, info in parts.values():
            info["metrics"]["line_energy_"+src] = _coverage(b, order)
    for order, _, info in parts.values():
        info["trace_sha"] = digest(dict(order=order.tolist(), **info))
    return parts


def independent(a, grams, parts):
    """Smaller real passes only. Compare exact prefixes and independent terminal formulas."""
    report = {}
    for arm, (src, mode, weight) in MODES.items():
        order, trace, _ = parts[arm]
        oracle, cert = core.reference(a, grams[src], PREFIX, mode, weight=weight)
        assert np.array_equal(oracle, order[:PREFIX])
        for key in ("score", "novelty", "active"):
            assert np.array_equal(trace[key][:PREFIX], cert[key])
        gap = terminal(correlation(grams[src]), order, np.asarray(trace["final_novelty"]), mode, trace)
        report[arm] = dict(prefix=PREFIX, order_sha=row_signature(oracle), terminal_gap=gap)
    return report


def pick(f, arm, k=K):
    needs(arm)
    if k != K:
        raise ValueError("R73 budget")
    if not hasattr(f, "_r73"):
        a, grams, nn, fallback = geometry(f)
        f._r73 = (f.p, f.bank, f.p.query, a, grams, compute(a, grams, nn, fallback))
    p, bank, query, a, grams, parts = f._r73
    assert p is f.p and bank is f.bank and query is f.p.query
    order, _, info = parts[PRIMARY if arm == CHECK else arm]
    row = dict(info, action=arm, branch="single", x=None)
    if arm == CHECK:
        assert torch.equal(f.indices, lp.neighbors(f.query, f.normal, verify=True))
        row["oracle"] = independent(a, grams, parts)
    return order.copy(), row


def audit(root, frozen):
    from pivot_verify import audit as verify
    return verify(root, frozen)
