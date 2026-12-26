"""Conditional crossings of local power tails. See CROSSING.md. No IDs, labels or I/O."""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256

import numpy as np
from scipy.spatial import cKDTree
import torch

from signalops.spectral import EPS, Spectral, _dct_matrix, _window_grid, _zero_mean


WINDOW, STEP, K, SEED = 16, 8, 16, 42
CHUNK = 2048
FIELDS = ("hw", "stats", "tail", "scramble")
SCALARS = ("T", "D", "H", "Laplacian")
CURVES = ("Cross", "Raw", "Uncentered", "Scramble")
OPS = CURVES + SCALARS
PACKS = {"K16x"+ops[0]: ["K16x"+op for op in ops] for ops in (CURVES, SCALARS)}

# Analytic constants are rounded to FP32 once, including degenerate eigenvalues.
_AXIS = np.arange(WINDOW)
_FIRST = 4*np.sin(np.pi*_AXIS/(2*WINDOW))**2
_LAM = (_FIRST[:, None] + _FIRST[None, :]).astype(np.float32)
_HIGH = _AXIS[:, None] + _AXIS[None, :] >= STEP
_PERM = np.random.Generator(np.random.PCG64(SEED)).permutation(WINDOW**2-1)
_PERM_SHA = sha256(_PERM.astype("<u2").tobytes()).hexdigest()
_LEVELS = np.unique(_LAM.ravel()[1:])[::-1].copy()
_WIDTHS = _LEVELS - np.r_[_LEVELS[1:], np.float32(0)]
STEPS = len(_LEVELS)
for _array in (_AXIS, _FIRST, _LAM, _HIGH, _PERM, _LEVELS, _WIDTHS):
    _array.setflags(write=False)


def _spec(op):
    return dict(
        k=K, controls=["K16x"+key for key in OPS[1:]] if op == "Cross" else [],
        setup=dict(
            method=op, version="crossing_v1", position="GlobalTD", k=K,
            precision="FP32 signals, FP64 host log-TD search, TF32 off",
            window_px=WINDOW, stride_px=STEP, grid="upper left, reflect bottom/right",
            power="Q09 orthogonal DCT-II of centered luminance, omit DC",
            lambda_grid="4 sin²(pi*u/32) + 4 sin²(pi*v/32)", steps=STEPS,
            search="exact per-reference cKDTree over all log(T+eps),log(D+eps) points",
            log_eps=EPS, tie="minimum squared distance then row-major index",
            holdout="omit one whole training group before matching",
            score="positive part of mean query distance minus mean distinct normal pair distance",
            centered=op != "Uncentered", chunk_windows=CHUNK,
            pair={"Cross": "twice the smaller signed area", "Uncentered": "same as Cross",
                  "Raw": "integrated absolute difference",
                  "Scramble": "Cross on permuted non-DC eigenvalues",
                  "T": "absolute AC energy difference", "D": "absolute gradient energy difference",
                  "H": "absolute high-band (u+v>=8) energy difference",
                  "Laplacian": "absolute finite-grid Laplacian energy difference"}[op],
            scramble=dict(seed=SEED, generator="PCG64", index_u16le_sha256=_PERM_SHA)
            if op == "Scramble" else None,
        ),
    )


SPECS = {"K16x"+op: _spec(op) for op in OPS}


@lru_cache(maxsize=8)
def _constants(device):
    """Return one index per AC and one terminal index per equal-eigenvalue group."""
    def tensor(a):
        return torch.tensor(a, device=device)

    def grouping(weights):
        order = np.argsort(-weights, kind="stable")
        ends = np.r_[np.flatnonzero(np.diff(weights[order])), len(order)-1]
        if not np.array_equal(weights[order[ends]], _LEVELS):
            raise ArithmeticError("incomplete spectral support")
        return tensor(order + 1), tensor(ends)

    ac = _LAM.ravel()[1:]
    return tensor(_LAM), tensor(_HIGH), tensor(_WIDTHS), grouping(ac), grouping(ac[_PERM])


def _check_image(query):
    x = query.rgb
    if x.ndim != 3 or x.shape[0] != 3 or not x.numel() or x.dtype != torch.float32:
        raise ValueError("expected a nonempty FP32 CHW RGB image")
    if x.is_cuda and (torch.backends.cuda.matmul.allow_tf32 or torch.is_autocast_enabled()):
        raise ValueError("crossing requires FP32 matmul with TF32 and autocast disabled")


def _tail(energy, grouping):
    # Sum high to low. Subtracting the low-frequency prefix from T would erase small tails.
    order, ends = grouping
    ordered = energy.flatten(1).index_select(1, order)
    return ordered.cumsum(1).index_select(1, ends)


def _features(query, ops):
    """Full-window scalar energies are identical for all packs and isolated queries."""
    y = query.y
    lam, high, _, true, shuffled = _constants(y.device)
    transform = _dct_matrix(WINDOW, y.device, y.dtype)
    blocks = _zero_mean(_window_grid(y, WINDOW))
    energy = (transform @ blocks @ transform.T).square_()
    energy[..., 0, 0] = 0
    energy = energy.view(-1, WINDOW, WINDOW)
    stats = torch.stack((energy.sum((1, 2)), (energy * lam).sum((1, 2)),
                         (energy * high).sum((1, 2)), (energy * lam.square()).sum((1, 2))), 1)
    tail = _tail(energy, true) if ops.intersection(CURVES[:3]) else None
    scramble = _tail(energy, shuffled) if "Scramble" in ops else None
    return stats, tail, scramble


@torch.no_grad()
def prepare(q: Spectral) -> tuple[torch.Tensor, ...]:
    """Cache one training group. No matching, host trees or fitted statistics are retained."""
    _check_image(q)
    hw = torch.tensor(q.rgb.shape[-2:], device=q.rgb.device, dtype=torch.int64)
    return hw, *_features(q, set(OPS))


def _unique(points):
    """Stable lexicographic compression, retaining multiplicity and the first raster index."""
    order = np.lexsort((points[:, 1], points[:, 0]))
    ordered = points[order]
    new = np.r_[True, np.any(ordered[1:] != ordered[:-1], axis=1)]
    boundaries = np.r_[np.flatnonzero(new), len(order)]
    return ordered[new], order[new], np.diff(boundaries), order, new


def _nearest(query, reference):
    """Exact 2-D search over FP64 coordinates. Break equal squared distances by raster index."""
    points, first, count, _, _ = _unique(reference)
    if len(points) == 1:
        nearest = np.zeros(len(query), np.int64)
        ambiguous = np.zeros(len(query), bool)
    else:
        tree = cKDTree(points)
        distances, candidates = tree.query(query, k=2, eps=0., p=2, workers=1)
        nearest = candidates[:, 0].copy()
        # Expand the candidate set only. The final comparison has no tolerance.
        guard = 16*np.finfo(np.float64).eps
        possible = np.flatnonzero(distances[:, 1] <= distances[:, 0] * (1+guard))
        ambiguous = np.zeros(len(query), bool)
        if possible.size:
            radii = np.nextafter(distances[possible, 1] * (1+guard), np.inf)
            groups = tree.query_ball_point(query[possible], radii, eps=0., p=2, workers=1)
            for i, group in zip(possible, groups):
                loc = np.asarray(group, dtype=np.int64)
                dx, dy = (points[loc] - query[i]).T
                squared = dx*dx + dy*dy
                best = loc[squared == squared.min()]
                nearest[i] = best[first[best].argmin()]
                ambiguous[i] = len(best) > 1
    dx, dy = (points[nearest] - query).T
    return first[nearest], np.sqrt(dx*dx + dy*dy), ambiguous | (count[nearest] > 1)


def _match(stats, refs, *, audit):
    """Match each training group independently. Host-only search costs are inside compute."""
    bank = torch.stack([stats[:, :2], *[r[1][:, :2] for r in refs]]).cpu().numpy()
    if not np.isfinite(bank).all() or (bank < 0).any():
        raise ValueError("invalid T,D energies")
    coordinates = np.log(bank.astype(np.float64) + EPS)
    unique, _, _, order, new = _unique(coordinates[0])
    inverse = np.empty(len(order), np.int64)
    inverse[order] = np.cumsum(new) - 1
    k, n = len(refs), len(stats)
    indices = np.empty((k, n), np.int64)
    diag = dict(nominal_k=K, references=k, windows=n, matches=k*n, position="GlobalTD")
    if audit:
        lower = np.full_like(bank[0], np.inf)
        upper = np.full_like(bank[0], -np.inf)
        distances = np.zeros(n, np.float64)
        exact = tied = distinct = low = 0
    for i, reference in enumerate(coordinates[1:]):
        chosen, distance, ambiguous = _nearest(unique, reference)
        indices[i] = chosen[inverse]
        if audit:
            selected = bank[i+1, indices[i]]
            lower = np.minimum(lower, selected)
            upper = np.maximum(upper, selected)
            distances += distance[inverse]
            exact += int(np.count_nonzero(distance[inverse] == 0))
            tied += int(np.count_nonzero(ambiguous[inverse]))
            distinct += int(np.count_nonzero(np.bincount(chosen)))
            low += int(np.count_nonzero(selected[:, 0] <= EPS))
    support = None
    if audit:
        distances /= k
        bracketed = np.all((bank[0] >= lower) & (bank[0] <= upper), axis=1)
        support = distances, bracketed
        diag.update(exact_matches=exact, tied_matches=tied, distinct_matches=distinct,
                    zero_query_windows=int(np.count_nonzero(bank[0, :, 0] == 0)),
                    low_query_windows=int(np.count_nonzero(bank[0, :, 0] <= EPS)),
                    low_reference_pairs=low, bracketed_windows=int(bracketed.sum()),
                    match_mean=float(distances.mean()), match_median=float(np.median(distances)),
                    match_p95=float(np.quantile(distances, .95)), match_max=float(distances.max()))
    return torch.as_tensor(indices, device=stats.device), diag, support


def _areas(delta, widths):
    """Consume a difference buffer. Direct positive and negative areas avoid L1 - |D| cancellation."""
    delta.mul_(widths)
    positive = delta.clamp_min(0).sum(-1)
    negative = delta.neg_().clamp_min_(0).sum(-1)
    return positive, negative


def _curve_means(delta, widths, ops):
    p, n = _areas(delta, widths)
    means = {}
    if ops.difference({"Raw"}):
        cross = (2 * torch.minimum(p, n)).mean(1)
        means.update({op: cross for op in ops if op != "Raw"})
    if "Raw" in ops:
        means["Raw"] = (p + n).mean(1)
    return means


def _components(features, refs, indices, section, ops, left, right, widths):
    """Produce the two means for each readout on a bounded batch of query windows."""
    def matched(field):
        return torch.stack([r[field].index_select(0, indices[i, section])
                            for i, r in enumerate(refs)], dim=1)

    def pair_delta(selected):
        # Every unordered pair of different training groups occurs exactly once.
        return selected.index_select(1, left).sub_(selected.index_select(1, right))

    result = {}
    for field, subset in ((2, set(CURVES[:3])), (3, {"Scramble"})):
        requested = ops & subset
        if not requested:
            continue
        bank = matched(field)
        query = features[field-1][section, None, :]
        q = _curve_means(query - bank, widths, requested)
        centered = requested - {"Uncentered"}
        baseline = _curve_means(pair_delta(bank), widths, centered) if centered else {}
        if "Uncentered" in requested:
            baseline["Uncentered"] = torch.zeros_like(q["Uncentered"])
        result.update({op: (q[op], baseline[op]) for op in requested})
        del bank
    if ops.intersection(SCALARS):
        stats = matched(1)
        for column, op in enumerate(SCALARS):
            if op in ops:
                scores = stats[:, :, column]
                query = features[0][section, column, None]
                qmean = (query - scores).abs_().mean(1)
                baseline = pair_delta(scores).abs_().mean(1)
                result[op] = qmean, baseline
    return result


def _top_fraction(score):
    """Normalized upper 1% mass of the pre-fill windows. Tied windows share one quota."""
    n = len(score)
    rank = n - (n + 99)//100
    cut = np.partition(score, rank)[rank]
    high, same = score > cut, score == cut
    above, tied = int(high.sum()), int(same.sum())
    units = np.zeros(n, np.int64)
    units[high] = 100*tied
    units[same] = n - 100*above
    if not tied or int(units.sum()) != n*tied:
        raise ArithmeticError("invalid window quota")
    return units / (n*tied)


def _diagnostics(q, baseline, z, distances, bracketed):
    """Host FP64 summaries of the actual FP32 reduction outputs, including signed score."""
    if not np.isfinite(z).all():
        raise ValueError("non-finite window score")
    top = _top_fraction(np.maximum(0, z))
    corr = None
    if np.ptp(z) > 0 and np.ptp(distances) > 0:
        a, b = z - z.mean(), distances - distances.mean()
        corr = float(np.clip((a @ b) / np.sqrt((a @ a)*(b @ b)), -1, 1))
    return dict(q_mean=float(q.mean()), null_mean=float(baseline.mean()), z_mean=float(z.mean()),
                z_abs_mean=float(np.abs(z).mean()), positive_windows=int((z > 0).sum()),
                top_match_mean=float(top @ distances), top_bracketed_fraction=float(np.clip(top @ bracketed, 0, 1)),
                z_match_corr=corr, top_z_mean=float(top @ z))


@torch.no_grad()
def compute(names: list[str], q: Spectral, model: list[tuple[torch.Tensor, ...]], *, audit=True):
    """Return FP32 response maps and, in quality mode, label-free per-image diagnostics."""
    if not 1 <= len(names) <= 5 or len(set(names)) != len(names) or any(m not in SPECS for m in names):
        raise ValueError("expected 1-5 distinct known crossing names")
    if len(model) not in (K, K-1):
        raise ValueError("expected 16 training groups or 15 in a training holdout")
    _check_image(q)
    shape = q.rgb.shape[-2:]
    ny, nx = (max(1, (length + STEP-1)//STEP - 1) for length in shape)
    n = ny * nx
    shapes = ((2,), (n, len(SCALARS)), (n, STEPS), (n, STEPS))
    for row in model:
        if len(row) != len(FIELDS) or any(
                t.shape != shapes[i] or t.device != q.rgb.device
                or t.dtype != (torch.float32 if i else torch.int64) for i, t in enumerate(row)):
            raise ValueError("reference shape, precision or device mismatch")
    if any(tuple(hw) != shape for hw in torch.stack([row[0] for row in model]).tolist()):
        raise ValueError("reference dimensions mismatch")
    requested = {name: SPECS[name]["setup"]["method"] for name in names}
    ops = set(requested.values())
    features = _features(q, ops)
    indices, diag, support = _match(features[0], model, audit=audit)
    i, j = torch.triu_indices(len(model), len(model), offset=1, device=q.rgb.device)
    widths = _constants(q.rgb.device)[2]
    signed = {op: q.rgb.new_empty(n) for op in requested.values()}
    if audit:
        terms = {op: q.rgb.new_empty((2, n)) for op in signed}
    for start in range(0, n, CHUNK):
        section = slice(start, start+CHUNK)
        parts = _components(features, model, indices, section, ops, i, j, widths)
        for op, (value, normal) in parts.items():
            signed[op][section] = value - normal
            if audit:
                terms[op][0, section] = value
                terms[op][1, section] = normal
    maps = {}
    for name, op in requested.items():
        z = signed[op]
        maps[name] = q.fill(z.view(ny, nx).clamp_min(0), WINDOW).contiguous()
        if audit:
            actual = torch.stack([*terms[op], z]).cpu().numpy().astype(np.float64)
            entry = _diagnostics(*actual, *support)
            diag.update({name+"_"+key: value for key, value in entry.items()})
    return maps, diag
