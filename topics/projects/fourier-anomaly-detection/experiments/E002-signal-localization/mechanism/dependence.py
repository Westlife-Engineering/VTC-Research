"""Normal cross-band dependence in a fixed R04 lattice. See DEPENDENCE.md."""

from __future__ import annotations

import torch

from signalops.relational import _register
from signalops.spectral import EPS, Spectral, _hann_bands, _window_grid, _zero_mean

WINDOW = 32
STEP = WINDOW // 2
SHRINK = 0.25
RIDGE = 1e-4
OPS = ("Full", "Equi", "Diag", "Total", "RGB")
FIELDS = ("hw", "rgb", "y", "bands", "total", "rgb_power")


def _spec(k, pos, op):
    controls = [f"K{k}dep{pos}{v}" for v in OPS[1:]] if op == "Full" else []
    if pos == "Align":
        controls.append(f"K{k}depSame{op}")
    return dict(
        k=k, controls=controls,
        setup=dict(
            version="dependence_v1", k=k, position=pos, method=op, precision="FP32",
            window_px=WINDOW, stride_px=STEP, grid="upper left, reflect bottom/right",
            power="ortho symmetric Hann, omit DC, normalize by sum of squared weights",
            radial_cuts=[1/32, 1/8, 1/4], total="post-Hann non-DC energy of Y",
            rgb="per-channel post-Hann non-DC energy", log_eps=EPS,
            registration="R02 per reference" if pos == "Align" else "none",
            fallback="same coordinates on failure or incomplete joint window",
            covariance="sample, isotropic trace shrinkage", shrinkage=SHRINK,
            ridge=RIDGE, pivot_floor=EPS, score="squared whitened distance",
            correlation={"Full": "pair-specific", "Equi": "mean of three pairs",
                         "Diag": "identity", "Total": "scalar", "RGB": "pair-specific"}[op],
            holdout="omit entire group before registration and all statistics",
        ),
    )


SPECS = {f"K{k}dep{pos}{op}": _spec(k, pos, op)
         for k in (4, 16) for pos in ("Same", "Align") for op in OPS}


def _check_image(image):
    rgb = image.rgb
    if rgb.ndim != 3 or rgb.shape[0] != 3 or rgb.dtype != torch.float32 or not rgb.numel():
        raise ValueError("expected nonempty FP32 CHW RGB")


def _powers(rgb, y, need):
    """Only requested fields. Total and RGB use a direct spatial non-DC reduction."""
    hann, weights = _hann_bands(WINDOW, rgb.device, rgb.dtype)
    norm = hann.square().sum()

    def patches(channel):
        return _zero_mean(_window_grid(channel, WINDOW)) * hann

    def ac(blocks):
        return _zero_mean(blocks).square_().sum((-2, -1)) / norm

    out = {}
    if "bands" in need or "total" in need:
        blocks = patches(y)
        if "bands" in need:
            spectrum = torch.fft.rfft2(blocks, norm="ortho")
            energy = spectrum.real.square().add_(spectrum.imag.square())
            out["bands"] = torch.einsum("hwij,bij->bhw", energy, weights)
            del energy, spectrum
        if "total" in need:
            out["total"] = ac(blocks)[None]
        del blocks
    if "rgb_power" in need:
        out["rgb_power"] = torch.stack([ac(patches(channel)) for channel in rgb])
    return out


@torch.no_grad()
def prepare(query: Spectral) -> tuple[torch.Tensor, ...]:
    """Cache one independent training group. No statistics across groups here."""
    _check_image(query)
    hw = torch.tensor(query.rgb.shape[-2:], device=query.rgb.device, dtype=torch.int64)
    fields = _powers(query.rgb, query.y, FIELDS[3:])
    return hw, query.rgb, query.y, *(fields[name] for name in FIELDS[3:])


def _window_range(start, end):
    """Indices of complete 32-pixel intervals within half-open [start,end)."""
    lo = (start + STEP - 1) // STEP
    return slice(lo, max(lo, (end - WINDOW) // STEP + 1))


def _source_span(indices, shift):
    return slice(indices.start * STEP - shift, (indices.stop-1) * STEP + WINDOW - shift)


def _bank(query, refs, need, align, diag):
    """One reference at a time. A partial window always keeps the cached unshifted value."""
    bank = {key: torch.stack([row[FIELDS.index(key)] for row in refs]) for key in need}
    if not align:
        return bank
    for i, row in enumerate(refs):
        rgb, y = row[1:3]
        result = _register(query.y, y)
        dx, dy = result["dx"], result["dy"]
        diag["registered"] += 1
        if result["failed"]:
            diag["reg_failed"] += 1
            diag["reg_" + result["reason"]] += 1
            continue
        if not (dx or dy):
            continue
        diag["shifted"] += 1
        diag["abs_dx_sum"] += abs(dx)
        diag["abs_dy_sum"] += abs(dy)
        x0, y0, x1, y1 = result["overlap_xyxy"]
        ix, iy = _window_range(x0, x1), _window_range(y0, y1)
        count = (ix.stop - ix.start) * (iy.stop - iy.start)
        diag["aligned_pairs"] += count
        diag["edge_fallback_pairs"] += diag["windows"] - count
        if not count:
            continue
        sx, sy = _source_span(ix, dx), _source_span(iy, dy)
        moved = _powers(rgb[:, sy, sx], y[sy, sx], need)
        for key, value in moved.items():
            bank[key][i, :, iy, ix] = value
    return bank


def _standardize(q, bank, correlations):
    """Inputs are powers, with leading channel (bank: sample, channel) axes."""
    ref = (bank + EPS).log()
    # Center relative to one reference first so equal FP32 values cancel exactly.
    offsets = ref - ref[0]
    center = offsets.mean(0)
    residual = ((q + EPS).log() - ref[0]) - center
    diff = offsets - center
    df = len(bank) - 1
    variance = diff.square().sum(0) / df
    trace = variance.sum(0)
    if q.size(0) == 1:
        scale = (variance + RIDGE).sqrt()
    else:
        scale = ((1-SHRINK) * variance + ((SHRINK/3) * trace + RIDGE)).sqrt()
    z = residual / scale
    corr = None
    if correlations:
        corr = tuple(
            ((diff[:, a] * diff[:, b]).sum(0) / df) * (1-SHRINK) / (scale[a] * scale[b])
            for a, b in ((0, 1), (0, 2), (1, 2))
        )
    return z, corr, trace


def _quadratic(z, corr):
    """Solve a unit-diagonal 3x3 correlation by Cholesky. Return raw Schur pivots."""
    a, b, c = corr
    p = 1 - a.square()
    l11 = p.clamp_min(EPS).sqrt()
    l21 = (c - a*b) / l11
    t = 1 - b.square() - l21.square()
    u = z[0]
    v = (z[1] - a*u) / l11
    w = ((z[2] - b*u) - l21*v) / t.clamp_min(EPS).sqrt()
    return u.square() + v.square() + w.square(), p, t


def _loss(q, p, t):
    return 0.5 * (q + p.clamp_min(EPS).log() + t.clamp_min(EPS).log())


def _band_scores(q, bank, ops, diag, audit):
    out = {}
    z, r, trace = _standardize(q, bank, audit or bool(ops & {"Full", "Equi"}))
    if audit or "Diag" in ops:
        out["Diag"] = z[0].square() + z[1].square() + z[2].square()
    if audit or "Full" in ops:
        out["Full"], p, t = _quadratic(z, r)
    if audit or "Equi" in ops:
        rho = r[0] + ((r[1] - r[0]) + (r[2] - r[0])) / 3
        out["Equi"], ep, et = _quadratic(z, (rho, rho, rho))
    if audit:
        full = _loss(out["Full"], p, t)
        equi = _loss(out["Equi"], ep, et)
        independent = 0.5 * out["Diag"]
        pivots = torch.stack((p, t, ep, et))
        spread = torch.stack([v - rho for v in r]).square().mean(0).sqrt()
        averages = dict(
            nll_full=full.mean(), nll_equi=equi.mean(), nll_diag=independent.mean(),
            nll_full_minus_equi=(full - equi).mean(), nll_full_minus_diag=(full - independent).mean(),
            corr_spread_mean=spread.mean(), corr_spread_max=spread.max(),
            rho_mean=rho.mean(), min_pivot=pivots.min(),
        )
        counts = dict(
            pivot_clamps=(pivots < EPS).sum(),
            unequal_windows=(spread > EPS).sum(),
            low_query_windows=(q.sum(0) <= EPS).sum(),
            low_reference_pairs=(bank.sum(1) <= EPS).sum(),
            degenerate_windows=(trace == 0).sum(), ridge_dominated_windows=(trace <= 3*RIDGE).sum(),
        )
        diag.update(zip(averages, torch.stack(list(averages.values())).tolist()))
        diag.update(zip(counts, torch.stack(list(counts.values())).tolist()))
    return out


@torch.no_grad()
def compute(names: list[str], query: Spectral, refs: list[tuple[torch.Tensor, ...]], *, audit=True):
    """A single K and position. Pass K-1 prepared groups for the normal holdout."""
    if not names or len(names) != len(set(names)) or any(n not in SPECS for n in names):
        raise ValueError("expected distinct known dependence names")
    setup = SPECS[names[0]]["setup"]
    k, pos = setup["k"], setup["position"]
    if (len(refs) not in (k, k-1) or
            any(SPECS[n]["k"] != k or SPECS[n]["setup"]["position"] != pos for n in names)):
        raise ValueError("expected one position, one K and K or K-1 references")
    _check_image(query)
    shape = query.rgb.shape[-2:]
    ny, nx = (max(1, (size + STEP - 1) // STEP - 1) for size in shape)
    shapes = ((2,), (3, *shape), tuple(shape), (3, ny, nx), (1, ny, nx), (3, ny, nx))
    for row in refs:
        if len(row) != len(FIELDS) or any(
                t.device != query.rgb.device or t.dtype != (torch.int64 if i == 0 else torch.float32)
                or t.shape != shapes[i] for i, t in enumerate(row)):
            raise ValueError("prepared reference shape, device or precision mismatch")
    if audit and any(tuple(hw) != shape for hw in torch.stack([row[0] for row in refs]).tolist()):
        raise ValueError("prepared reference dimensions mismatch")
    by_name = {n: SPECS[n]["setup"]["method"] for n in names}
    ops = set(by_name.values())
    need = []
    if audit or ops & {"Full", "Equi", "Diag"}:
        need.append("bands")
    if "Total" in ops:
        need.append("total")
    if "RGB" in ops:
        need.append("rgb_power")
    diag = dict(
        nominal_k=k, references=len(refs), position=pos, windows=ny*nx, registered=0,
        shifted=0, reg_failed=0, reg_degenerate=0, reg_peak_ratio=0, reg_shift_limit=0,
        abs_dx_sum=0, abs_dy_sum=0, aligned_pairs=0, edge_fallback_pairs=0,
    )
    y = query.y if "total" in need or "bands" in need or pos == "Align" else None
    features = _powers(query.rgb, y, need)
    bank = _bank(query, refs, need, pos == "Align", diag)
    scores = {}
    if "bands" in need:
        scores.update(_band_scores(features["bands"], bank["bands"], ops, diag, audit))
    if "total" in need:
        z, _, _ = _standardize(features["total"], bank["total"], False)
        scores["Total"] = z[0].square()
    if "rgb_power" in need:
        z, r, _ = _standardize(features["rgb_power"], bank["rgb_power"], True)
        scores["RGB"], p, t = _quadratic(z, r)
        if audit:
            diag["rgb_min_pivot"] = float(torch.minimum(p, t).min())
            diag["rgb_pivot_clamps"] = int((p < EPS).sum() + (t < EPS).sum())
    maps = {name: query.fill(scores[method], WINDOW).contiguous() for name, method in by_name.items()}
    return maps, diag
