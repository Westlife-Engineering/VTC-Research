"""E002 §2.6 exploratory spatial structures. See STRUCTURES.md for the frozen tests."""

from functools import lru_cache
import math

import numpy as np
from scipy import __version__ as SCIPY_VERSION, ndimage
import torch
import torch.nn.functional as F

from signalops import relational as rel
from signalops.spectral import EPS, Spectral, _frequency, _window_grid, _zero_mean


_BLOCK = 128
_BINS = 8
_LENGTHS = (17, 33)
_PER_THOUSAND = (5, 20, 50)
_VERSION = "structures_v2"


def _spec(name, control, *aux, **params):
    setup = dict(
        version=_VERSION, torch=str(torch.__version__), precision="FP32", eps=EPS,
        init="no fitted state", stop="finite fixed search", **params,
    )
    return dict(controls=[control], outputs=[name, *aux], setup=setup)


SPECS = {
    "Notch": _spec(
        "Notch", "Q20", "Notch_base", solver="toroidal peak-pair rejection",
        fft="Q08", min_frequency=1/32, peak_side=5,
        ring_side=13, min_ring_ratio=16, min_power_fraction=0.0005, peak_pairs=12,
        sigma_bins=1.25, radius_bins=4, fallback="Notch_base",
    ),
    "Lattice": _spec(
        "Lattice", "Q20", "Lattice_bright", "Lattice_dark",
        solver="two noncollinear peaks and median prediction", lags="Q20",
        min_peak=0.35, min_margin=0.002, near_best=0.03, min_angle_sine=0.5,
        min_quadrant_cosine=0.25, min_quadrants=3, neighbors=8, fallback="Q20",
    ),
    "BlockPC": _spec(
        "BlockPC", "R02", solver="windowed integer phase correlation",
        window=_BLOCK, step=_BLOCK // 2, phase="R02",
        min_ratio=1.2, exclude_side=11, max_shift_fraction=0.05, fallback="zero_shift",
    ),
    "Graph": _spec(
        "Graph", "Q19", solver="one row-normalized Gaussian walk",
        descriptors="Q19", anchors=512, degree=5,
        exclude_side=3, sigma=0.1, steps=1, directed=True,
    ),
    "LineNFA": _spec(
        "LineNFA", "Q23", solver="exact binomial upper tail",
        directions=_BINS, lengths=list(_LENGTHS), min_grad=1/255,
        null="iid_uniform_axial", correction="all_valid_segments", p=1/_BINS,
    ),
    "RegionNFA": _spec(
        "RegionNFA", "Q23", solver="component rank-tail bound",
        scipy=SCIPY_VERSION, numpy=np.__version__, input="Q04", per_thousand=list(_PER_THOUSAND), connectivity=4,
        null="exchangeable_ranks", correction="all_roots_DFS_walks_and_thresholds",
        size_weight="1/(k*(k+1))", cpu_component_labeler="scipy.ndimage.label",
    ),
}


def _circular_mean(power: torch.Tensor, side: int) -> torch.Tensor:
    r = side // 2
    p = F.pad(power[None, None], (r, r, r, r), mode="circular")
    return F.avg_pool2d(F.avg_pool2d(p, (1, side), 1), (side, 1), 1)[0, 0]


def _notch_gain(h, w, centers, mask):
    # Keep only unique write addresses, including at the Nyquist axes. Distances
    # use integer toroidal coordinates. Evaluate the actual gains in FP32.
    nearest = {}
    for y, x in centers:
        for sign in (-1, 1):
            for dy in range(-4, 5):
                for dx in range(-4, 5):
                    r2 = dy * dy + dx * dx
                    iy, ix = (sign*y + dy) % h, (sign*x + dx) % w
                    if r2 <= 16 and ix <= w // 2:
                        key = iy * (w // 2 + 1) + ix
                        nearest[key] = min(nearest.get(key, 17), r2)
    gain = mask.float()
    idx = torch.tensor(list(nearest), dtype=torch.long, device=gain.device)
    distances = gain.new_tensor(list(nearest.values()))
    gain.view(-1)[idx] *= 1 - torch.exp(-distances / (2 * 1.25**2))
    return gain


def _notch(q):
    h, w = q._fft_shape
    spectrum = q._spectrum
    _, _, r2 = _frequency(h, w, spectrum.device, q.y.dtype)
    band = r2 >= (1/32)**2
    power = spectrum.abs().square()
    opposite = (-torch.arange(h, device=power.device)).remainder_(h)
    full = torch.cat((power, power[opposite, 1:(w + 1)//2].flip(-1)), dim=1)
    peaks = F.max_pool2d(F.pad(full[None, None], (2,)*4, mode="circular"), 5, 1)[0, 0]
    ring = (_circular_mean(full, 13) * 169 - _circular_mean(full, 5) * 25).clamp_min_(0) / 144
    # On each self-conjugate column keep only one member of each pair.
    canonical = band.clone()
    canonical[h//2 + 1:, 0] = False
    if w % 2 == 0:
        canonical[h//2 + 1:, -1] = False
    ratio = power / ring[:, :power.shape[1]].clamp_min(EPS)
    weights = power.new_full((w // 2 + 1,), 2)
    weights[0] = 1
    if w % 2 == 0:
        weights[-1] = 1
    total = (power * weights * band).sum()
    valid = canonical & (power == peaks[:, :power.shape[1]]) & (ratio >= 16)
    candidates = (valid & (power >= total * 0.0005)).nonzero()
    order = power[candidates[:, 0], candidates[:, 1]].argsort(descending=True, stable=True)
    indices = candidates[order[:12]]
    centers = indices.tolist()
    base = q._restore(spectrum * band).abs()
    removed = 0.0
    if centers:
        gain = _notch_gain(h, w, centers, band)
        result = q._restore(spectrum * gain).abs()
        removed = float((1 - (power * weights * gain.square()).sum()/total).clamp(0, 1))
    else:
        result = base.clone()
    diag = dict(
        failed=not centers, reason=None if centers else "no_prominent_peak",
        fallback=None if centers else "Notch_base", tests=int(canonical.sum()),
        candidates=len(candidates), fft_hw=[h, w], peaks_yx=centers,
        peak_ring_ratios=ratio[indices[:, 0], indices[:, 1]].tolist(),
        removed_band_fraction=removed,
    )
    return {"Notch": result, "Notch_base": base}, diag


def _lag_peaks(y):
    """Q20 linear overlap cosines with a one-lag halo for peak prominence."""
    h, w = y.shape
    limit = min(h, w)//4 + 1
    x = _zero_mean(y)
    shape = (rel._fft_size(h + limit), rel._fft_size(w + limit))
    fft = torch.fft.rfft2(x, s=shape)
    corr = torch.fft.irfft2(fft.abs().square(), s=shape)
    lag = torch.arange(-limit, limit + 1, device=y.device)
    dy, dx = torch.meshgrid(lag, lag, indexing="ij")
    y0, x0 = (-dy).clamp_min(0), (-dx).clamp_min(0)
    y1, x1 = h - dy.clamp_min(0), w - dx.clamp_min(0)
    integral = F.pad(x.square().cumsum(0).cumsum(1), (1, 0, 1, 0))
    u = rel._rectangles(integral, y0, x0, y1, x1).clamp_min_(0)
    v = rel._rectangles(integral, y0+dy, x0+dx, y1+dy, x1+dx).clamp_min_(0)
    energy = u.sqrt_() * v.sqrt_()
    cos = (corr[dy, dx] / torch.where(energy > 0, energy, 1)).masked_fill_(energy == 0, 0).clamp_(-1, 1)
    r2 = dx.square() + dy.square()
    searched = (r2 >= 16) & (16*r2 <= min(h, w)**2) & ((dy < 0) | ((dy == 0) & (dx < 0)))
    sharp = (cos >= 0.35) & searched
    for axis in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for sign in (-1, 1):
            sharp &= cos >= cos.roll((sign*axis[0], sign*axis[1]), (0, 1)) + 0.002
    return dx[sharp], dy[sharp], cos[sharp], int(searched.sum())


def _pick_basis(y):
    if min(y.shape) < 16:
        return [], dict(tests=0, peaks=0, reason="no_valid_lag")
    dx, dy, strength, searched = _lag_peaks(y)
    stats = dict(tests=searched, peaks=len(dx), reason=None)
    if not len(dx):
        return [], {**stats, "reason": "no_sharp_peak"}
    r2 = dx.square() + dy.square()

    def best(keep):
        near = keep & (strength >= strength.masked_fill(~keep, -1).max() - 0.03)
        return r2.masked_fill(~near, torch.iinfo(r2.dtype).max).argmin()

    first = best(torch.ones_like(strength, dtype=torch.bool))
    cross = (dx * dy[first] - dy * dx[first]).abs()
    # Integer comparison is exact even on large rectangles.
    allowed = 4 * cross.square() >= r2 * r2[first]
    if not bool(allowed.any()):
        stats.update(reason="no_second_axis", first_xy=[int(dx[first]), int(dy[first])])
        return [], stats
    indices = torch.stack((first, best(allowed)))
    return torch.stack((dx[indices], dy[indices]), dim=1).tolist(), {
        **stats, "cosines": strength[indices].tolist()
    }


def _quadrants(y, dx, dy):
    qy, qx, ry, rx = rel._slices(*y.shape, dx, dy)
    a, b = y[qy, qx], y[ry, rx]
    h, w = a.shape
    scores = []
    for iy in (slice(0, h//2), slice(h//2, h)):
        for ix in (slice(0, w//2), slice(w//2, w)):
            u, v = _zero_mean(a[iy, ix]), _zero_mean(b[iy, ix])
            scores.append(((u*v).sum() / (u.norm()*v.norm()).clamp_min(EPS)).clamp(-1, 1))
    return torch.stack(scores).tolist()


def _lattice_residual(y, vectors):
    """Signed deviation from the true median of all available translated pixels."""
    samples = y.new_full((2 * len(vectors), *y.shape), float("inf"))
    for i, (dx, dy) in enumerate(vectors):
        for j, s in enumerate((1, -1)):
            qy, qx, ry, rx = rel._slices(*y.shape, s*dx, s*dy)
            samples[2*i + j, qy, qx] = y[ry, rx]
    n = samples.isfinite().sum(dim=0, keepdim=True)
    values = samples.sort(dim=0).values
    lower = values.gather(0, (n - 1).clamp_min(0)//2)
    upper = values.gather(0, n//2)
    residual = (y - 0.5 * (lower + upper)).masked_fill_(n == 0, 0)
    return residual[0], n[0]


def _lattice(q):
    y = q.y
    basis, diag = _pick_basis(y)
    diag["basis_xy"] = basis
    if basis:
        local = [_quadrants(y, dx, dy) for dx, dy in basis]
        diag["quadrant_cosines"] = local
        if any(sum(s >= 0.25 for s in scores) < 3 for scores in local):
            diag["reason"] = "unstable_quadrants"
    failed = diag["reason"] is not None
    diag.update(failed=failed, stable=not failed, fallback="Q20" if failed else None)
    if failed:
        dx, dy, peak = rel._period(y)
        diag.update(fallback_xy=[dx, dy], fallback_peak=peak)
        vectors = [(dx, dy)] if dx or dy else []
    else:
        (ax, ay), (bx, by) = basis
        vectors = [*basis, (ax+bx, ay+by), (ax-bx, ay-by)]
    if vectors:
        delta, n = _lattice_residual(y, vectors)
        diag.update(min_support=int(n.min()), mean_support=float(n.float().mean()), no_support=int((n == 0).sum()))
    else:
        delta = torch.zeros_like(y)
        diag.update(min_support=0, mean_support=0.0, no_support=y.numel())
    return {"Lattice": delta.abs(), "Lattice_bright": delta.clamp_min(0),
            "Lattice_dark": (-delta).clamp_min(0)}, diag


def _phase_windows(q, r):
    side = _BLOCK
    axis = torch.hann_window(side, periodic=False, dtype=q.dtype, device=q.device)
    hann = axis[:, None] * axis[None, :]

    def transform(y):
        blocks = _zero_mean(_window_grid(y, side)) * hann
        return torch.fft.rfft2(blocks, norm="ortho")

    cross = transform(q) * transform(r).conj()
    amplitude = cross.abs()
    valid = amplitude > EPS
    cross.div_(amplitude.clamp_min_(EPS)).masked_fill_(~valid, 0)
    scores = torch.fft.irfft2(cross, s=(side, side), norm="ortho").flatten(2)
    peak, best = scores.max(dim=-1)
    y, x = best // side, best % side
    off = torch.arange(-5, 6, device=q.device)
    iy = (y[..., None] + off) % side
    ix = (x[..., None] + off) % side
    around = (side * iy.unsqueeze(-1) + ix.unsqueeze(-2)).flatten(2)
    scores.scatter_(2, around, 0)
    second = scores.amax(dim=-1).clamp_min_(0)
    dx = (x + side//2) % side - side//2
    dy = (y + side//2) % side - side//2
    flat = (peak <= EPS) | (valid.sum(dim=(-2, -1)) <= 1)
    weak = ~flat & (peak < 1.2 * second)
    far = ~(flat | weak) & ((dx.abs() > 0.05*side) | (dy.abs() > 0.05*side))
    rejected = flat | weak | far
    return dx.masked_fill(rejected, 0), dy.masked_fill(rejected, 0), rejected, {
        "degenerate": int(flat.sum()), "peak_ratio": int(weak.sum()), "shift_limit": int(far.sum())
    }


def _block_difference(q, r, dx, dy):
    """Back-map through each block's shift without wrapping exposed image edges."""
    h, w = q.shape[-2:]
    nh, nw = dx.shape
    side, step = _BLOCK, _BLOCK//2
    ph, pw = (nh+1)*step, (nw+1)*step
    offsets = torch.arange(side, device=q.device)
    ys = torch.arange(nh, device=q.device)[:, None, None]*step + offsets
    xs = torch.arange(nw, device=q.device)[:, None]*step + offsets
    sy, sx = ys - dy.unsqueeze(-1), xs - dx.unsqueeze(-1)
    valid_y, valid_x = (sy >= 0) & (sy < h), (sx >= 0) & (sx < w)
    exposed = ~(valid_y.unsqueeze(-1) & valid_x.unsqueeze(-2))
    exposed_count = int((exposed & (ys < h).unsqueeze(-1) & (xs < w).unsqueeze(-2)).sum())
    qidx = (w * ys.clamp_max(h - 1).unsqueeze(-1) + xs.clamp_max(w - 1).unsqueeze(-2))
    ridx = w * sy.unsqueeze(-1) + sx.unsqueeze(-2)
    ridx = torch.where(exposed, qidx, ridx)
    # Compute zero-shift fallback through the same RGB norm and reduction as R01.
    # A one-ulp change can split a tied hotspot set on near-constant inputs.
    direct = rel._rgb_distance(q,r)
    if not bool((dx.ne(0) | dy.ne(0)).any()):
        return direct, exposed_count
    dist = rel._rgb_distance(q.flatten(1)[:,qidx],r.flatten(1)[:,ridx])
    dist = torch.where(qidx==ridx, direct.flatten()[qidx], dist)
    columns = dist.reshape(nh*nw, side*side).T.contiguous()
    summed = F.fold(columns, (ph, pw), side, stride=step)[0]
    rows, cols = q.new_ones(ph), q.new_ones(pw)
    rows[step:-step] = 2
    cols[step:-step] = 2
    return (summed / (rows[:, None] * cols))[:h, :w], exposed_count


def _exposed_rects(h, w, dx, dy):
    """Return the exact union of image-edge fallback strips as half-open boxes."""
    groups = {}
    side, step = _BLOCK, _BLOCK//2
    for i, row in enumerate(torch.stack((dx, dy), dim=-1).tolist()):
        y0, y1 = i * step, min(i * step + side, h)
        for j, (sx, sy) in enumerate(row):
            x0, x1 = j * step, min(j * step + side, w)
            if x0 < sx:
                groups.setdefault(("x", x0, min(sx, x1)), []).append((y0, y1))
            if x1 > w + sx:
                groups.setdefault(("x", max(x0, w + sx), x1), []).append((y0, y1))
            if y0 < sy:
                groups.setdefault(("y", y0, min(sy, y1)), []).append((x0, x1))
            if y1 > h + sy:
                groups.setdefault(("y", max(y0, h + sy), y1), []).append((x0, x1))
    result = []
    for (axis, a, b), intervals in sorted(groups.items()):
        merged = []
        for lo, hi in sorted(intervals):
            if merged and merged[-1][1] >= lo:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        for lo, hi in merged:
            result.append([a, lo, b, hi] if axis == "x" else [lo, a, hi, b])
    return result


def _block_pc(q, ref):
    dx, dy, rejected, reasons = _phase_windows(q.y, ref.y)
    out, exposed = _block_difference(q.rgb, ref.rgb, dx, dy)
    accepted = ~rejected
    count = int(accepted.sum())
    mode = None
    modal_count = 0
    if count:
        codes = (dy[accepted] + 6)*13 + dx[accepted] + 6
        votes = torch.bincount(codes, minlength=169)
        winner = int(votes.argmax())
        mode = [winner % 13 - 6, winner // 13 - 6]
        modal_count = int(votes[winner])
    adjacent = consistent = 0
    for dim in (0, 1):
        a = accepted.transpose(0, dim)
        x, y = dx.transpose(0, dim), dy.transpose(0, dim)
        valid = a[1:] & a[:-1]
        same = (x[1:] == x[:-1]) & (y[1:] == y[:-1])
        adjacent += int(valid.sum())
        consistent += int((valid & same).sum())
    return {"BlockPC": out}, dict(
        tests=dx.numel(), grid_hw=list(dx.shape), accepted=count, rejected=reasons,
        failed=count == 0, reason="all_rejected" if not count else None,
        fallback_blocks=dx.numel()-count, exposed_block_pixels=exposed,
        exposed_xyxy=_exposed_rects(*q.y.shape, dx, dy), modal_xy=mode, modal_count=modal_count,
        adjacent_valid=adjacent, adjacent_equal=consistent,
    )


def _graph(q):
    grid = rel.block_descriptors(q)
    nh, nw, dim = grid.shape
    features = grid.reshape(-1, dim)
    n = len(features)
    m = min(512, n)
    indices = torch.arange(m, device=features.device) * (n-1) // max(m-1, 1)
    anchors = features[indices]
    values = features.new_empty(n)
    effective = features.new_empty(n)
    tests = torch.zeros((), device=features.device, dtype=torch.long)
    for start in range(0, n, 1024):
        block = features[start:start+1024]
        ids = torch.arange(start, start + len(block), device=features.device)[:, None]
        dy = (ids // nw - indices // nw).abs()
        dx = (ids % nw - indices % nw).abs()
        allowed = (dy > 1) | (dx > 1)
        tests += allowed.sum()
        distances = rel._all_distances(block, anchors).masked_fill_(~allowed, float("inf"))
        pos = distances.argsort(dim=1, stable=True)[:, :5]
        d2 = distances.gather(1, pos).square_()
        nearest = d2[:, :1]
        # Subtract the nearest squared distance before exponentiation. This
        # preserves the normalized weights even if every unscaled weight underflows.
        d2_min = torch.where(nearest.isfinite(), nearest, 0)
        weights = (-(d2 - d2_min) / (2 * 0.1**2)).exp_()
        weights.div_(weights.sum(dim=1, keepdim=True).clamp_min_(1))
        diff = block[:, None] - anchors[pos]
        values[start:start+len(block)] = (diff * weights[..., None]).sum(dim=1).norm(dim=1)
        p2 = weights.square().sum(dim=1)
        effective[start:start+len(block)] = torch.where(p2 > 0, p2.clamp_min(EPS).reciprocal(), 0)
    active = int((effective > 0).sum())
    return {"Graph": rel._tile(values.view(nh, nw), q.y.shape)}, dict(
        tests=int(tests), anchors=m, blocks=n, isolated=n-active,
        mean_effective_degree=float(effective.sum()) / max(active, 1),
        failed=active == 0, reason="no_nonlocal_neighbor" if not active else None,
    )


@lru_cache(maxsize=64)
def _segments(h, w):
    """Only full, distinct pixel trials with unreflected 3x3 Sobel supports."""
    result = []
    for d in range(_BINS):
        theta = math.pi*d/_BINS
        for length in _LENGTHS:
            offsets = sorted({
                (round(t * math.sin(theta)), round(t * math.cos(theta)))
                for t in range(-(length//2), length//2+1)
            })
            my = 1 + max(abs(dy) for dy, _ in offsets)
            mx = 1 + max(abs(dx) for _, dx in offsets)
            if 2*my < h and 2*mx < w:
                result.append((d, length, offsets, my, mx))
    return result


@lru_cache(maxsize=512)
def _line_lookup(n, tests):
    # Exact integer arithmetic for the Bin(n,1/8) tail numerator avoids
    # subtraction from one. No image data are involved in this lookup.
    den = _BINS**n
    numerator = 0
    scores = [0.0] * (n+1)
    for k in range(n, -1, -1):
        numerator += math.comb(n, k) * (_BINS - 1)**(n-k)
        scores[k] = max(0.0, -math.log10(tests * numerator / den))
    return scores


def _line_nfa(q):
    h, w = q.y.shape
    segments = _segments(h, w)
    n_tests = sum((h-2*my)*(w-2*mx) for _, _, _, my, mx in segments)
    gx, gy = q.sobel()
    tangent = (torch.atan2(gy, gx) * (_BINS/math.pi) + 0.5).floor_().to(torch.int16)
    tangent = (tangent + _BINS//2).remainder_(_BINS).masked_fill_(torch.hypot(gx, gy) <= 1/255, -1)
    score = torch.zeros_like(q.y)
    positive = torch.zeros((), dtype=torch.long, device=q.y.device)
    tested = {str(length): 0 for length in _LENGTHS}
    for d, length, offsets, my, mx in segments:
        matched = tangent == d
        count = torch.zeros((h - 2*my, w - 2*mx), dtype=torch.uint8, device=q.y.device)
        for dy, dx in offsets:
            count.add_(matched[my+dy:h-my+dy, mx+dx:w-mx+dx])
        values = score.new_tensor(_line_lookup(len(offsets), n_tests))[count.long()]
        tested[str(length)] += count.numel()
        positive += (values > 0).sum()
        center = score[my:h-my, mx:w-mx]
        torch.maximum(center, values, out=center)
    return {"LineNFA": score}, dict(
        tests=n_tests, tests_by_length=tested, significant_segments=int(positive),
        null="iid_uniform_axial", failed=n_tests == 0, reason=None if n_tests else "too_small",
    )


def _region_scores(sizes, n, active):
    """Per-component log score with separate search budgets for all sizes."""
    if not active:
        return np.zeros(sizes.shape, dtype=np.float32)
    k = sizes.astype(np.float32)
    p = np.float32(active / n)
    log_nfa = (
        np.log10(np.float32(len(_PER_THOUSAND) * n))
        + (k - 1) * np.log10(np.float32(16))
        + np.log10(k) + np.log10(k + 1)
        + k * np.log10(p)
    )
    return np.maximum(-log_nfa, np.float32(0))


def _region_nfa(q):
    residual = q.q04().detach().cpu().contiguous().numpy()
    n = residual.size
    # One partition chooses all cutoffs. Strict inequalities prevent ties
    # from adding an arbitrary spatial tie-break or exceeding the budget.
    ranks = [n - n*m//1000 - 1 for m in _PER_THOUSAND]
    cutoffs = np.partition(residual.ravel(), ranks)[ranks]
    result = np.zeros_like(residual)
    levels = []
    for fraction, cutoff in zip(_PER_THOUSAND, cutoffs):
        threshold = max(float(cutoff), EPS)
        labels, count = ndimage.label(residual > threshold)
        sizes = np.bincount(labels.ravel(), minlength=count+1)[1:]
        active = int(sizes.sum())
        values = _region_scores(sizes, n, active)
        lookup = np.zeros(count+1, dtype=np.float32)
        lookup[1:] = values
        np.maximum(result, lookup[labels], out=result)
        levels.append(dict(
            per_thousand=fraction, threshold=threshold, active=active, components=int(count),
            largest=int(sizes.max(initial=0)), significant=int(np.count_nonzero(values)),
        ))
    return {"RegionNFA": torch.from_numpy(result).to(q.y.device)}, dict(
        tests=sum(level["components"] for level in levels), levels=levels,
        null="exchangeable_ranks", root_threshold_trials=n*len(levels),
        log10_shape_tests_upper=math.log10(n*len(levels)/15) + n*math.log10(16),
        failed=False, reason=None,
    )


_QUERY = {
    "Notch": _notch, "Lattice": _lattice, "Graph": _graph,
    "LineNFA": _line_nfa, "RegionNFA": _region_nfa,
}


@torch.no_grad()
def compute(name: str, query: Spectral, ref: Spectral | None = None) -> tuple[dict, dict]:
    """Compute one isolated expansion arm on the supplied effective FP32 image."""
    if name not in SPECS:
        raise KeyError(name)
    if query.rgb.dtype != torch.float32:
        raise ValueError("Expected FP32 RGB query")
    if name == "BlockPC":
        if (ref is None or ref.rgb.shape != query.rgb.shape or ref.rgb.device != query.rgb.device
                or ref.rgb.dtype != query.rgb.dtype):
            raise ValueError("BlockPC needs one FP32 reference mapped to the query size and device")
        maps, diagnostics = _block_pc(query, ref)
    else:
        if ref is not None:
            raise ValueError(f"{name} is query-only")
        maps, diagnostics = _QUERY[name](query)
    return {key: value.contiguous() for key, value in maps.items()}, diagnostics
