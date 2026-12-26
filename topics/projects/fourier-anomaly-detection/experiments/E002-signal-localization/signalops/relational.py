"""Contextual query-only and single-reference pixel operators for E002."""

from collections.abc import Callable
from functools import lru_cache
import math

import torch
import torch.nn.functional as F

from .spectral import Spectral, box_mean, fill, gauss, luminance, mirror_pad, power, sobel


EPS = 1e-6
BLOCK = 16
WAVELENGTHS = (4, 8, 16)
BASE = tuple(f"Q{index:02d}" for index in range(16, 24)) + tuple(
    f"R{index:02d}" for index in range(1, 9)
)
MECH = {
    "Q20": ["Q20_rot90"],
    "R04": ["R04_total", "R04_zero", "R04_total_zero"],
    "R05": ["R05_scale", "R05_zero", "R05_scale_zero"],
}
R04_CONFIGS = {32: "R04", 16: "R04_w16", 64: "R04_w64", 128: "R04_w128"}
R04_CONTROLS = ("_total", "_zero", "_total_zero")


def _band_ids(prefix: str) -> list[str]:
    return [
        f"{prefix}_b{band}_{polarity}"
        for band in (1, 2, 3)
        for polarity in ("inc", "dec")
    ]


AUX = {
    "Q20": ["Q20_neighbors", "Q20_rot90_neighbors"],
    "Q21": [f"Q21_r{radius}_{polarity}" for radius in (3, 9) for polarity in ("white", "black")],
    "Q22": ["Q22_bright", "Q22_dark"],
    "Q23": [f"Q23_l{length}_d{direction}" for length in (17, 33) for direction in range(8)],
    "R05": [f"R05_l{wave}_d{direction}" for wave in WAVELENGTHS for direction in range(6)],
    **{prefix: _band_ids(prefix) for prefix in R04_CONFIGS.values()},
}
PARAM = {
    "R04": [
        prefix + suffix
        for width, prefix in R04_CONFIGS.items()
        if width != 32
        for suffix in ("", *R04_CONTROLS)
    ]
}


def _center(x: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
    # Subtract an origin first so even non-dyadic constant input centers exactly.
    origin = x
    for dim in dims:
        origin = origin.narrow(dim, 0, 1)
    x = x - origin
    return x - x.mean(dims, keepdim=True)


def _ring(x: torch.Tensor, outer: int, inner: int) -> torch.Tensor:
    outside = box_mean(x, outer).mul_(outer * outer)
    inside = box_mean(x, inner).mul_(inner * inner)
    return outside.sub_(inside).div_(outer * outer - inner * inner)


def _cfar(x: torch.Tensor) -> torch.Tensor:
    mean = _ring(x, 25, 7)
    variance = _ring(x.square(), 25, 7) - mean.square()
    deviation = variance.clamp_min((1 / 255) ** 2).sqrt_()
    return ((x - mean) / deviation).clamp_min_(0)


def _rx(rgb: torch.Tensor) -> torch.Tensor:
    centered = rgb - rgb[:, :1, :1]
    r, g, b = centered.unbind()
    means = _ring(centered, 25, 7)
    mr, mg, mb = means.unbind()
    vr, vg, vb = (_ring(centered.square(), 25, 7) - means.square()).unbind()
    cg = _ring(r * g, 25, 7) - mr * mg
    cb = _ring(r * b, 25, 7) - mr * mb
    gb = _ring(g * b, 25, 7) - mg * mb

    # Cholesky solve for each symmetric 3x3 covariance, without materializing an
    # HxWx3x3 matrix. The pivot floor only guards FP32 cancellation.
    ridge = 0.0001
    l00 = (vr + ridge).clamp_min_(ridge).sqrt_()
    l10 = cg / l00
    l20 = cb / l00
    l11 = (vg + ridge - l10.square()).clamp_min_(ridge).sqrt_()
    l21 = (gb - l20 * l10) / l11
    l22 = (vb + ridge - l20.square() - l21.square()).clamp_min_(ridge).sqrt_()
    dr, dg, db = (centered - means).unbind()
    z0 = dr / l00
    z1 = (dg - l10 * z0) / l11
    z2 = (db - l20 * z0 - l21 * z1) / l22
    return z0.square() + z1.square() + z2.square()


def _pad_blocks(x: torch.Tensor) -> torch.Tensor:
    h, w = x.shape[-2:]
    return mirror_pad(x, 0, (-w) % BLOCK, 0, (-h) % BLOCK)


def _block_grid(x: torch.Tensor) -> torch.Tensor:
    return x.unfold(-2, BLOCK, BLOCK).unfold(-2, BLOCK, BLOCK)


def _tile(values: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    h, w = shape
    return values.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)[:h, :w]


def _low_rank(y: torch.Tensor) -> torch.Tensor:
    h, w = y.shape
    nh, nw = math.ceil(h / BLOCK), math.ceil(w / BLOCK)
    rows = _block_grid(_pad_blocks(y)).reshape(-1, BLOCK * BLOCK)
    if rows.shape[0] <= 5:
        return torch.zeros_like(y)
    centered = _center(rows, (0,))
    _, vectors = torch.linalg.eigh(centered.T @ centered)
    basis = vectors[:, -4:].contiguous()
    residual = (centered - (centered @ basis) @ basis.T).abs()
    return residual.reshape(nh, nw, BLOCK, BLOCK).permute(0, 2, 1, 3).reshape(
        nh * BLOCK, nw * BLOCK
    )[:h, :w]


def block_descriptors(image: Spectral) -> torch.Tensor:
    """Return NH x NW x 10 descriptors on the row-major 16x16 block lattice."""
    padded_rgb = _pad_blocks(image.rgb)
    rgb_blocks = _block_grid(padded_rgb)
    means = rgb_blocks.mean(dim=(-1, -2))
    deviations = rgb_blocks.std(dim=(-1, -2), correction=0)
    gx, gy = sobel(luminance(padded_rgb))
    angle = torch.atan2(gy, gx).remainder(math.pi)
    # Nearest direction, with bins centered on 0, 45, 90 and 135 degrees.
    direction = torch.floor(angle * (4 / math.pi) + 0.5).to(torch.int64).remainder_(4)
    energy = gx.square() + gy.square()
    bands = torch.stack(
        [_block_grid(energy.masked_fill(direction != orient, 0)).sum(dim=(-1, -2)) for orient in range(4)]
    )
    total = bands.sum(dim=0)
    proportions = bands / torch.where(total > 0, total, 1)
    return torch.cat((means, deviations, proportions), dim=0).permute(1, 2, 0).contiguous()


def _all_distances(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # Direct distance avoids norm-subtraction cancellation and preserves exact
    # zero distance for equal descriptors on CPU and CUDA.
    return torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist")


def _nonlocal_residual(descriptors: torch.Tensor) -> torch.Tensor:
    nh, nw, count = descriptors.shape
    rows = descriptors.reshape(-1, count)
    n_anchor = min(512, len(rows))
    anchor_ids = torch.arange(n_anchor, device=rows.device)
    anchor_ids = anchor_ids * (len(rows) - 1) // max(1, n_anchor - 1)
    anchor_y, anchor_x = anchor_ids // nw, anchor_ids % nw
    anchors = rows[anchor_ids]
    result = rows.new_empty(len(rows))
    for start in range(0, len(rows), 1024):
        block = rows[start : start + 1024]
        ids = torch.arange(start, start + len(block), device=rows.device)
        dy = (ids[:, None] // nw - anchor_y).abs()
        dx = (ids[:, None] % nw - anchor_x).abs()
        forbidden = (dy <= 1) & (dx <= 1)
        distances = _all_distances(block, anchors).masked_fill_(forbidden, float("inf"))
        positions = distances.argsort(dim=1, stable=True)[:, :5]
        usable = ~forbidden.gather(1, positions)
        neighbor_count = usable.sum(dim=1, keepdim=True)
        average = (anchors[positions] * usable[..., None]).sum(dim=1) / neighbor_count.clamp_min(1)
        output = (block - average).norm(dim=1).masked_fill_(neighbor_count[:, 0] == 0, 0)
        result[start : start + len(block)] = output
    return result.reshape(nh, nw)


def _nearest(
    query: torch.Tensor, reference: torch.Tensor, chunk_size: int = 256
) -> tuple[torch.Tensor, torch.Tensor]:
    nh, nw, count = query.shape
    ref_width = reference.shape[1]
    query_rows, ref_rows = query.reshape(-1, count), reference.reshape(-1, count)
    distance = query_rows.new_empty(len(query_rows))
    indices = torch.empty(len(query_rows), device=query.device, dtype=torch.int64)
    for start in range(0, len(query_rows), chunk_size):
        block = query_rows[start : start + chunk_size]
        d, i = _all_distances(block, ref_rows).min(dim=1)
        distance[start : start + len(block)] = d
        indices[start : start + len(block)] = i
    coords = torch.stack((indices % ref_width, indices // ref_width), dim=1) * BLOCK
    return distance.reshape(nh, nw), coords.reshape(nh, nw, 2)


@lru_cache(maxsize=64)
def _fft_size(minimum: int) -> int:
    """First supported smooth length with room for every searched lag."""
    for candidate in range(minimum, 2 * minimum):
        remainder = candidate
        for factor in (2, 3, 5, 7):
            while remainder % factor == 0:
                remainder //= factor
        if remainder == 1:
            return candidate
    raise AssertionError("A power of two occurs in the search interval")


def _rectangles(
    integral: torch.Tensor, y0: torch.Tensor, x0: torch.Tensor, y1: torch.Tensor, x1: torch.Tensor
) -> torch.Tensor:
    return integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]


def _period(y: torch.Tensor) -> tuple[int, int, float]:
    h, w = y.shape
    short_side = min(h, w)
    limit = short_side // 4
    if limit < 4:
        return 0, 0, 0.0
    x = _center(y, (-2, -1))
    fft_shape = (_fft_size(h + limit), _fft_size(w + limit))
    spectrum = torch.fft.rfft2(x, s=fft_shape)
    correlation = torch.fft.irfft2(spectrum.abs().square(), s=fft_shape)
    # Half the lags suffice by symmetry. This is the lexicographically first
    # half of each ± pair, and meshgrid flattens in (dy, dx) order.
    axis = torch.arange(-limit, limit + 1, device=y.device)
    dy, dx = torch.meshgrid(axis[: limit + 1], axis, indexing="ij")
    radius2 = dy.square() + dx.square()
    valid = (radius2 >= 16) & (16 * radius2 <= short_side**2) & ((dy < 0) | (dx < 0))
    dy, dx = dy[valid], dx[valid]
    y0, x0 = (-dy).clamp_min(0), (-dx).clamp_min(0)
    y1, x1 = h - dy.clamp_min(0), w - dx.clamp_min(0)
    integral = F.pad(x.square().cumsum(0).cumsum(1), (1, 0, 1, 0))
    area1 = _rectangles(integral, y0, x0, y1, x1).clamp_min_(0)
    area2 = _rectangles(integral, y0 + dy, x0 + dx, y1 + dy, x1 + dx).clamp_min_(0)
    energy = area1.sqrt_() * area2.sqrt_()
    dots = correlation[dy.remainder(fft_shape[0]), dx.remainder(fft_shape[1])]
    cosine = (dots / torch.where(energy > 0, energy, 1)).masked_fill_(energy == 0, 0).clamp_(-1, 1)
    best = cosine.argmax()
    displacement = torch.stack((dx[best], dy[best])).tolist()
    peak = float(cosine[best])
    if peak >= 1 - EPS:
        exact = _exact_repeat(x, dx, dy, (energy > 0) & (cosine >= 1 - EPS))
        if exact is not None:
            return *exact, 1.0
    return displacement[0], displacement[1], peak


def _exact_repeat(
    x: torch.Tensor,
    dx: torch.Tensor,
    dy: torch.Tensor,
    candidates: torch.Tensor,
) -> tuple[int, int] | None:
    # FFT roundoff can move a perfect repeat on either side of unity. Only
    # promote provably equal overlap vectors; the tolerance screens rechecks,
    # it does not tie unequal scores. Uniform input has no positive energy.
    h, w = x.shape
    start_y, start_x = (-dy).clamp_min(0), (-dx).clamp_min(0)
    end_y, end_x = h - dy.clamp_min(0) - 1, w - dx.clamp_min(0) - 1
    # A fixed interior and corner sample rejects near-repeats before the full
    # comparison. Each surviving candidate is still checked pixel for pixel.
    for ny in (0, 1, 2):
        iy = start_y + (end_y - start_y) * ny // 2
        for nx in (0, 1, 2):
            ix = start_x + (end_x - start_x) * nx // 2
            candidates &= x[iy, ix] == x[iy + dy, ix + dx]
    for ox, oy in torch.stack((dx[candidates], dy[candidates]), dim=1).tolist():
        qy, qx, ry, rx = _slices(h, w, ox, oy)
        if torch.equal(x[qy, qx], x[ry, rx]):
            return ox, oy
    return None


def _slices(h: int, w: int, dx: int, dy: int) -> tuple[slice, slice, slice, slice]:
    """Query slices followed by source slices for a source-to-query translation."""
    top, bottom = max(0, dy), h + min(0, dy)
    left, right = max(0, dx), w + min(0, dx)
    return slice(top, bottom), slice(left, right), slice(top - dy, bottom - dy), slice(left - dx, right - dx)


def _prediction(
    y: torch.Tensor, dx: int, dy: int, residual: bool, support: bool
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    h, w = y.shape
    neighbors = torch.zeros_like(y)
    predictions = torch.zeros_like(y) if residual else None
    if dx or dy:
        for ox, oy in ((dx, dy), (-dx, -dy)):
            qy, qx, ry, rx = _slices(h, w, ox, oy)
            neighbors[qy, qx].add_(1)
            if predictions is not None:
                predictions[qy, qx].add_(y[ry, rx])
    if predictions is not None:
        predictions = (y - predictions / neighbors.clamp_min(1)).abs_()
        predictions.masked_fill_(neighbors == 0, 0)
    return predictions, neighbors if support else None


def _disk_extreme(x: torch.Tensor, radius: int, maximum: bool) -> torch.Tensor:
    h, w = x.shape
    work = x if maximum else -x
    padded = mirror_pad(work, radius, radius, radius, radius).unsqueeze(0).unsqueeze(0)
    result = None
    for extent in sorted({math.isqrt(radius * radius - dy * dy) for dy in range(-radius, radius + 1)}):
        pooled = F.max_pool2d(padded, (1, 2 * extent + 1), stride=1)[0, 0]
        start_x = radius - extent
        for row in range(2 * radius + 1):
            if math.isqrt(radius * radius - (row - radius) ** 2) == extent:
                shifted = pooled[row : row + h, start_x : start_x + w]
                result = shifted.clone() if result is None else torch.maximum(result, shifted)
    return result if maximum else -result


def _tophat(x: torch.Tensor, radius: int, white: bool) -> torch.Tensor:
    middle = _disk_extreme(x, radius, maximum=not white)
    result = _disk_extreme(middle, radius, maximum=white)
    return ((x - result) if white else (result - x)).clamp_min_(0)


def _lines(
    x: torch.Tensor, want: set[str]
) -> dict[str, torch.Tensor]:
    h, w = x.shape
    result = {}
    main = None
    pad = 16 + 3
    padded = mirror_pad(x, pad, pad, pad, pad)
    for direction in range(8):
        a17, a33 = f"Q23_l17_d{direction}", f"Q23_l33_d{direction}"
        need_small = "Q23" in want or a17 in want
        need_large = "Q23" in want or a33 in want
        if not (need_small or need_large):
            continue
        theta = direction * math.pi / 8
        cos, sin = math.cos(theta), math.sin(theta)
        sx, sy = round(-3 * sin), round(3 * cos)
        line = x.new_zeros((h + 6, w + 6))
        for lo, hi, key, needed in ((-8, 8, a17, need_small), (-16, 16, a33, need_large)):
            if not needed and key == a33:
                break
            for t in range(lo, hi + 1):
                if key == a33 and -8 <= t <= 8:
                    continue
                px, py = pad - 3 + round(t * cos), pad - 3 + round(t * sin)
                line.add_(padded[py : py + h + 6, px : px + w + 6])
            if needed:
                center = line[3 : 3 + h, 3 : 3 + w]
                side1 = line[3 + sy : 3 + sy + h, 3 + sx : 3 + sx + w]
                side2 = line[3 - sy : 3 - sy + h, 3 - sx : 3 - sx + w]
                response = ((center - (side1 + side2) * 0.5) / (hi - lo + 1)).clamp_min_(0)
                if key in want:
                    result[key] = response
                if "Q23" in want:
                    main = response if main is None else torch.maximum(main, response)
    if main is not None:
        result["Q23"] = main
    return result


def _register(query: torch.Tensor, ref: torch.Tensor) -> dict:
    h, w = query.shape
    window = torch.hann_window(h, periodic=False, dtype=query.dtype, device=query.device)[:, None]
    window = window * torch.hann_window(w, periodic=False, dtype=query.dtype, device=query.device)[None, :]
    q = torch.fft.rfft2(_center(query, (-2, -1)) * window, norm="ortho")
    r = torch.fft.rfft2(_center(ref, (-2, -1)) * window, norm="ortho")
    cross = q * r.conj()
    amplitude = cross.abs()
    valid = amplitude > EPS
    phase = cross / torch.where(valid, amplitude, 1)
    phase.masked_fill_(~valid, 0)
    scores = torch.fft.irfft2(phase, s=(h, w), norm="ortho")
    best = int(scores.argmax())
    py, px = divmod(best, w)
    peak = float(scores[py, px])
    offsets = torch.arange(-5, 6, device=query.device)
    # Wrapped neighborhoods apply also when the main peak is at FFT index zero.
    ys, xs = (py + offsets).remainder(h), (px + offsets).remainder(w)
    scores[ys[:, None], xs[None, :]] = 0
    second = max(0.0, float(scores.max()))
    candidate_dx = px - w if px >= (w + 1) // 2 else px
    candidate_dy = py - h if py >= (h + 1) // 2 else py
    ratio = peak / second if second > 0 else None
    if peak <= EPS or int(valid.sum()) <= 1:
        reason = "degenerate"
    elif ratio is not None and ratio < 1.2:
        reason = "peak_ratio"
    elif abs(candidate_dx) > 0.05 * w or abs(candidate_dy) > 0.05 * h:
        reason = "shift_limit"
    else:
        reason = None
    dx, dy = (candidate_dx, candidate_dy) if reason is None else (0, 0)
    y, x, _, _ = _slices(h, w, dx, dy)
    return {
        "dx": dx,
        "dy": dy,
        "failed": reason is not None,
        "reason": reason,
        "candidate_dx": candidate_dx,
        "candidate_dy": candidate_dy,
        "peak": peak,
        "second_peak": second,
        "peak_ratio": ratio,
        "overlap_xyxy": [x.start, y.start, x.stop, y.stop],
    }


def _rgb_distance(q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    return (q - r).norm(dim=0)


def _photometric(q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    probabilities = q.new_tensor([0.1, 0.5, 0.9])
    q10, q50, q90 = torch.quantile(q.flatten(1), probabilities, dim=1)
    r10, r50, r90 = torch.quantile(r.flatten(1), probabilities, dim=1)
    valid = ((r90 - r10) > EPS) & ((q90 - q10) > EPS)
    slope = torch.where(valid, (q90 - q10) / (r90 - r10).clamp_min(EPS), 1)
    offset = torch.where(valid, q10 - slope * r10, q50 - r50)
    return _rgb_distance(q, r * slope[:, None, None] + offset[:, None, None])


def _tolerant_difference(q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    h, w = q.shape[-2:]
    out = box_mean((q - r).square().mean(dim=0), 5)
    for dy in (-8, -4, 0, 4, 8):
        for dx in (-8, -4, 0, 4, 8):
            if (dx == 0 and dy == 0) or (dx * dx + dy * dy > 64) or abs(dx) >= w or abs(dy) >= h:
                continue
            qy, qx, ry, rx = _slices(h, w, dx, dy)
            candidate = box_mean((q[:, qy, qx] - r[:, ry, rx]).square().mean(dim=0), 5)
            torch.minimum(out[qy, qx], candidate, out=out[qy, qx])
    return out


def _ssim(q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    mq, mr = gauss(torch.stack((q, r)), 1.5, radius=5).unbind()
    vq, vr, cov = gauss(torch.stack((q.square(), r.square(), q * r)), 1.5, radius=5).unbind()
    vq = (vq - mq.square()).clamp_min_(0)
    vr = (vr - mr.square()).clamp_min_(0)
    cov_bound = (vq * vr).sqrt_()
    cov = (cov - mq * mr).clamp(-cov_bound, cov_bound)
    c1, c2 = 0.01**2, 0.03**2
    luminance_match = (2 * mq * mr + c1) / (mq.square() + mr.square() + c1)
    structure_match = (2 * cov + c2) / (vq + vr + c2)
    return (1 - luminance_match * structure_match).clamp_(0, 2)


def _overlap_apply(
    f: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    q: torch.Tensor,
    r: torch.Tensor,
    dx: int,
    dy: int,
    zero: torch.Tensor | None = None,
) -> torch.Tensor:
    if not (dx or dy):
        return f(q, r) if zero is None else zero
    qy, qx, ry, rx = _slices(*q.shape[-2:], dx, dy)
    result = f(q, r) if zero is None else zero.clone()
    result[qy, qx] = f(q[..., qy, qx], r[..., ry, rx])
    return result


def _spectral_map(
    q: torch.Tensor, r: torch.Tensor, width: int, shape: tuple[int, int], want: set[str], prefix: str
) -> dict[str, torch.Tensor]:
    result = {}
    if prefix + "_total" in want:
        total = ((q.sum(dim=0) + EPS).log() - (r.sum(dim=0) + EPS).log()).abs_()
        result[prefix + "_total"] = fill(total, width, shape)
    if prefix in want or any(name in want for name in _band_ids(prefix)):
        delta = (q + EPS).log() - (r + EPS).log()
        if prefix in want:
            result[prefix] = fill(delta.abs().amax(dim=0), width, shape)
        for band, band_delta in enumerate(delta.unbind(), 1):
            increase, decrease = f"{prefix}_b{band}_inc", f"{prefix}_b{band}_dec"
            if increase in want:
                result[increase] = fill(band_delta.clamp_min(0), width, shape)
            if decrease in want:
                result[decrease] = fill((-band_delta).clamp_min(0), width, shape)
    return result


def direction_amplitudes(image: Spectral) -> tuple[torch.Tensor, ...]:
    """Smoothed six-direction magnitudes for each of the three fixed scales."""
    return tuple(gauss(image.gabor(wave), 4) for wave in WAVELENGTHS)


def _direction_maps(
    q: Spectral,
    r: Spectral,
    dx: int,
    dy: int,
    want: set[str],
    reference_amplitudes: tuple[torch.Tensor, ...] | None = None,
) -> dict[str, torch.Tensor]:
    result = {}
    q_amp = direction_amplitudes(q)
    r_amp = direction_amplitudes(r) if reference_amplitudes is None else reference_amplitudes
    q_scale = torch.stack([m.sum(dim=0) for m in q_amp])
    r_scale = torch.stack([m.sum(dim=0) for m in r_amp])
    q_total = q_scale.sum(dim=0).clamp_min_(EPS)
    r_total = r_scale.sum(dim=0).clamp_min_(EPS)

    def l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a - b).abs_().sum(dim=0)

    scale_zero = None
    if {"R05_scale", "R05_scale_zero"} & want:
        q_ratio, r_ratio = q_scale / q_total, r_scale / r_total
        if "R05_scale_zero" in want:
            scale_zero = result["R05_scale_zero"] = l1(q_ratio, r_ratio)
        if "R05_scale" in want:
            result["R05_scale"] = _overlap_apply(l1, q_ratio, r_ratio, dx, dy, scale_zero)

    qy, qx, ry, rx = _slices(*q.y.shape, dx, dy)
    for wave, q_raw, r_raw in zip(WAVELENGTHS, q_amp, r_amp):
        channels = [f"R05_l{wave}_d{index}" for index in range(6)]
        need_aligned = ("R05" in want) or bool(want.intersection(channels))
        need_zero = "R05_zero" in want
        if not (need_aligned or need_zero):
            continue
        q_ratio, r_ratio = q_raw / q_total, r_raw / r_total
        zero = (q_ratio - r_ratio).abs_()
        if need_zero:
            value = zero.sum(dim=0)
            result["R05_zero"] = result["R05_zero"] + value if "R05_zero" in result else value
        if need_aligned:
            if dx or dy:
                zero[:, qy, qx] = (q_ratio[:, qy, qx] - r_ratio[:, ry, rx]).abs_()
            if "R05" in want:
                value = zero.sum(dim=0)
                result["R05"] = result["R05"] + value if "R05" in result else value
            for index, channel in enumerate(channels):
                if channel in want:
                    result[channel] = zero[index]
    return result


class Relational:
    """Requested-only response maps and JSON-compatible diagnostic metadata."""

    def __init__(
        self,
        query: Spectral,
        ref: Spectral | None = None,
        *,
        reference_blocks: torch.Tensor | None = None,
        reference_directions: tuple[torch.Tensor, ...] | None = None,
    ):
        self.query = query
        self.ref = ref
        self.reference_blocks = reference_blocks
        self.reference_directions = reference_directions
        self.meta: dict = {}
        self.matches: torch.Tensor | None = None

    def _registration(self) -> tuple[int, int]:
        if "registration" not in self.meta:
            self.meta["registration"] = _register(self.query.y, self.ref.y)
        record = self.meta["registration"]
        return record["dx"], record["dy"]

    def _query_maps(self, want: set[str]) -> dict[str, torch.Tensor]:
        q = self.query
        output = {}
        if "Q16" in want:
            output["Q16"] = _cfar(q.q04())
        if "Q17" in want:
            output["Q17"] = _rx(q.rgb)
        if "Q18" in want:
            output["Q18"] = _low_rank(q.y)
        if "Q19" in want:
            output["Q19"] = _tile(_nonlocal_residual(block_descriptors(q)), q.y.shape)
        if want.intersection({"Q20", *MECH["Q20"], *AUX["Q20"]}):
            dx, dy, peak = _period(q.y)
            self.meta["Q20"] = {
                "dx": dx, "dy": dy, "peak": peak, "rot90_dx": -dy, "rot90_dy": dx,
            }
            for key, ox, oy in (("Q20", dx, dy), ("Q20_rot90", -dy, dx)):
                support = key + "_neighbors"
                if key in want or support in want:
                    residual, count = _prediction(q.y, ox, oy, key in want, support in want)
                    if residual is not None:
                        output[key] = residual
                    if count is not None:
                        output[support] = count
        if want.intersection({"Q21", *AUX["Q21"]}):
            main = None
            for radius in (3, 9):
                for white, text in ((True, "white"), (False, "black")):
                    key = f"Q21_r{radius}_{text}"
                    if "Q21" in want or key in want:
                        response = _tophat(q.y, radius, white)
                        if key in want:
                            output[key] = response
                        if "Q21" in want:
                            main = response if main is None else torch.maximum(main, response)
            if main is not None:
                output["Q21"] = main
        if want.intersection({"Q22", *AUX["Q22"]}):
            y = q.y - q.y[0, 0]
            center = box_mean(y, 3)
            inner = center - _ring(y, 9, 5)
            outer = center - _ring(y, 17, 11)
            if "Q22" in want or "Q22_bright" in want:
                bright = torch.minimum(inner, outer).clamp_min_(0)
                if "Q22_bright" in want:
                    output["Q22_bright"] = bright
            if "Q22" in want or "Q22_dark" in want:
                dark = torch.minimum(-inner, -outer).clamp_min_(0)
                if "Q22_dark" in want:
                    output["Q22_dark"] = dark
            if "Q22" in want:
                output["Q22"] = torch.maximum(bright, dark)
        if want.intersection({"Q23", *AUX["Q23"]}):
            output.update(_lines(q.q04(), want))
        return output

    def _reference_spectral(
        self, width: int, prefix: str, want: set[str]
    ) -> dict[str, torch.Tensor]:
        aligned = want.intersection((prefix, prefix + "_total", *_band_ids(prefix)))
        zeros = {name for name in aligned if name + "_zero" in want}
        zeros.update(
            name.removesuffix("_zero") for name in (prefix + "_zero", prefix + "_total_zero") if name in want
        )
        dx, dy = self._registration() if aligned else (0, 0)
        shape = self.query.y.shape
        if not (dx or dy):
            values = _spectral_map(self.query.power(width), self.ref.power(width), width, shape, zeros | aligned, prefix)
            result = {name: values[name] for name in aligned}
        else:
            # Keep the same window grid. At the overlap boundary mirror-extend
            # both valid images, then replace only exposed output pixels.
            values = _spectral_map(self.query.power(width), self.ref.power(width), width, shape, zeros | aligned, prefix)
            h, w = shape
            qy, qx, ry, rx = _slices(h, w, dx, dy)
            pad = (qx.start, w - qx.stop, qy.start, h - qy.stop)
            q = mirror_pad(self.query.y[qy, qx], *pad)
            r = mirror_pad(self.ref.y[ry, rx], *pad)
            result = _spectral_map(power(q, width), power(r, width), width, shape, aligned, prefix)
            for name, shifted in result.items():
                zero = values[name].clone() if name in zeros else values[name]
                zero[qy, qx] = shifted[qy, qx]
                result[name] = zero
        result.update({name + "_zero": values[name] for name in zeros})
        return result

    def maps(self, want: set[str]) -> dict[str, torch.Tensor]:
        result = self._query_maps(want)
        if self.ref is None:
            return result
        if self.ref.rgb.shape[-2:] != self.query.rgb.shape[-2:]:
            raise ValueError("Resize the reference to the query's effective shape before constructing Relational")
        q, r = self.query, self.ref
        if "R01" in want:
            result["R01"] = _rgb_distance(q.rgb, r.rgb)
        for key, f in (("R02", _rgb_distance), ("R03", _photometric), ("R07", _tolerant_difference)):
            if key in want:
                zero = result.get("R01") if key == "R02" else None
                result[key] = _overlap_apply(f, q.rgb, r.rgb, *self._registration(), zero=zero)
        if "R08" in want:
            result["R08"] = _overlap_apply(_ssim, q.y, r.y, *self._registration())
        for w, prefix in R04_CONFIGS.items():
            ids = {prefix, *(prefix + suffix for suffix in R04_CONTROLS), *AUX[prefix]}
            if want.intersection(ids):
                result.update(self._reference_spectral(w, prefix, want))
        if want.intersection({"R05", *MECH["R05"], *AUX["R05"]}):
            shifted = want.intersection({"R05", "R05_scale", *AUX["R05"]})
            dx, dy = self._registration() if shifted else (0, 0)
            result.update(_direction_maps(q, r, dx, dy, want, self.reference_directions))
        if "R06" in want:
            reference = block_descriptors(r) if self.reference_blocks is None else self.reference_blocks
            distance, self.matches = _nearest(block_descriptors(q), reference)
            result["R06"] = _tile(distance, q.y.shape)
        return result
