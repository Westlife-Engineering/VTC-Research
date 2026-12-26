"""Normal reference contexts on a fixed grid. See CONTEXT.md for the contrasts."""
from __future__ import annotations

from functools import lru_cache
from math import sqrt

import numpy as np
import torch
import torch.nn.functional as F

from signalops.spectral import EPS, Spectral, _hann_bands, _window_grid, _zero_mean, mirror_pad


CELL = 16
WINDOW = 2 * CELL
SEED = 42
RING = tuple((y, x) for y in range(-1, 3) for x in range(-1, 3)
             if not (0 <= y <= 1 and 0 <= x <= 1))
# T = log total power, Z = two log contrasts, R = scrambled Z, C = log chroma
# energy, B = RGB cell means. The recipe identifies all query-side dependencies.
RECIPES = {
    'SameT':     ('T',   []),
    'SameF':     ('TZ',  ['SameT', 'SameRand']),
    'SameRand':  ('TR',  ['SameT']),
    'RingT':     ('T',   ['SameT', 'RingRGB']),
    'RingF':     ('TZ',  ['SameF', 'RingT', 'RingRand', 'RingRGB']),
    'RingRand':  ('TR',  ['SameRand', 'RingT']),
    'RingRGB':   ('B',   []),
    'RingC':     ('C',   ['RingRGB']),
    'RingTC':    ('TC',  ['RingT', 'RingC']),
    'RingJoint': ('TZC', ['RingF', 'RingC', 'RingTC', 'RingInd', 'RingShift', 'RingRandC']),
    'RingInd':   ('TZC', ['RingF', 'RingC']),
    'RingShift': ('TZC', ['RingInd']),
    'RingRandC': ('TRC', ['RingRand', 'RingC']),
}
SPECS = {
    f'K{k}ctx{name}': dict(
        k=k, controls=[f'K{k}ctx{other}' for other in controls],
        setup=dict(version='context_v1', k=k, method=name, fields=fields,
                   correspondence='outer_ring' if name.startswith('Ring') else 'zero',
                   cell_px=CELL, window_px=WINDOW, stride_px=CELL, precision='FP32',
                   grid='upper left, reflect right and bottom to last full center',
                   search='3x3 cells, valid centers, ties zero then row-major',
                   context='12-cell ring, common fully visible cells, mean RGB and population sd Y',
                   fallback='same center if no common ring cells',
                   fft='ortho rfft2, symmetric Hann, radial cuts 1/32, 1/8, 1/4',
                   scrambled='PCG64 pair labels, self-conjugate bins unchanged',
                   seed=SEED, eps=EPS, chroma='Hann-weighted Q06 squared, sigma=16',
                   score='negative log mean exp of negative sum of feature RMS distances',
                   pairing={'RingInd': 'independent', 'RingShift': 'C from next reference modulo n'}
                           .get(name, 'same reference'),
                   holdout='remove one group before matching, pooling and cyclic offset'))
    for k in (4, 16) for name, (fields, controls) in RECIPES.items()
}
# Each feature is a compact independent tensor. No tensor depends on bank order or size.
FIELDS = ('HW', 'cells', 'T', 'Z', 'R', 'C')


@lru_cache(maxsize=1)
def _scrambled_labels() -> np.ndarray:
    """Permute labels among the 510 two-element orbits of the full real FFT."""
    labels = np.full((WINDOW, WINDOW), -1, np.int8)
    pairs, original = [], []
    for iy in range(WINDOW):
        for ix in range(WINDOW):
            a, b = (iy, ix), (-iy % WINDOW, -ix % WINDOW)
            if a == (0, 0) or a > b:
                continue
            r2 = min(iy, WINDOW - iy)**2 + min(ix, WINDOW - ix)**2
            band = int(r2 >= 4**2) + int(r2 >= 8**2)
            if a == b:
                labels[a] = band
            else:
                pairs.append((a, b))
                original.append(band)
    permutation = np.random.Generator(np.random.PCG64(SEED)).permutation(original)
    for (a, b), band in zip(pairs, permutation):
        labels[a] = labels[b] = band
    return labels


@lru_cache(maxsize=16)
def _scrambled_weights(device: torch.device) -> torch.Tensor:
    hann, weights = _hann_bands(WINDOW, device, torch.float32)
    half = torch.tensor(_scrambled_labels()[:, :CELL + 1], device=device)
    masks = torch.arange(3, device=device)[:, None, None] == half
    # Same weights as the three radial bands, with exactly the same DC exclusion.
    return masks * weights.sum(0)


def _log_contrasts(energy: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    power = torch.einsum('hwij,bij->bhw', energy, weights)
    a, b, c = (power + EPS).log().unbind()
    return torch.stack(((a - b) / sqrt(2), (a + b - 2 * c) / sqrt(6)))


def _cells(image: Spectral) -> torch.Tensor:
    """4 x (rows+1) x (cols+1). Direct, disjoint cell reductions avoid integral cancellation."""
    h, w = image.rgb.shape[-2:]
    pad_y = max(WINDOW, ((h + CELL - 1) // CELL) * CELL) - h
    pad_x = max(WINDOW, ((w + CELL - 1) // CELL) * CELL) - w

    def blocks(x):
        return mirror_pad(x, 0, pad_x, 0, pad_y).unfold(-2, CELL, CELL).unfold(-2, CELL, CELL)

    rgb = blocks(image.rgb).mean(dim=(-2, -1))
    sd = blocks(image.y).var(dim=(-2, -1), correction=0).sqrt()
    return torch.cat((rgb, sd[None]), dim=0)


def _features(image: Spectral, need: set[str]) -> dict[str, torch.Tensor]:
    if image.rgb.dtype != torch.float32 or image.rgb.ndim != 3 or image.rgb.shape[0] != 3:
        raise ValueError('Expected an FP32 RGB tensor in CHW order')
    out = {}
    if 'cells' in need:
        out['cells'] = _cells(image)
    if 'HW' in need:
        out['HW'] = image.rgb.new_tensor(image.rgb.shape[-2:])
    if need.isdisjoint({'T', 'Z', 'R', 'C'}):
        return out
    hann, weights = _hann_bands(WINDOW, image.rgb.device, torch.float32)
    norm = hann.square().sum()
    if need & {'T', 'Z', 'R'}:
        patches = _zero_mean(_window_grid(image.y, WINDOW)) * hann
        # Removing the post-Hann DC is essential for exact Parseval equivalence.
        if 'T' in need:
            total = _zero_mean(patches).square_().sum((-2, -1)) / norm
            out['T'] = (total + 3 * EPS).log()[None]
        if need & {'Z', 'R'}:
            spectrum = torch.fft.rfft2(patches, norm='ortho')
            energy = spectrum.real.square().add_(spectrum.imag.square())
            if 'Z' in need:
                out['Z'] = _log_contrasts(energy, weights)
            if 'R' in need:
                out['R'] = _log_contrasts(energy, _scrambled_weights(image.rgb.device))
            del energy, spectrum
        del patches
    if 'C' in need:
        chroma = _window_grid(image.maps({'Q06'})['Q06'], WINDOW)
        power = (chroma * hann).square_().sum((-2, -1)) / norm
        out['C'] = (power + EPS).log()[None]
    return out


@torch.no_grad()
def prepare(image: Spectral) -> tuple[torch.Tensor, ...]:
    """One independent image, without pooling, correspondence or retained raw pixels."""
    fields = _features(image, set(FIELDS))
    return tuple(fields[key] for key in FIELDS)


@lru_cache(maxsize=32)
def _geometry(h: int, w: int, device: torch.device):
    """Per-center candidate validity and common, physically present context cells."""
    def axis(length):
        n = max(1, (length + CELL - 1) // CELL - 1)
        u = torch.arange(n, device=device)
        valid = (u > 0, torch.ones_like(u, dtype=torch.bool), u + 1 < n)
        lo, hi = (u - 1).clamp_min(0), (u + 1).clamp_max(n - 1)
        common = {d: (lo + d >= 0) & (hi + d < length // CELL) for d in range(-1, 3)}
        return u, valid, common

    y, vy, cy = axis(h)
    x, vx, cx = axis(w)
    valid = torch.stack([a[:, None] & b[None, :] for a in vy for b in vx])
    masks = torch.stack([cy[i][:, None] & cx[j][None, :] for i, j in RING]).float()
    source = y[:, None] * len(x) + x[None, :]
    return source, valid, masks


def _match(cells, bank, shape):
    """One exhaustive minimum per reference and query center. Return flat source indices."""
    source, valid, masks = _geometry(*shape, cells.device)
    ny, nx = source.shape
    # Shift descriptor grids once. Reuse their squared distances across all rings.
    shifted = F.pad(bank, (1, 1, 1, 1)).unfold(2, 3, 1).unfold(3, 3, 1)
    shifted = shifted.permute(0, 4, 5, 1, 2, 3)
    d = (shifted - cells).square_().sum(3).flatten(1, 2)
    d = F.pad(d, (1, 1, 1, 1))
    costs = cells.new_zeros((len(bank), 9, ny, nx))
    for mask, (i, j) in zip(masks.unbind(), RING):
        costs.addcmul_(d[:, :, i+1:i+1+ny, j+1:j+1+nx], mask)
    costs.masked_fill_(~valid, torch.inf)
    minimum, best = costs.min(dim=1)
    # For an empty common ring all valid offsets tie, so this also implements fallback.
    best = torch.where(costs[:, 4] == minimum, 4, best)
    index = source + (best // 3 - 1) * nx + (best % 3 - 1)
    return index, masks.sum(0), source


def _center_rgb(cells):
    """Twelve spatial values, RGB means of each of the four center cells."""
    ny, nx = cells.shape[-2] - 1, cells.shape[-1] - 1
    return torch.cat([cells[..., :3, i:i+ny, j:j+nx]
                      for i in (0, 1) for j in (0, 1)], dim=-3)


def _distance(q, refs, index):
    if index is not None:
        where = index.flatten(1)[:, None, :].expand(-1, refs.shape[1], -1)
        refs = refs.flatten(2).gather(2, where).reshape_as(refs)
    delta = refs - q
    if q.shape[0] == 1:
        return delta[:, 0].abs()
    return delta.square_().mean(1).sqrt()


def _score(distance):
    """Nonnegative negative-log-mean-exp, stable even when every distance is large."""
    low = distance.amin(0)
    return low - (low - distance).exp().mean(0).log()


def _pool(method, dist):
    if method in ('RingJoint', 'RingInd', 'RingShift'):
        f, c = dist['T'] + dist['Z'], dist['C']
        if method == 'RingInd':
            return _score(f) + _score(c)
        if method == 'RingShift':
            c = c.roll(-1, dims=0)
        return _score(f + c)
    keys = RECIPES[method][0]
    distance = dist[keys[0]]
    for key in keys[1:]:
        distance = distance + dist[key]
    return _score(distance)


@torch.no_grad()
def compute(names: list[str], query: Spectral, refs: list[tuple[torch.Tensor, ...]], *, audit=True):
    """Same-K methods only. The caller omits each held-out group before this call."""
    if not names or len(set(names)) != len(names):
        raise ValueError('Expected a non-empty set of distinct method names')
    k = SPECS[names[0]]['k']
    if any(SPECS[name]['k'] != k for name in names) or len(refs) not in {1, k-1, k}:
        raise ValueError('Expected one bank size and K, K-1 or one reference')
    shape = tuple(query.rgb.shape[-2:])
    if any(len(row) != len(FIELDS) or any(t.device != query.rgb.device or t.dtype != torch.float32
                                         for t in row) for row in refs):
        raise ValueError('Reference features must be FP32 tensors on the query device')
    if audit and any(tuple(hw) != shape for hw in torch.stack([row[0] for row in refs]).tolist()):
        raise ValueError('Map reference RGB to the query size before prepare()')
    methods = {name: SPECS[name]['setup']['method'] for name in names}
    need = set(''.join(RECIPES[m][0] for m in methods.values()))
    if any(m.startswith('Ring') for m in methods.values()):
        need.add('cells')
    q = _features(query, need)
    bank = {key: torch.stack([row[i] for row in refs])
            for i, key in enumerate(FIELDS) if key in need}
    if 'B' in need:
        q['B'], bank['B'] = _center_rgb(q['cells']), _center_rgb(bank['cells'])

    maps = {}
    diagnostics = dict(references=len(refs), nominal_k=k)
    for strategy in ('Same', 'Ring'):
        group = {name: m for name, m in methods.items() if m.startswith(strategy)}
        if not group:
            continue
        index = None
        if strategy == 'Ring':
            index, count, source = _match(q['cells'], bank['cells'], shape)
            if audit:
                diagnostics.update(
                    ring_pairs=index.numel(), ring_nonzero=int((index != source).sum()),
                    ring_empty_windows=int((count == 0).sum()), ring_valid_cells=int(count.sum()))
        keys = set(''.join(RECIPES[m][0] for m in group.values()))
        dist = {key: _distance(q[key], bank[key], index) for key in sorted(keys)}
        for name, method in group.items():
            score = _pool(method, dist)
            diagnostics['windows'] = score.numel()
            maps[name] = query.fill(score, WINDOW).contiguous()
    return {name: maps[name] for name in names}, diagnostics
