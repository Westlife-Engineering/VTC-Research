"""Cross the spectrum used to find a normal block with the spectrum read at its center."""
from __future__ import annotations

from functools import lru_cache
from math import sqrt

import numpy as np
import torch
from torch.nn.functional import pad

from explore import context as ctx
from signalops.spectral import EPS, Spectral, _hann_bands, _zero_mean


CELL, WINDOW, SEED = ctx.CELL, ctx.WINDOW, ctx.SEED
READ = {'T': 'T', 'F': 'TZ', 'Rand': 'TR'}
FIND = {name: tuple('outer_' + key for key in fields) for name, fields in READ.items()}
FIND['RGBSD'] = ('cells',)  # The existing context matcher, for displacement audits only.
FIELDS = ('HW', 'cells', 'outer_T', 'outer_Z', 'outer_R', 'T', 'Z', 'R')
ALTERNATIVES = {'T': (), 'F': ('T', 'Rand'), 'Rand': ('T',)}
DIAG_PAIRS = (('F', 'RGBSD'), ('T', 'RGBSD'), ('Rand', 'RGBSD'),
              ('F', 'T'), ('F', 'Rand'), ('T', 'Rand'))
SPECS = {
    f'K{k}find{finder}Read{reader}': dict(
        k=k,
        controls=([f'K{k}find{x}Read{reader}' for x in ALTERNATIVES[finder]] +
                  [f'K{k}find{finder}Read{x}' for x in ALTERNATIVES[reader]]),
        setup=dict(version='spectralring_v1', k=k, method=f'find{finder}Read{reader}',
                   finder=finder, reader=reader, fields=READ[reader],
                   correspondence='outer_ring', cell_px=CELL, window_px=WINDOW,
                   stride_px=CELL, precision='FP32', seed=SEED, eps=EPS,
                   grid='upper left, reflect right and bottom for centers only',
                   search='3x3 cells, valid centers, ties zero then row-major',
                   context='12-cell ring, common fully visible cells, disjoint 16x16 supports',
                   cost='sum squared differences in log total and optional contrasts/sqrt(2)',
                   fallback='same center if no common ring cells',
                   fft='ortho rfft2, symmetric Hann, radial cuts 1/32, 1/8, 1/4',
                   total='Parseval excluding post-Hann DC, log(power + 3*eps)',
                   scrambled='PCG64 pair labels per size, self-conjugate bins unchanged',
                   score='context_v1 Ring' + reader, holdout='remove group before search and pooling'))
    for k in (4, 16) for finder in READ for reader in READ
}


@lru_cache(maxsize=1)
def _scrambled_labels() -> np.ndarray:
    """Shuffle the 126 nontrivial conjugate pairs, in full-grid row-major order."""
    freq = np.fft.fftfreq(CELL)
    labels = np.digitize(np.hypot(freq[:, None], freq), [1/32, 1/8, 1/4]) - 1
    grid = np.arange(CELL**2).reshape(CELL, CELL)
    neg = (-np.arange(CELL)) % CELL
    opposite = grid[np.ix_(neg, neg)]
    first = grid < opposite
    shuffled = np.random.Generator(np.random.PCG64(SEED)).permutation(labels[first])
    labels[first] = shuffled
    labels.flat[opposite[first]] = shuffled
    return labels


@lru_cache(maxsize=16)
def _scrambled_weights(device: torch.device) -> torch.Tensor:
    _, weights = _hann_bands(CELL, device, torch.float32)
    half = torch.tensor(_scrambled_labels()[:, :CELL//2+1], device=device)
    return (torch.arange(3, device=device)[:, None, None] == half) * weights.sum(0)


def _outer(y: torch.Tensor, need: set[str]) -> dict[str, torch.Tensor]:
    """Analyze disjoint physical pixels only. Zero slots merely align the grid with ctx._match."""
    h, w = y.shape
    ny, nx = h // CELL, w // CELL
    rows = max(2, (h + CELL - 1) // CELL)
    cols = max(2, (w + CELL - 1) // CELL)
    if not ny or not nx:
        return {key: y.new_zeros((1 if key == 'outer_T' else 2, rows, cols)) for key in need}

    blocks = y.unfold(0, CELL, CELL).unfold(1, CELL, CELL)
    hann, weights = _hann_bands(CELL, y.device, torch.float32)
    patches = _zero_mean(blocks) * hann
    out = {}
    if 'outer_T' in need:
        power = _zero_mean(patches).square_().sum((-2, -1)) / hann.square().sum()
        out['outer_T'] = (power + 3 * EPS).log()[None]
    if need.intersection(('outer_Z', 'outer_R')):
        spectrum = torch.fft.rfft2(patches, norm='ortho')
        energy = spectrum.real.square().add_(spectrum.imag.square())
        if 'outer_Z' in need:
            out['outer_Z'] = ctx._log_contrasts(energy, weights) / sqrt(2)
        if 'outer_R' in need:
            out['outer_R'] = ctx._log_contrasts(energy, _scrambled_weights(y.device)) / sqrt(2)
    if ny < rows or nx < cols:
        out = {key: pad(v, (0, cols-nx, 0, rows-ny)) for key, v in out.items()}
    return out


def _features(image: Spectral, need: set[str]) -> dict[str, torch.Tensor]:
    outer = {key for key in need if key.startswith('outer_')}
    out = ctx._features(image, need - outer)
    if outer:
        out.update(_outer(image.y, outer))
    return out


@torch.no_grad()
def prepare(image: Spectral) -> tuple[torch.Tensor, ...]:
    """An independent FP32 row. No correspondence or pooling before group exclusion."""
    row = _features(image, set(FIELDS))
    return tuple(row[key] for key in FIELDS)


def _descriptor(features, finder):
    parts = [features[key] for key in FIND[finder]]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-3)


def _diagnostics(indices, count, source):
    """Counts are per image, never multiplied by the number of center readers."""
    sums = dict(ring_empty_windows=(count == 0).sum(), ring_valid_cells=count.sum())
    nx = source.shape[1]
    for finder, index in indices.items():
        dy = index // nx - source // nx
        dx = index % nx - source % nx
        sums[f'ring_{finder}_nonzero'] = (index != source).sum()
        sums[f'ring_{finder}_diagonal'] = ((dx != 0) & (dy != 0)).sum()
        sums[f'ring_{finder}_dy'] = dy.sum()
        sums[f'ring_{finder}_dx'] = dx.sum()
    for a, b in DIAG_PAIRS:
        sums[f'ring_{a}_vs_{b}_changed'] = (indices[a] != indices[b]).sum()
    values = torch.stack([v.long() for v in sums.values()]).tolist()
    return dict(zip(sums, values), ring_pairs=indices['F'].numel())


@torch.no_grad()
def compute(names: list[str], query: Spectral, refs: list[tuple[torch.Tensor, ...]], *, audit=True):
    """Compute same-K responses, including held-out K-1 banks and single-reference checks."""
    if not names or len(set(names)) != len(names) or not set(names) <= SPECS.keys():
        raise ValueError('Expected distinct spectral ring method names')
    k = SPECS[names[0]]['k']
    if any(SPECS[m]['k'] != k for m in names) or len(refs) not in {1, k-1, k}:
        raise ValueError('Expected one bank size and K, K-1 or one reference')
    shape = tuple(query.rgb.shape[-2:])
    if any(len(row) != len(FIELDS) or any(t.device != query.rgb.device or t.dtype != torch.float32
                                         for t in row) for row in refs):
        raise ValueError('Reference features must be FP32 tensors on the query device')
    if audit and any(tuple(hw) != shape for hw in torch.stack([row[0] for row in refs]).tolist()):
        raise ValueError('Map reference RGB to the query size before prepare()')

    methods = {m: SPECS[m]['setup'] for m in names}
    finders = [f for f in FIND if audit or any(s['finder'] == f for s in methods.values())]
    need = {key for f in finders for key in FIND[f]}
    need.update(key for s in methods.values() for key in READ[s['reader']])
    q = _features(query, need)
    bank = {key: torch.stack([row[i] for row in refs])
            for i, key in enumerate(FIELDS) if key in need}

    maps, indices = {}, {}
    for finder in finders:
        index, count, source = ctx._match(_descriptor(q, finder), _descriptor(bank, finder), shape)
        if audit:
            indices[finder] = index
        group = {m: s['reader'] for m, s in methods.items() if s['finder'] == finder}
        keys = {key for reader in group.values() for key in READ[reader]}
        distances = {key: ctx._distance(q[key], bank[key], index) for key in sorted(keys)}
        for name, reader in group.items():
            score = ctx._pool('Ring' + reader, distances)
            maps[name] = query.fill(score, WINDOW).contiguous()
    diag = dict(references=len(refs), nominal_k=k, windows=source.numel())
    if audit:
        diag.update(_diagnostics(indices, count, source))
    return {m: maps[m] for m in names}, diag
