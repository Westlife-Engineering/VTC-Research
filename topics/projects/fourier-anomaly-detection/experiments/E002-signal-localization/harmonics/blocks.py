"""Fixed K16Near correspondence, five harmonic readouts. See BLOCKS.md."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from typing import NamedTuple

import numpy as np
import torch

from expansion import bank
from signalops.relational import BLOCK, _block_grid, _pad_blocks, _tile, block_descriptors
from signalops.spectral import EPS, Spectral, _zero_mean

K = 16
FREQUENCIES = tuple((y, x) for y in range(-3, 4) for x in range(4)
                    if x > 0 or y > 0)
PAIRS = len(FREQUENCIES)
assert BLOCK == 16 and PAIRS == 24
READOUTS = {
    'K16Bis': 'RMS complex difference of u(k)^2 conj(u(2k))',
    'K16BisPermute': 'same, second operand cyclically shifted left by one pair',
    'K16BisPhase': 'RMS complex difference of all 48 unit operands',
    'K16BisMagnitude': 'RMS difference of all 48 unthresholded magnitudes',
    'K16BisValid': 'RMS difference of 24 pair-validity bits',
}
SPECS = {
    m: dict(k=K, controls=['K16Near'] + ([v for v in READOUTS if v != m] if m == 'K16Bis' else []),
            setup=dict(version='block_harmonics_v1', readout=rule, precision='FP32/complex64',
                       matching='K16Near exact, reference rank then raster order',
                       grid='16x16 disjoint, reflect bottom/right, tile then crop',
                       input='centered Y, rectangular, ortho rfft2', eps=EPS,
                       frequencies_yx=[list(p) for p in FREQUENCIES],
                       second='2k', inactive='magnitude <= eps gives zero unit operand'))
    for m, rule in READOUTS.items()
}


def _check(q):
    image = q.rgb
    if image.ndim != 3 or image.shape[0] != 3 or not image.numel() or image.dtype != torch.float32:
        raise ValueError('expected nonempty FP32 CHW RGB')
    if image.is_cuda and (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
                          or torch.is_autocast_enabled()):
        raise ValueError('disable TF32 and autocast')


@lru_cache(maxsize=8)
def _indices(device):
    # rFFT keeps nonnegative x. Both frequencies stay strictly below Nyquist.
    return torch.tensor([((a*y) % BLOCK)*(BLOCK//2 + 1) + a*x
                         for a in (1, 2) for y, x in FREQUENCIES], device=device)


def _coefficients(q):
    blocks = _zero_mean(_block_grid(_pad_blocks(q.y))).reshape(-1, BLOCK, BLOCK)
    z = torch.fft.rfft2(blocks, norm='ortho')
    return z.flatten(1).index_select(1, _indices(z.device)).view(-1, 2, PAIRS)


@torch.no_grad()
def prepare(q: Spectral):
    """A single reference. No context from a query or another reference."""
    _check(q)
    hw = torch.tensor(q.rgb.shape[-2:], device=q.rgb.device, dtype=torch.int64)
    return hw, bank.features('Near', q), _coefficients(q)


class Packed(NamedTuple):
    shape: tuple
    count: int
    descriptors: torch.Tensor
    coefficients: torch.Tensor


def fit(model):
    """Validate and concatenate an immutable bank once, outside the query timer."""
    if len(model) not in (K, K-1):
        raise ValueError('expected 16 normal references or 15 in a holdout')
    if not model[0] or model[0][0].shape!=(2,):
        raise ValueError('reference shape missing')
    dims = model[0][0]
    h,w = dims.tolist()
    if dims.dtype!=torch.int64 or min(h,w)<1:
        raise ValueError('invalid reference size')
    n = ((h+BLOCK-1)//BLOCK)*((w+BLOCK-1)//BLOCK)
    spec = [((2,),torch.int64), ((n,10),torch.float32), ((n,2,PAIRS),torch.complex64)]
    for row in model:
        if len(row) != len(spec) or any(t.shape != shape or t.dtype != dtype or t.device != dims.device
                                       for t,(shape,dtype) in zip(row,spec)):
            raise ValueError('reference features do not match query')
    if any(hw != [h,w] for hw in torch.stack([r[0] for r in model]).tolist()):
        raise ValueError('reference size mismatch')
    (descriptors,), _ = bank.fit('Near', [r[1] for r in model])
    return Packed((h,w),len(model),descriptors,torch.cat([r[2] for r in model]))


def _unit(z, magnitude):
    return (z / magnitude.clamp_min(EPS)).masked_fill(magnitude <= EPS, 0)


def _product(u, permuted):
    first, second = u.unbind(1)
    if permuted:
        second = second.roll(-1, dims=1)
    return first * first * second.conj()


def _rms(delta):
    return delta.abs().square().flatten(1).mean(1).sqrt()


def _read(names, query, matched):
    a, b = query.abs(), matched.abs()
    need_units = any(m in ('K16Bis','K16BisPermute','K16BisPhase') for m in names)
    if need_units:
        x, y = _unit(query,a), _unit(matched,b)
    scores = {}
    for m in names:
        if m == 'K16BisMagnitude':
            delta = a - b
        elif m == 'K16BisValid':
            delta = (a > EPS).all(1).float() - (b > EPS).all(1).float()
        elif m == 'K16BisPhase':
            delta = x - y
        else:
            perm = m == 'K16BisPermute'
            delta = _product(x,perm) - _product(y,perm)
        scores[m] = _rms(delta)
    return scores, a, b


def _top(scores):
    """Pre-fill blocks have equal mass. Share the last 1% slot across all ties."""
    n = len(scores)
    rank = n - (n+99)//100
    t = np.partition(scores,rank)[rank]
    above, ties = scores > t, scores == t
    weights = above.astype(np.float64)*100
    weights[ties] = (n - 100*int(above.sum()))/int(ties.sum())
    return weights/n


def _diagnostics(scores, a, b, distances, index, shape, k):
    h, w = shape
    rows, cols = distances.shape
    n = rows*cols
    idx = index.cpu().numpy().astype('<i4',copy=False).ravel()
    d = distances.cpu().numpy().astype(np.float64).ravel()
    qa, rb = (v.cpu().numpy() for v in (a,b))
    if not all(np.isfinite(x).all() for x in (qa, rb, d)):
        raise ValueError('nonfinite coefficient or matching distance')
    i, j = np.divmod(np.arange(n), cols)
    edge = (i == 0) | (j == 0) | (i == rows-1) | (j == cols-1)
    reflected = ((i+1)*BLOCK > h) | ((j+1)*BLOCK > w)
    info = dict(nominal_k=K, references=k, windows=n, operands=2*PAIRS*n, pairs=PAIRS*n,
                nearest_sha256=sha256(idx.tobytes()).hexdigest(), distinct_matches=int(np.unique(idx).size),
                distinct_references=int(np.unique(idx//n).size), exact_windows=int((d==0).sum()),
                match_p95=float(np.quantile(d,.95)), match_max=float(d.max()))
    metrics = dict(match=d)
    for prefix, mag, loc in [('query', qa, np.arange(n)), ('matched', rb, idx%n)]:
        active = mag > EPS
        summary = dict(valid_operands=int(active.sum()), valid_pairs=int(active.all(1).sum()),
                       near_eps=int(((mag >= EPS/2) & (mag <= EPS*2)).sum()),
                       inactive_windows=int((~active.any((1,2))).sum()),
                       no_pair_windows=int((~active.all(1).any(1)).sum()),
                       edge_windows=int(edge[loc].sum()), reflected_windows=int(reflected[loc].sum()))
        info.update({prefix+'_'+key:value for key,value in summary.items()})
        metrics[prefix+'_edge_fraction'] = edge[loc]
        metrics[prefix+'_reflected_fraction'] = reflected[loc]
        metrics[prefix+'_operand_power'] = np.square(mag,dtype=np.float64).mean((1,2))
    for prefix, shift in [('true',0), ('permute',-1)]:
        left, right = [(mag[:,0] > EPS) & np.roll(mag[:,1] > EPS,shift,axis=1)
                       for mag in (qa,rb)]
        for kind, mask in [('common',left & right), ('xor',left ^ right)]:
            info[prefix+'_'+kind+'_pairs'] = int(mask.sum())
            metrics[prefix+'_'+kind+'_fraction'] = mask.mean(1)
    for field, values in metrics.items():
        info[field+'_mean'] = float(values.mean())
    for m, score in scores.items():
        values = score.cpu().numpy().astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError('nonfinite block score')
        top = _top(values)
        info[m+'_mean'] = float(values.mean())
        info[m+'_top_mean'] = float(top @ values)
        info[m+'_mse'] = float(np.square(values).mean())
        info[m+'_top_mse'] = float(top @ np.square(values))
        for field, vector in metrics.items():
            info[m+'_top_'+field] = float(top @ vector)
    return info


@torch.no_grad()
def compute(names, q: Spectral, model, *, audit=True):
    """The exact 10-D winner is shared by all requested readouts."""
    if not names or len(set(names)) != len(names) or not set(names) <= SPECS.keys():
        raise ValueError('expected distinct harmonic readouts')
    _check(q)
    shape = q.rgb.shape[-2:]
    if not isinstance(model,Packed):
        model = fit(model)
    if model.shape!=shape or model.descriptors.device!=q.rgb.device:
        raise ValueError('reference features do not match query')
    distance, index = bank.nearest(block_descriptors(q),model.descriptors)
    matched = model.coefficients.index_select(0,index.flatten().long())
    scores, a, b = _read(names, _coefficients(q), matched)
    maps = {m:_tile(score.view_as(distance),shape).contiguous() for m,score in scores.items()}
    diag = (_diagnostics(scores,a,b,distance,index,shape,model.count) if audit else
            dict(nominal_k=K,references=model.count,windows=index.numel()))
    return maps, diag
