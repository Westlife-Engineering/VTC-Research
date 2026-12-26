"""E002 §2.6 nested normal banks. All fitting and pair tests are reference-only."""
from __future__ import annotations

import ctypes as ct
import hashlib
from functools import lru_cache

import torch

from signalops.provenance import ROOT
from signalops.relational import block_descriptors, _tile
from signalops.spectral import EPS, Spectral, gauss, mirror_pad
from signalops.windows import ok, stream, image_score

BLOCK = 32
RIDGE = 1e-4
SHRINK = 0.25
MAD_SCALE = 1.4826
STD_MIN = 2/255
PAIR_R = 0.75
SOLVERS = {
    'RGB': 'same-position RGB mean, Euclidean distance',
    'Std': 'same-position RGB unbiased diagonal variance plus ridge, squared Mahalanobis',
    'Near': '16px Q19 RGB+gradient descriptor, exact Euclidean minimum, bank then row-major',
    'Y': 'same-position mean Y, absolute error',
    'Pair': 'mean matched source Y weighted by directed normal pairs, else Y',
    'Scale': 'L1 distance to mean normalized energy, sum directions within each of 3 bands',
    'MAD': 'midpoint median RGB and MAD, channelwise scaled residual L2',
    'Cov': 'spherical shrinkage of unbiased RGB covariance plus ridge, squared Mahalanobis',
    'Dir': 'L1 distance to mean normalized 18-bin direction and wavelength energy',
    'Wiener': 'symmetric paired-block linear MMSE on AC, mean matched DC, else Y',
}
SPECIAL = {'MAD': 'Std', 'Cov': 'Std', 'Dir': 'Scale', 'Wiener': 'Pair'}
PAIRS = ('Pair','Wiener')
DIRECTIONS = ('Scale','Dir')
INDEX = {f'K{k}{kind}': (k, kind) for k in (4,16) for kind in SOLVERS}
SPECS = {
    name: dict(outputs=[name], controls=(
        [f'K{k}RGB', f'K{k}Std', f'K{k}Near'] +
        ([f'K{k}Scale'] if kind == 'Dir' else
         [f'K{k}Y', f'K{k}Pair'] if kind == 'Wiener' else [])
        if kind in SPECIAL else []), setup=dict(
            version='bank_v1', k=k, solver=SOLVERS[kind], precision='FP32', noniterative=True,
            ridge=RIDGE, shrink=SHRINK, mad_scale=MAD_SCALE, mad_floor=1/255,
            pair_r=PAIR_R, pair_std_min=STD_MIN, pair_block=BLOCK,
            pair_padding='reflect right and bottom', wiener_ridge=RIDGE,
            wavelengths=[4,8,16], angles=list(range(0,180,30)), sigma=4, eps=EPS,
            nearest='exhaustive10, per-component fmaf_rn then sqrt_rn, tile=512',
            holdout='omit one entire bank ID before any pooled statistic or pair test'))
    for name,(k,kind) in INDEX.items()
}


@lru_cache(maxsize=1)
def _lib():
    lib = ct.CDLL(str(ROOT/'build/nearest.so'))
    p, i = ct.c_void_p, ct.c_int
    lib.exhaustive.argtypes = [p,p,i,i,p,p,p]
    lib.exhaustive.restype = i
    return lib


def nearest(query, bank):
    """Bank shape 10 x (K * rows * columns). Return distances and flat source indices."""
    nh, nw, nfeat = query.shape
    q = query.reshape(-1, nfeat).contiguous()
    n, m = len(q), bank.shape[1]
    assert nfeat == bank.shape[0] == 10 and n and m and bank.is_contiguous()
    assert q.dtype == bank.dtype == torch.float32 and q.device == bank.device
    if q.is_cuda:
        assert n <= 8*65535 and m*10 < 2**31 and n*((m+511)//512) < 2**31
        vals = q.new_empty((n, (m+511)//512))
        args = vals.new_empty(vals.shape, dtype=torch.int32)
        ok(_lib().exhaustive(q.data_ptr(), bank.data_ptr(), n, m, vals.data_ptr(),
                             args.data_ptr(), stream()))
        distance, tile = vals.min(dim=1)
        index = args.gather(1, tile[:,None]).flatten()
    else:
        d = torch.cdist(q, bank.T, compute_mode='donot_use_mm_for_euclid_dist')
        distance, index = d.min(dim=1)
    return distance.reshape(nh,nw), index.reshape(nh,nw).int()


def directional(im, kind):
    parts = []
    for wave in (4,8,16):
        energy = gauss(im.gabor(wave).square(), 4)
        parts.append(energy.sum(0,keepdim=True) if kind == 'Scale' else energy)
    scores = torch.cat(parts, dim=0)
    # Same denominator in both tests, up to the summation order in FP32.
    scores /= scores.sum(dim=0).clamp_min_(EPS)
    return scores


def features(kind, image):
    if kind == 'Near':
        return block_descriptors(image).reshape(-1,10)
    if kind in DIRECTIONS:
        return directional(image, kind)
    if kind == 'Y' or kind in PAIRS:
        return image.y
    assert kind in ('Std','Cov','MAD','RGB')
    return image.rgb


def _blocks(values):
    n,h,w = values.shape
    x = mirror_pad(values, 0, (-w)%BLOCK, 0, (-h)%BLOCK)
    return x.unfold(1,BLOCK,BLOCK).unfold(2,BLOCK,BLOCK).reshape(n,-1,BLOCK**2).transpose(0,1).contiguous()


def _raster(blocks, h, w):
    ny,nx = (h+BLOCK-1)//BLOCK,(w+BLOCK-1)//BLOCK
    return blocks.reshape(ny,nx,BLOCK,BLOCK).permute(0,2,1,3).reshape(ny*BLOCK,nx*BLOCK)[:h,:w].contiguous()


def _paired(ys, wiener):
    """Transfer from directed pairs x->y and y->x. The summed cross-spectrum is real."""
    k,h,w = ys.shape
    patches = _blocks(ys)
    nb = len(patches)
    dc = patches.mean(-1,keepdim=True)
    ac = patches - dc
    norm = ac.norm(dim=-1)
    good = norm >= BLOCK*STD_MIN
    unit = ac / norm.clamp_min(EPS).unsqueeze(-1)
    r = torch.bmm(unit,unit.transpose(1,2))
    edges = (r >= PAIR_R) & good[:,:,None] & good[:,None,:]
    edges = torch.triu(edges,diagonal=1)
    graph = (edges | edges.transpose(1,2)).to(ys.dtype)
    degree = graph.sum(-1)
    directed = degree.sum(-1)
    fitted = directed > 0
    weights = degree / directed.clamp_min(1)[:,None]
    mean = (weights[:,:,None] * patches).sum(1)
    count = int(directed.sum())
    support = _raster(fitted[:,None].expand(-1,BLOCK**2),h,w)
    # Same native reduction order as KY on every unsupported pixel, including LOO.
    fallback = ys.mean(0)
    def restore(blocks):
        return torch.where(support,_raster(blocks,h,w),fallback)
    stats = dict(corresponding_pairs=count//2, possible_pairs=nb*k*(k-1)//2,
                 fitted_blocks=int(fitted.sum()), blocks=nb, fitted_pixels=int(support.sum()),
                 pixels=h*w, no_fit=(count==0),
                 support_sha256=hashlib.sha256(fitted.contiguous().cpu().numpy()).hexdigest(),
                 pair_sha256=hashlib.sha256(edges.contiguous().cpu().numpy()).hexdigest())
    if not wiener or not count:
        return (restore(mean),support), stats
    z = torch.fft.rfft2(ac.reshape(nb,k,BLOCK,BLOCK), norm='ortho').flatten(2)
    # Sum first over neighbors to avoid a blocks x K x K x frequencies array.
    auto = (degree[:,:,None]*(z.real.square()+z.imag.square())).sum((0,1))
    cross = (z.real*torch.bmm(graph,z.real) + z.imag*torch.bmm(graph,z.imag)).sum((0,1))
    gain = cross / (auto + count*RIDGE)
    assert float(gain.abs().max()) <= 1 + 1e-4
    stats['gain_rms'] = float(gain.square().mean().sqrt())
    source = torch.sum(weights[:,:,None]*z,1)
    pred = torch.fft.irfft2((source*gain).reshape(nb,BLOCK,-1), s=(BLOCK,BLOCK), norm='ortho')
    pred = pred.flatten(1) + (weights[:,:,None]*dc).sum(1)
    return (restore(pred),support), stats


def _midpoint(x):
    n = len(x)
    v = x.sort(dim=0).values
    return (v[(n-1)//2]+v[n//2])*0.5


def _chol(centered):
    x,y,z = centered.unbind(1)
    def cov(a,b):
        return (a*b).sum(0)/(len(a)-1)
    d = centered.square().sum(0)/(len(centered)-1)
    scale = d.mean(0)
    a,b,c = ((1-SHRINK)*d + SHRINK*scale + RIDGE).unbind()
    l00 = a.clamp_min(RIDGE).sqrt()
    l10 = (1-SHRINK)*cov(y,x)/l00
    l20 = (1-SHRINK)*cov(z,x)/l00
    l11 = (b-l10.square()).clamp_min(RIDGE).sqrt()
    l21 = ((1-SHRINK)*cov(z,y)-l20*l10)/l11
    l22 = (c-l20.square()-l21.square()).clamp_min(RIDGE).sqrt()
    return l00,l10,l20,l11,l21,l22


def fit(kind, refs):
    """refs contains per-image features only. The reference order is the audited rank."""
    n = len(refs)
    assert n in (3,4,15,16)
    if kind == 'Near':
        return (torch.cat(refs).T.contiguous(),), dict(blocks_per_reference=len(refs[0]))
    if kind in DIRECTIONS:
        total = refs[0].clone()
        for value in refs[1:]:
            total.add_(value)
        return (total.div_(n),), {}
    v = torch.stack(refs)
    if kind in PAIRS:
        return _paired(v, kind == 'Wiener')
    if kind == 'MAD':
        center = _midpoint(v)
        scale = (MAD_SCALE*_midpoint((v-center).abs())).clamp_min(1/255)
        return (center,scale), {}
    mu = v.mean(0)
    if kind == 'Std':
        return (mu, (v-mu).square().sum(0)/(n-1)+RIDGE), {}
    if kind == 'Cov':
        return (mu,*_chol(v-mu)), {}
    assert kind in ('RGB','Y')
    return (mu,), {}


def predict(kind, query: Spectral, model):
    """Produce the map and optionally the row-major normal-bank match index."""
    if kind == 'Near':
        d, index = nearest(block_descriptors(query), model[0])
        return _tile(d,query.rgb.shape[-2:]), index
    delta = features(kind,query) - model[0]
    if kind in DIRECTIONS:
        out = delta.abs().sum(0)
    elif kind in PAIRS or kind == 'Y':
        out = delta.abs()
    elif kind == 'Cov':
        l00,l10,l20,l11,l21,l22 = model[1:]
        r,g,b = delta.unbind()
        x = r/l00
        y = (g-l10*x)/l11
        z = (b-l20*x-l21*y)/l22
        out = x.square()+y.square()+z.square()
    elif kind == 'Std':
        out = (delta.square()/model[1]).sum(0)
    elif kind == 'MAD':
        out = (delta/model[1]).norm(dim=0)
    else:
        assert kind == 'RGB'
        out = delta.norm(dim=0)
    return out,None


def leave_one_out(kind, frames, per_frame, uids):
    """No held-out contribution even to pair eligibility or covariance centering."""
    assert len(set(uids)) == len(uids) == len(frames) == len(per_frame) in (4,16)
    series = []
    for i, uid in enumerate(uids):
        model, check = fit(kind, per_frame[:i]+per_frame[i+1:])
        if kind in DIRECTIONS:
            # The held-out per-image feature is computed before any cross-image statistic.
            answer = (per_frame[i]-model[0]).abs().sum(0)
        else:
            answer, _ = predict(kind,frames[i],model)
        assert bool(torch.isfinite(answer).all()) and float(answer.min()) >= 0
        record = dict(uid=uid, train=uids[:i]+uids[i+1:], mean=float(answer.mean()),
                      top=float(image_score(answer)), **check)
        if kind in PAIRS or kind == 'Y':
            record['rmse'] = float(answer.square().mean().sqrt())
        if kind in PAIRS:
            mask = model[1]
            if check['fitted_pixels']:
                rest = per_frame[:i]+per_frame[i+1:]
                baseline = (frames[i].y - torch.stack(rest).mean(0)).abs()
                record['matched_rmse'] = float(answer[mask].square().mean().sqrt())
                record['matched_Y_rmse'] = float(baseline[mask].square().mean().sqrt())
            else:
                record['matched_rmse'] = record['matched_Y_rmse'] = None
        series.append(record)
        del model, answer
    return series
