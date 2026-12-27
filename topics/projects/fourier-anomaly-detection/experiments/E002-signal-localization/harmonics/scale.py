"""Matched spatial control. Estimate the normal reproducibility of the K16Near winner."""
from __future__ import annotations

from hashlib import sha256
import numpy as np
import torch

from expansion.bank import nearest
from signalops.relational import _tile, block_descriptors
from signalops.spectral import EPS
from .blocks import _top

NAMES = ['K16NearScale','K16NearScaleShift','K16NearScaleOnly','K16NearScaleReverse','K16NearScaleRoll']
SPECS = {name:dict(k=16,controls=['K16Near']+(NAMES[1:] if name==NAMES[0] else []),
              setup=dict(version='winner_scale_v1',method=name,
                  matching='K16Near exact 10D, rank then raster; FP32',
                  scale='median of closest distances to each other reference, excluding held-out group',
                  even='arithmetic midpoint',shift={'K16NearScaleRoll':'roll scale in the query grid after matching',
                  'K16NearScaleShift':'roll scale within each reference before gathering'}.get(name),
                  roll='floor(half grid) in y and x',
                  eps=EPS, readout={'K16NearScaleOnly':'s','K16NearScaleReverse':'max(training scales)-s'}
                          .get(name,'d/max(d+s,eps)'))) for name in NAMES}


def features(q):
    assert q.rgb.dtype==torch.float32 and q.rgb.shape[0]==3
    assert not q.rgb.is_cuda or (not torch.backends.cuda.matmul.allow_tf32 and not torch.is_autocast_enabled())
    return block_descriptors(q)


@torch.no_grad()
def distances(refs):
    """[i,j,y,x] is the closest distance from block (y,x) in i to image j. Never use i==j."""
    k = len(refs)
    assert k in (15,16) and all(r.shape==refs[0].shape and r.dtype==torch.float32 for r in refs)
    n,m,d = refs[0].shape
    assert d==10
    result = refs[0].new_zeros((k,k,n,m))
    # One exact search per directed image pair. The temporary workspace is independent of k.
    for j,r in enumerate(refs):
        target = r.view(-1,d).T.contiguous()
        for i,q in enumerate(refs):
            if i!=j:
                result[i,j].copy_(nearest(q,target)[0])
    return result


def fit(refs,table,omit=None):
    """Exclude a held-out group on *both* axes before computing the target scale."""
    k = len(refs)
    assert omit is None or k==16 and omit in range(k)
    assert table.shape==(k,k,*refs[0].shape[:2]) and table.dtype==torch.float32
    ids = [i for i in range(k) if i!=omit]
    assert len(ids) in (15,16)
    desc = torch.cat([refs[i].view(-1,10) for i in ids]).T.contiguous()
    rows = torch.stack([table[i,[j for j in ids if j!=i]] for i in ids])
    sorted_ = rows.sort(dim=1).values
    scale = sorted_[:,7] if len(ids)==16 else (sorted_[:,6]+sorted_[:,7])*.5
    return desc,scale.contiguous()


def normalize(d,s):
    return d/(d+s).clamp_min(EPS)


def diagnostics(d,s,shift,index):
    ratio = normalize(d,s).cpu().numpy().ravel()
    d,s,shift = [v.cpu().numpy().astype(np.float64).ravel() for v in (d,s,shift)]
    assert np.isfinite([d,s,shift]).all()
    idx = index.cpu().numpy().astype('<i4',copy=False)
    focus = _top(d)
    norm_focus = _top(ratio)
    corr = float(np.corrcoef(d,s)[0,1]) if min(d.std(),s.std())>0 else None
    return dict(nearest_sha256=sha256(idx.tobytes()).hexdigest(),blocks=len(d),
        queries_exact=int((d==0).sum()),scale_zero=int((s==0).sum()),both_zero=int(((d+s)==0).sum()),
        saturation=int((ratio==1).sum()),rounding_rate=float(((ratio==1)&(s>0)).mean()),
        floor_rate=float((d+s<EPS).mean()),weak_scale_rate=float((s<=EPS).mean()),
        norm_top_weak_scale=float(norm_focus@(s<=EPS)),norm_top_scale=float(norm_focus@s),
        norm_top_d=float(norm_focus@d),norm_top_sat=float(norm_focus@(ratio==1)),
        distance_mean=float(d.mean()),scale_mean=float(s.mean()),
        shifted_mean=float(shift.mean()),scale_on_top=float(focus@s),shifted_on_top=float(focus@shift),
        scale_delta_top=float(focus@s-s.mean()),corr=corr)


@torch.no_grad()
def compute(names,q,model,*,audit=True):
    assert names and len(set(names))==len(names) and set(names)<=set(SPECS)
    features_all,scale = model
    query = features(q)
    ny,nx,_ = query.shape
    assert scale.shape in ((16,ny,nx),(15,ny,nx)) and features_all.shape==(10,scale.numel())
    d,index = nearest(query,features_all)
    idx = index.long()
    s = scale.flatten()[idx]
    shift = None
    if audit or 'K16NearScaleShift' in names:
        shift = scale.roll((ny//2,nx//2),dims=(1,2)).flatten()[idx]
    maps = {}
    for name in names:
        if name=='K16NearScaleOnly':
            value = s
        elif name=='K16NearScaleReverse':
            value = scale.amax()-s
        elif name=='K16NearScaleRoll':
            value = normalize(d,s.roll((ny//2,nx//2),dims=(0,1)))
        else:
            value = normalize(d,shift if name=='K16NearScaleShift' else s)
        maps[name] = _tile(value,q.rgb.shape[-2:]).contiguous()
    return maps,diagnostics(d,s,shift,index) if audit else {}
