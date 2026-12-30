"""V9. A bottleneck assignment for four subrows sharing a local support image."""
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F

from .inc_fuse import require
from .signals import near_mask

GROUPS = tuple((k,tuple(combinations(range(4),k))) for k in (2,3,4))


def bottleneck(dist):
    """Minimax injective distance. A threshold works iff every row subset has enough neighbours."""
    require(dist.ndim==3 and dist.shape[1]==4 and dist.shape[2]>=4 and not np.isnan(dist).any(),"distance shape")
    solo = dist.min(2).max(1)
    value = solo.copy()
    for k,subsets in GROUPS:
        for rows in subsets:
            best = dist[:,rows[0]]
            for j in rows[1:]:
                best = np.minimum(best,dist[:,j])
            candidates = np.partition(best,k-1,axis=1)[:,k-1]
            value = np.maximum(value,candidates)
    require(np.isfinite(value).all() and (value>=solo).all(),"insufficient distinct columns")
    return solo,value


def rotate(dist):
    """Permute the support subrow names separately per query row within every candidate cell."""
    require(dist.shape[2]%4==0,"cell width")
    z = dist.reshape(len(dist),4,-1,4)
    return np.stack([np.roll(z[:,j],j,axis=-1) for j in range(4)],axis=1).reshape(dist.shape)


def columns():
    mask = near_mask((24,24)).numpy()
    ids = np.full((576,9),576,dtype=np.int64)
    for j,row in enumerate(mask):
        a = np.flatnonzero(row)
        require(len(a) in (4,6,9) and j in a,"grid")
        ids[j,:len(a)] = a
    return torch.from_numpy(ids)


def unit(x):
    require(x.shape==(576,4,1280) and x.dtype==torch.bfloat16 and x.device.type=="cpu","H16 layout")
    y = F.normalize(x.float(),dim=-1)
    require(torch.all((y.norm(dim=-1)-1).abs()<1.e-5),"invalid subrow")
    return y


def lookup(normal,ids):
    safe = ids.clamp_max(575)
    return normal[safe].reshape(576,36,1280).transpose(1,2)


def score(query,reference,ids):
    raw = torch.bmm(query,reference)
    invalid = (ids==576).repeat_interleave(4,dim=1)
    dist = (1-raw.masked_fill(invalid[:,None,:],-torch.inf)).numpy()
    regular,true = bottleneck(dist)
    blind,placebo = bottleneck(rotate(dist))
    require(np.array_equal(regular,blind) and regular.min()>=-.0001 and max(true.max(),placebo.max())<=2.0001,
            "shuffled treatment")
    return dict(replay=regular,unique=true,shuffle=placebo)
