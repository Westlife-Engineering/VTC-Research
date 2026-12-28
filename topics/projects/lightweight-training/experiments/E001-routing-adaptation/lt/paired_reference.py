"""One-shot U1. Change the normal reference slot only, with the same 16 inspection anchors."""
from __future__ import annotations

import torch

from .routes import _top, _bins, _means, route
from .routes_geometry import _input, _neighbors, _ring_affinity, _centers

POLICIES = ('pool', 'grid', 'aligned', 'offset', 'match', 'ring', 'shuffle', 'blur')


def greedy(quality):
    """Break equal scores by raster index. High-discrepancy queries get first pick."""
    assert quality.ndim==2 and 0<len(quality)<=quality.size(1) and torch.isfinite(quality).all()
    taken=set()
    selected=[]
    # At most i locations have been claimed before query i.
    order=quality.argsort(dim=1,descending=True,stable=True)[:,:len(quality)].tolist()
    for row in order:
        j=next(x for x in row if x not in taken)
        taken.add(j)
        selected.append(j)
    return selected


def affinity(routes,ordered,policy):
    """Match by worst of the four nearest-patch similarities, or by the outer ring."""
    q,r=_input(routes)
    if policy=='match':
        local=q.reshape(routes.n,4,-1)[ordered].flatten(0,1)
        return (local @ r.T).view(len(ordered),4,routes.n,4).amax(3).amin(1)
    assert policy=='ring'
    full=_ring_affinity(_centers(q),_centers(r),_neighbors(routes.hw,q.device))
    return full[ordered]


@torch.no_grad()
def slots(routes, name, k, ref_k):
    if routes.hw!=(16,16) or len(routes.refs)!=1 or k not in (16,64) or list(ref_k)!=[16]:
        raise ValueError('U1 requires one 448 reference and a 16 or 64 inspection budget')
    if not name.startswith('ref_') or name[4:] not in POLICIES:
        raise ValueError(name)
    policy=name[4:]
    query=routes.route('wide',k)
    if policy=='pool':
        return [route('pool',routes.refs[0],[],16),query]
    z=routes.refs[0]['z']
    cells=_bins(16,16,4,4)
    meta=dict(name=name,hw=list(routes.hw),k=16,diagnostic=policy in ('shuffle','blur'))
    with torch.autocast(device_type=z.device.type,enabled=False):
        if policy=='grid':
            # floor of each continuous 4x4 bin center, in original grid coordinates.
            anchors=[g[10] for g in cells]
        else:
            ordered=_top(routes.wide,16)
            assert set(ordered).issubset(query['idx'].tolist())
            meta['ordered_query']=ordered
            if policy=='offset':
                matched=[16*((i//16+8)%16)+(i%16+8)%16 for i in ordered]
            elif policy in ('match','ring'):
                scores=affinity(routes,ordered,policy)
                matched=greedy(scores)
                meta['quality']=scores[list(range(16)),matched].tolist()
                meta['collisions']=16-len(set(scores.argmax(1).tolist()))
            else:
                matched=ordered
            meta['ordered_support']=matched
            anchors=sorted(matched)
        assert len(set(anchors))==16 and min(anchors)>=0 and max(anchors)<256
        if policy=='blur':
            # Diagnostic only. Each anchor reads its own fixed coarse cell.
            sources=[list(cells[4*(i//64)+(i%16)//4]) for i in anchors]
            out=_means(z,sources)
        else:
            ids=anchors[8:]+anchors[:8] if policy=='shuffle' else anchors
            sources=[[j] for j in ids]
            out=z[ids]
        idx=torch.tensor(anchors,dtype=torch.long,device=z.device)
        assert out.shape==(16,z.shape[1]) and out.dtype==z.dtype
        return [dict(z=out,idx=idx,sources=sources,meta=meta),query]
