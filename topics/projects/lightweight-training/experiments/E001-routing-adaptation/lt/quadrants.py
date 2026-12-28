"""V1. Four spatially protected inspection anchors. No change to token count or coordinates."""
import math

import torch
from torch.nn import functional as F

FEATURES = ('v_peak', 'v_rolled', 'v_ref', 'v_center', 'v_delta', 'v_merger', 'v_constant')


def select(pair, k):
    from .routes import _top
    if pair.hw != (16, 16) or len(pair.refs) != 1 or not 4 <= k <= pair.n:
        raise ValueError('V1 requires a single 448 support and at least four anchors')
    scores = pair.wide
    ranked = _top(scores, pair.n)
    regions = {}
    for i in ranked:
        regions.setdefault(2 * (i // 128) + (i % 16) // 8, i)
    keep = [regions[j] for j in range(4)]
    order = keep + [i for i in ranked if i not in keep][:k - 4]
    moved = 4 - len(set(keep).intersection(ranked[:k]))
    assert len(set(order)) == k and len(set(order) - set(ranked[:k])) == moved
    return order, dict(peaks=keep, promoted=moved)


@torch.no_grad()
def content(pair, slot, feature):
    """Mask plus four RMS-normalized observations in their original image positions."""
    if feature not in FEATURES or slot['meta']['name'] != 'quad':
        raise ValueError('V1 requires four protected positions')
    idx = slot['idx']
    meta = slot['meta']
    anchors = torch.tensor(meta['peaks'], device=idx.device)
    positions = torch.searchsorted(idx, anchors)
    assert torch.equal(idx[positions], anchors) and len(set(meta['peaks'])) == 4
    q, r = pair.q['h16'].float(), pair.refs[0]['h16'].float()
    assert q.shape == r.shape == (256,4,1280)
    query = F.normalize(q[anchors],dim=-1)
    support = F.normalize(r.flatten(0,1),dim=-1)
    sim = query.flatten(0,1) @ support.T
    nearest, match = sim.view(4,4,-1).max(-1)
    child = nearest.argmin(-1)
    at = torch.arange(4,device=idx.device)
    best = match[at,child]
    peak = query[at,child]
    ref = support[best]
    meta.update(children=child.tolist(), matched_children=best.tolist())
    data = peak
    if feature == 'v_rolled':
        data = peak.roll(2,0)
    if feature == 'v_constant':
        data = torch.ones_like(peak)
    if feature == 'v_ref':
        data = ref
    if feature == 'v_delta':
        data = peak - ref
    if feature == 'v_center':
        from .regions import _grid
        data = peak - F.normalize(q.flatten(0,1)[_grid(idx.device)],dim=-1).mean(1)
    if feature == 'v_merger':
        data = pair.z[anchors].float()
    out = data.new_zeros((len(idx), 1 + data.shape[1]))
    out[positions,0] = 1
    out[positions,1:] = F.normalize(data, dim=-1) * math.sqrt(data.shape[-1])
    return out

@torch.no_grad()
def perturb(slot, policy):
    """V1 inference only. Preserve map, selection, and spatial anchors."""
    extra, meta = slot['extra'], slot['meta']
    if meta.get('name')!='quad' or meta.get('evidence') not in FEATURES:
        raise ValueError('requires trained regional content')
    peaks = torch.as_tensor(meta['peaks'],device=extra.device)
    idx = torch.searchsorted(slot['idx'],peaks)
    assert len(idx)==4 and torch.equal(slot['idx'][idx],peaks)
    assert extra[idx,8].eq(1).all() and extra[:,8].sum()==4
    order = dict(flip_x=[1,0,3,2], flip_y=[2,3,0,1])
    changed = extra.clone()
    if policy=='off':
        # Gate the whole branch, including the hidden-layer bias.
        changed[:,8]=0
    elif policy in order:
        changed[idx,9:] = extra[idx[order[policy]],9:]
    elif policy=='uniform':
        changed[idx,9:] = extra[idx,9:].mean(dim=0,keepdim=True)
    else:
        raise ValueError(policy)
    assert torch.equal(changed[:,:8],extra[:,:8])
    slot['extra']=changed
    meta.update(content_control=policy,content_source=order.get(policy))
    return slot
