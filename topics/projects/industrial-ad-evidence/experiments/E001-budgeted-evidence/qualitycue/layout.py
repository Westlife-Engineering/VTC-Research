"""OZ. Swap local fidelity while holding all 49 coordinates and row counts fixed."""
import torch

from batchcode.read import spans
from reallocateqa.measure import pooling

SIDES = ("left","right")
MODES = ("mean","sample")


def schedule(xy,visual):
    pieces = spans(xy,"both")
    (detail,repeat),idx,area = pooling(visual,pieces)
    local = (area == 1).nonzero().flatten()
    assert len(local)==8
    assert torch.equal(repeat[area!=1],detail[area!=1])
    result = dict(full=(visual,torch.arange(196,device=visual.device)),both=(detail,idx))
    for fine in range(2):
        # Split by horizontal image coordinate, never by output rank.
        low = local[(idx[local]%14 < 7) == bool(fine)]
        x,y = xy[1-fine]
        assert idx[low].tolist()==[14*j+i for j in (y-1,y) for i in (x-1,x)]
        for mode in MODES:
            v = detail.clone()
            v[low] = repeat[low] if mode=="mean" else detail[low[0]]
            assert torch.equal(v[low],v[low[:1]].expand(4,-1))
            result[mode+str(fine)] = (v,idx)
    return result


def reverse_slots(idx,xy):
    slots = []
    for x,y in xy:
        slots.append([idx.tolist().index(14*j+i) for j in (y-1,y) for i in (x-1,x)])
    left,right = slots
    order = torch.arange(len(idx),device=idx.device)
    order[left+right] = order[right+left]
    assert torch.equal(order[order],torch.arange(len(idx),device=idx.device))
    return order


def layouts(stage,xy,visual):
    all_arms = schedule(xy,visual)
    if stage=="pilot":
        return all_arms
    out = {k:v for k,v in all_arms.items() if k.startswith("mean")}
    if stage=="cue":
        return out
    assert stage=="swap"
    out.update({k:all_arms[k] for k in ("both","full")})
    order = reverse_slots(out["both"][1],xy)
    for k,(v,ix) in list(out.items()):
        if k!="full":
            out["swap_"+k] = (v[order],ix[order])
    return out
