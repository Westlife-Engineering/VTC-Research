"""Content-only selection variants. Each emits an ordered subset of the original query grid."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from .features import TAPS
from .signals import random_control, topk_stable

FUSION = ("agree", "disperse", "randhalf", "grid24")
TAILS = ("lowest", "filler", "perimeter", "texture")


def stable_rank(a):
    # One-based increasing percentiles. A larger deviation is a stronger vote.
    order = a.float().argsort(descending=True,stable=True)
    r = torch.empty_like(a,dtype=torch.float)
    r[order] = torch.arange(len(a),0,-1,device=a.device).float() / len(a)
    return r


def agree(x):
    return (stable_rank(x["dev"][TAPS.index(16)])*stable_rank(x["dev"][TAPS.index(24)])).sqrt()


def separated(score, z):
    # Preserve the first 12. Penalize redundant evidence only in their immediate spatial vicinity.
    selected = topk_stable(score,12)
    cells = torch.arange(len(score),device=score.device)
    y,x = cells//24, cells%24
    unit = F.normalize(z.float())
    penalty = torch.zeros_like(score)
    last = selected.copy()
    while len(selected) < 24:
        between = torch.maximum((y[last,None]-y).abs(),(x[last,None]-x).abs()) <= 1
        sims = unit[last] @ unit.T
        penalty = torch.maximum(penalty,(sims*between).amax(0).clamp(0,1))
        value = score*(1-penalty)
        value[selected] = -1
        idx = int(value.argmax())
        selected.append(idx)
        last = [idx]
    return selected


def choose(mode,x,seed):
    d = x["dev"][TAPS.index(24)]
    z = x["z"]
    if mode in FUSION:
        signal = agree(x)
        top = topk_stable(signal,24)
        if mode == "grid24":
            result = [(y*4+1)*24+(xpos*6+2) for y in range(6) for xpos in range(4)]
        elif mode == "agree":
            result = top
        elif mode == "randhalf":
            result = top[:12]+random_control(seed, "agree-12", 576,top[:12],12)
        elif mode == "disperse":
            result = separated(signal,z)
    elif mode in TAILS:
        # Keep the same four anchors at the top of the layer-24 ranking.
        first = topk_stable(d,4)
        if mode == "filler":
            tail = random_control(seed,"top4-tail",576,first,20)
        else:
            cells = torch.arange(576,device=z.device)
            y,xx = cells//24, cells%24
            dist = torch.maximum((y[first,None]-y).abs(), (xx[first,None]-xx).abs())
            if mode=="lowest":
                merit = -d
            elif mode=="perimeter":
                # Among cells in the nearest ring, take high deviations first.
                merit = -dist.amin(0).float()+stable_rank(d)*.5
            elif mode=="texture":
                # Witnesses of look-alike surfaces away from the suspect.
                u=F.normalize(z.float())
                merit=(u[first] @ u.T).masked_fill(dist<=1,-2.).amax(0)
                merit[dist.amin(0)<=1] = -2.
            score = merit.clone()
            score[first] = -3. if mode != "lowest" else -4.
            if mode=="perimeter":
                score[first] = -100.
            tail = topk_stable(score,20)
        result = first+tail
    else:
        raise KeyError(mode)
    assert len(set(result))==len(result)==24 and 0<=min(result)<=max(result)<576
    return torch.tensor(sorted(result),device=z.device)
