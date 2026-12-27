"""OS02. Matched layouts at the penultimate layer and after the nonlinear language projector."""
import numpy as np

from semanticbudget.groups import spans
from semanticbudget.layout import ALL

FORMS = ("label","linked")
KEYS = tuple(t+str(j) for t in FORMS for j in (0,1))
LIMIT = 6
POST = ("full","uniform","semantic","foreign","visual","scatter","random","replay","replay_foreign","replay_visual","amplify")
PRE = ("uniform","semantic","foreign","replay")
ARMS = (*POST,*("pre_"+s for s in PRE))


def route(levels,arm):
    return levels[ALL.index(arm.removeprefix("pre_"))]


def pool(rows,levels):
    """Mean all constituents before rounding. Emit one row per cluster in first-member raster order."""
    import torch
    b = spans(levels)
    assert rows.shape[0]==576
    if len(b)==576:
        return rows
    y = rows.new_empty((len(b),rows.shape[1]))
    covered = 0
    for k in (1,4,16):
        group = [(i,g) for i,g in enumerate(b) if len(g)==k]
        if not group:
            continue
        j,g = zip(*group,strict=True)
        ix = torch.as_tensor(np.stack(g),device=rows.device)
        y[torch.as_tensor(j,device=rows.device)] = rows[ix].float().mean(1).to(rows.dtype)
        covered += len(j)
    assert covered==len(b)
    return y
