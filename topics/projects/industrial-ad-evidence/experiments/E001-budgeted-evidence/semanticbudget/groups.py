"""OS. A 24-square grid split into 36 disjoint 4-square cells. Costs are 1, 4 or 16 rows."""
import numpy as np
from scipy.optimize import linear_sum_assignment

WIDTH = (1,4,16)
GROUPS = 36
ROWS = 144
LEVELS = np.repeat(np.arange(3),[16,16,4])
START = np.arange(576).reshape(24,24)
CELLS = START.reshape(6,4,6,4).transpose(0,2,1,3).reshape(36,4,4)


def bank():
    """A lookup table for each cell and state, plus source pixel indices."""
    result = []
    for side in (1,2,4):
        step = 4//side
        result.append(CELLS.reshape(36,side,step,side,step).transpose(0,1,3,2,4).reshape(36,side**2,step**2))
    return result


def spans(v):
    assert len(v)==GROUPS and all(k in (0,1,2) for k in v)
    b = bank()
    blocks = [g for i,k in enumerate(v) for g in b[k][i]]
    assert np.array_equal(np.sort(np.concatenate(blocks)),np.arange(576))
    return sorted(blocks,key=lambda z:z[0])


def allocation(gain,cost):
    """Maximize refinement utility minus coarsening risk at exactly 4/16 cells refined/coarsened."""
    assert gain.shape==cost.shape==(GROUPS,) and np.isfinite(gain).all() and np.isfinite(cost).all()
    values = np.stack((-cost,np.zeros(GROUPS),gain),axis=1)
    ix,q = linear_sum_assignment(-values[:,LEVELS])
    assert np.array_equal(ix,np.arange(GROUPS))
    v = LEVELS[q]
    assert len(spans(v))==ROWS
    return v


def counts(v):
    return sum(WIDTH[k] for k in v)
