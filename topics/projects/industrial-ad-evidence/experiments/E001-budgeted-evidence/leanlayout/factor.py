"""OV02. Two ways to remove one source of contrast in an OV01 pair."""
import numpy as np
import torch
from semanticbudget.groups import CELLS,spans
from semanticbudget.joint import pool

TYPES = ("joint","density","detail")
MODES = ("target","neutral")
TILE = np.empty(576,dtype=np.int64)
TILE[CELLS.reshape(-1)] = np.repeat(np.arange(36),16)


def variants(rows,levels):
    """A row can represent 1, 4 or 16 sites. Keep density alone or restore equal coverage."""
    assert rows.ndim==2 and len(rows)==576
    blocks = spans(levels)
    anchor = np.array([u[0] for u in blocks])
    pos = torch.as_tensor(anchor,device=rows.device)
    inverse = np.empty(576,dtype=np.int64)
    for j,b in enumerate(blocks):
        assert (TILE[b]==TILE[b[0]]).all()
        inverse[b] = j
    assert len(blocks)==144 and np.array_equal(inverse[anchor],np.arange(144))
    actual = pool(rows,levels)
    means = pool(rows,np.zeros(36,dtype=np.int64))
    flat = means[torch.as_tensor(TILE[anchor],device=rows.device)]
    expanded = actual[torch.as_tensor(inverse,device=rows.device)]
    dense = torch.arange(576,device=rows.device)
    assert torch.equal(actual,expanded[pos])
    assert torch.equal(flat[torch.as_tensor(inverse,device=rows.device)],means[torch.as_tensor(TILE,device=rows.device)])
    assert actual.shape==flat.shape and expanded.shape==rows.shape
    return dict(joint=(actual,pos),density=(flat,pos),detail=(expanded,dense))


def generate(rows,layouts,factor):
    for j,lev in layouts.items():
        if factor:
            for label,(u,ix) in variants(rows,lev).items():
                yield f"{j}.{label}",u,ix
        else:
            ix = torch.tensor([b[0] for b in spans(lev)],device=rows.device)
            yield j,pool(rows,lev),ix
