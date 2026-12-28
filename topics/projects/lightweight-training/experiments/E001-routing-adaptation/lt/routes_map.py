"""Single-support evidence from block 16, with no labels or fitted parameters."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def _directed(sim):
    """For each patch, return the distance to its best local match and the index."""
    value, index = sim.max(dim=1)
    return 1 - value, index


def _cell(patches):
    return patches.reshape(-1, 4).amax(1)


def _similarity(x):
    return F.normalize(x.float().flatten(0, 1), dim=-1)


def _maps(routes):
    if len(routes.refs) != 1:
        raise ValueError("single-support comparison required")
    q, r = routes.q["h16"], routes.refs[0]["h16"]
    if q.ndim != 3 or q.shape[:2] != (routes.n, 4) or q.shape != r.shape:
        raise ValueError("expected aligned h16[N,4,C]")
    query, ref = _similarity(q), _similarity(r)
    sim = query @ ref.T
    yield "wide", _cell(1 - sim.amax(1))
    yield "wide_reverse", _cell(1 - sim.amax(0))
    sim.view(routes.n, 4, routes.n, 4).masked_fill_(routes.far[:, None, :, None], -torch.inf)
    f, match = _directed(sim)
    b, rev_match = _directed(sim.T)
    forward, backward = _cell(f), _cell(b)
    yield "global", forward
    yield "reverse", backward
    yield "symmetric", (forward + backward) / 2
    # If a reference patch also finds no better match in the query, this is a
    # shared discrepancy. Remove it to isolate directional, unexplained changes.
    excess = _cell(f - b[match])
    missing = _cell(b - f[rev_match])
    yield "excess", excess
    yield "missing", missing
    yield "bilateral", torch.maximum(excess, missing)
    yield "blend", torch.maximum((forward + excess)/2, (backward + missing)/2)
    # A single-image control: rare appearance within the query, no supports.
    self_sim = query @ query.T
    self_sim.fill_diagonal_(-torch.inf)
    yield "rarity", _cell(1 - self_sim.amax(1))


def summarize(evidence):
    """Return a scalar score without reordering the spatial tensor."""
    return evidence.topk(2).values.mean()


@torch.no_grad()
def spatial_evidence(routes, name="bilateral"):
    """Return (scalar tensor, raster-ordered [N] tensor) on the input device."""
    with torch.autocast(device_type=routes.z.device.type, enabled=False):
        for key, field in _maps(routes):
            if key == name:
                return summarize(field), field
    raise ValueError(f"unknown evidence map {name}")


@torch.no_grad()
def all_maps(routes):
    with torch.autocast(device_type=routes.z.device.type, enabled=False):
        return dict(_maps(routes))
