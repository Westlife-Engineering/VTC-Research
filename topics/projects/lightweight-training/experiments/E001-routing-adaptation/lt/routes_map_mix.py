"""Exploratory second pass: multiple plausible reference correspondences."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .routes_map import _cell, _similarity, summarize


def _mix_maps(routes):
    if len(routes.refs) != 1:
        raise ValueError("single support required")
    q, r = routes.q["h16"], routes.refs[0]["h16"]
    query, ref = _similarity(q), _similarity(r)
    sim = query @ ref.T
    yield "wide", _cell(1 - sim.amax(1))
    # Stable sorting makes candidate identity deterministic across exact ties.
    pos = sim.argsort(dim=1, descending=True, stable=True)[:, :4]
    cosine = sim.gather(1, pos)
    yield "knn4", _cell(1 - cosine.mean(1))
    v = ref[pos]
    center = v.mean(1)
    best = cosine[:, :1]
    # Project onto each arc from the nearest normal patch to an alternative.
    # c is the cosine between endpoints. Projection outside the arc returns
    # the nearest endpoint (best). Collinear candidates have no interior.
    c = (v[:, :1] * v[:, 1:]).sum(2).clamp(-1, 1)
    alt = cosine[:, 1:]
    num = alt - best*c
    den = 1 - c.square()
    within = (num > 0) & (best > alt*c) & (den > 1e-6)
    projected = (best.square() + num.square()/den.clamp_min(1e-6)).sqrt().clamp_max(1)
    projected = torch.where(within, projected, best).amax(1)
    yield "arc", _cell(1 - projected)
    clustered = (query * F.normalize(center, dim=1)).sum(1)
    yield "centroid", _cell(1 - torch.maximum(clustered, best[:, 0]))
    # Normalize the unexplained distance by the combined discrepancy and
    # reference dispersion to account for ambiguity among plausible matches.
    dispersion = (1 - center.norm(dim=-1)).clamp_min(0)
    gap = (1 - best[:, 0]).clamp_min(0)
    yield "dispersion", _cell(gap / (gap + dispersion).clamp_min(1e-6))
    # Matched control for a global shift in per-channel means.
    adjust = F.normalize(query + (ref.mean(0) - query.mean(0)), dim=-1)
    yield "shift", _cell(1 - (adjust @ ref.T).amax(1))


@torch.no_grad()
def mix_evidence(routes, name="arc"):
    with torch.autocast(device_type=routes.z.device.type, enabled=False):
        for key, field in _mix_maps(routes):
            if key == name:
                return summarize(field), field
    raise ValueError(f"unknown mixture map {name}")


@torch.no_grad()
def mix_maps(routes):
    with torch.autocast(device_type=routes.z.device.type, enabled=False):
        return dict(_mix_maps(routes))
