"""Estimate and remove common local mismatch in feature space with a leave-cell-out ring."""
from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from .routes import Routes, _top
from .routes_geometry import _input, _neighbors
from .routes_map import summarize


def _projection(gap, u, mean, variant="bounded"):
    """Remove only the component explained by a positive fraction of the local residual."""
    power = mean.square().sum(-1)
    aligned = (mean*u).sum(-1)
    if variant == "energy":
        gain = .5 * power
    else:
        alpha = (aligned / power.clamp_min(1e-8)).clamp_min(0)
        if variant == "bounded":
            alpha = alpha.clamp_max(1.)
        elif variant == "subtract":
            alpha = torch.ones_like(alpha)
        elif variant != "ray":
            raise ValueError(variant)
        gain = alpha*(aligned - .5*alpha*power)
    return (gap-gain).clamp_min(0.).amax(1)


def _maps(routes, controls=False):
    q, r = _input(routes)
    cosine, j = (q @ r.T).max(1)
    gap = (1-cosine).reshape(routes.n, 4)
    u = (q-r[j]).reshape(routes.n, 4, -1)
    ring = _neighbors(routes.hw, q.device)
    centers = u.mean(1)
    means = F.pad(centers, (0, 0, 0, 1))[ring].sum(1)/(ring != len(ring)).sum(1, keepdim=True)
    local = means[:, None, :]
    out = {"innovation": _projection(gap, u, local)}
    if controls:
        group = (centers.sum(0, keepdim=True)-centers)/(len(centers)-1)
        peers = (4*centers[:, None, :]-u)/3
        out.update(wide=gap.amax(1), energy=_projection(gap, u, local, "energy"),
                   subtract=_projection(gap, u, local, "subtract"),
                   ray=_projection(gap, u, local, "ray"),
                   shift_mean=_projection(gap, u, local.roll(128, 0)),
                   whole=_projection(gap, u, group[:, None, :]),
                   peers=_projection(gap, u, peers))
    return out


@torch.no_grad()
def innovation_evidence(routes):
    with torch.autocast(device_type=routes.z.device.type, enabled=False):
        field = _maps(routes)["innovation"]
        return summarize(field), field


@torch.no_grad()
def innovation_slot(routes, k):
    """Keep merger coordinates and original vectors. Map can still receive unmodified wide."""
    if k not in (16, 64):
        raise ValueError("expected 16 or 64 query tokens")
    scores = innovation_evidence(routes)[1].tolist()
    ids = sorted(_top(scores, k))
    idx = torch.tensor(ids, dtype=torch.long, device=routes.z.device)
    return dict(z=routes.z[idx], idx=idx, sources=[[i] for i in ids],
                meta=dict(name="innovation", k=k, hw=list(routes.hw), selected_innovation=[scores[i] for i in ids]))


@torch.no_grad()
def _collect(out):
    from .routes_map_extract import load, panel
    support = lru_cache(maxsize=120)(load)
    with (out.parent/"ring/maps.jsonl").open() as src, (out/"maps.jsonl").open("x") as stream:
        for i, (row, line) in enumerate(zip(panel(), src, strict=True)):
            record = json.loads(line)
            q, qid, qsha = load(row["view_id"], row["image_sha256"])
            r, rid, rsha = support(row["support_view_ids"][0], row["support_sha256s"][0])
            assert [record[k] for k in ("group", "query", "query_sha256", "support", "support_sha256")] == [
                row["group_id"], qid, qsha, rid, rsha]
            routes = Routes(q, [r])
            raw = _maps(routes, True)
            assert raw["wide"].tolist() == record["maps"]["wide"]
            if i % 64 == 0:
                assert torch.equal(raw["innovation"], innovation_evidence(routes)[1])
                print(i, support.cache_info(), flush=True)
            maps = {a:record["maps"][a] for a in ("global","knn4","geometry")}
            maps.update({a:v.tolist() for a,v in raw.items()})
            record["maps"] = maps
            stream.write(json.dumps(record, allow_nan=False, separators=(",", ":"))+"\n")
    print("complete", i+1, support.cache_info(), flush=True)


if __name__ == "__main__":
    import sys
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0)) <= 6
    _collect(Path(sys.argv[1]))
