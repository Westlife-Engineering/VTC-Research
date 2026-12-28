"""One-support correspondence from a masked ring of oriented neighbors, before any labels."""
from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .routes import _top
from .routes_map import _similarity, summarize


@lru_cache(maxsize=8)
def _neighbors(hw, device):
    h, w = hw
    indices = torch.arange(h*w).reshape(h, w)
    padded = F.pad(indices, (1, 1, 1, 1), value=h*w)
    ring = torch.stack([padded[y:y+h, x:x+w] for y in range(3) for x in range(3)
                        if (y, x) != (1, 1)], dim=2).reshape(-1, 8)
    return ring.to(device)


def _ring_affinity(q, r, ring):
    """Cosine of concatenated context, excluding the center and zero-filling image borders."""
    affinity = F.pad(q @ r.T, (0, 1, 0, 1))
    agreement = affinity[ring[:, None, :], ring[None, :, :]].sum(2)
    count = (ring != len(ring)).sum(1).float().sqrt()
    return agreement / (count[:, None]*count[None, :])


def _nearest(affinity):
    quality, match = affinity.max(1)
    mutual = affinity.argmax(0)[match] == torch.arange(len(match), device=match.device)
    return match, quality.clamp(0, 1), mutual.float()


def _cost(routes, patch_cost, match):
    invalid = routes.far.index_select(0, match)
    return patch_cost.masked_fill(invalid[:, None, :], torch.inf).amin(2).amax(1)


def _input(routes):
    if len(routes.refs) != 1 or routes.hw != (16, 16):
        raise ValueError("single reference and 448 square required")
    q = routes.q["h16"]
    r = routes.refs[0]["h16"]
    if q.shape != r.shape or q.shape[:2] != (256, 4) or q.ndim != 3 or q.device != r.device:
        raise ValueError("unaligned h16")
    return _similarity(q), _similarity(r)


def _centers(x):
    return F.normalize(x.reshape(-1, 4, x.size(-1)).mean(1), dim=1)


def _geometry(routes, controls):
    q, r = _input(routes)
    sim = q @ r.T
    costs = 1 - sim.reshape(256, 4, 256, 4).amax(3)
    wide = costs.amin(2).amax(1)
    x, y = map(_centers, (q, r))
    ring = _neighbors(routes.hw, q.device)
    match, strength, mutual = _nearest(_ring_affinity(x, y, ring))
    aligned = _cost(routes, costs, match)
    out = dict(geometry=wide + strength*mutual*(aligned-wide))
    if controls:
        out.update(wide=wide, knn4=(1-sim.topk(4, dim=1).values.mean(1)).view(256, 4).amax(1),
                   hard=aligned, one_way=wide + strength*(aligned-wide))
        out["global"] = _cost(routes, costs, torch.arange(256, device=q.device))
        out["shift"] = wide + (strength*mutual).roll(128)*(_cost(routes, costs, match.roll(128))-wide)
        def average(h):
            return F.normalize(F.pad(h, (0, 0, 0, 1))[ring].sum(1), dim=1)
        for name, affinity in (("bag", average(x) @ average(y).T), ("center", x @ y.T)):
            j, s, m = _nearest(affinity)
            out[name] = wide + s*m*(_cost(routes, costs, j)-wide)
    return out


@torch.no_grad()
def geometry_evidence(routes):
    """Use only a single query and its assigned reference. Return confidence and raster map."""
    with torch.autocast(device_type=routes.z.device.type, enabled=False):
        field = _geometry(routes, False)["geometry"]
        return summarize(field), field


@torch.no_grad()
def geometry_slot(routes, k):
    """Original vectors and coordinates. Wide stays available for a matched map readout."""
    if k not in (16, 64):
        raise ValueError("expected 16 or 64 query tokens")
    _, field = geometry_evidence(routes)
    scores = field.tolist()
    ids = sorted(_top(scores, k))
    idx = torch.tensor(ids, dtype=torch.long, device=routes.z.device)
    return dict(z=routes.z[idx], idx=idx, sources=[[i] for i in ids],
                meta=dict(name="geometry", k=k, hw=list(routes.hw), selected_geometry=[scores[i] for i in ids]))


@torch.no_grad()
def _collect(out):
    from .routes import Routes
    from .routes_map_extract import load, panel
    from .routes_map_mix import mix_evidence
    support = lru_cache(maxsize=120)(load)
    with (out/"maps.jsonl").open("x") as stream:
        for i, row in enumerate(panel()):
            q, qid, qhash = load(row["view_id"], row["image_sha256"])
            r, rid, rhash = support(row["support_view_ids"][0], row["support_sha256s"][0])
            pair = Routes(q, [r])
            maps = _geometry(pair, True)
            if i % 64 == 0:
                assert maps["wide"].tolist() == pair.wide and maps["global"].tolist() == pair.deviation
                assert torch.equal(maps["knn4"], mix_evidence(pair, "knn4")[1])
                assert torch.equal(maps["geometry"], geometry_evidence(pair)[1])
                print(i, support.cache_info(), flush=True)
            data = dict(group=row["group_id"], query=qid, query_sha256=qhash,
                        support=rid, support_sha256=rhash, maps={a: x.tolist() for a, x in maps.items()})
            stream.write(json.dumps(data, allow_nan=False, separators=(",", ":"))+"\n")
    print("complete", i+1, support.cache_info(), flush=True)


if __name__ == "__main__":
    import sys
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0)) <= 6
    _collect(Path(sys.argv[1]))
