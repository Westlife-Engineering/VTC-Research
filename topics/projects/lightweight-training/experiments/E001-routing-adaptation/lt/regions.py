"""Four query regions from one support, no labels, questions, boxes or product metadata."""
from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F


def _unit(x):
    return F.normalize(x.float(), dim=-1)


def _grid(device):
    # Qwen spatial merger operates on ordered 2x2 groups. Keep all four children together.
    cells = torch.arange(256, device=device).view(2, 8, 2, 8).transpose(1, 2).reshape(4, 64)
    return (4*cells[:, :, None] + torch.arange(4, device=device)).reshape(4, 256)


def _neighbors(cells):
    """Valid eight-neighbor mean indexed at each merger cell."""
    x = cells.T.reshape(1, -1, 16, 16)
    def total(t):
        return F.avg_pool2d(t, 3, stride=1, padding=1, divisor_override=1) - t
    return (total(x)/total(torch.ones_like(x[:, :1]))).flatten(2)[0].T


def _select(distance, ids):
    order = torch.argsort(distance[ids], descending=True, stable=True)
    top = ids.gather(1, order[:, :17])
    excess = (distance[top[:, :16]] - distance[top[:, 16:]]).clamp_min(0)
    mass = excess.sum(1, keepdim=True)
    return top[:, :16], torch.where(mass > 1e-8, excess / mass.clamp_min(1e-8), 1./16)


def _shape(d, reverse, ids, top, w, delta, center, common):
    """Magnitude and shape, deliberately omitting channel identity and absolute position."""
    def agg(x):
        return (w*x).sum(1)
    cell = top // 4
    xy = torch.stack((cell // 16, cell % 16), dim=-1).float()
    dx, dy = (xy-(w[:, :, None]*xy).sum(1, keepdim=True)).unbind(2)
    xx, yy, xy = agg(dx*dx), agg(dy*dy), agg(dx*dy)
    rad = xx+yy
    shape = [d[top[:, 0]], d[top[:, 3]], d[top[:, 15]], agg(d[top]),
             d[ids].mean(1), d[ids].std(1), reverse[ids].amax(1), reverse[ids].mean(1),
             rad, ((xx-yy).square()+4*xy.square()).sqrt()/(rad+1e-6),
             w.square().sum(1), agg((cell == cell[:, :1]).float()),
             agg((xy_diff(cell) <= 1).float()),
             center.norm(dim=1), common.norm(dim=1), (center*common).sum(1),
             agg((_unit(delta)*_unit(center[:, None])).sum(2))]
    return torch.stack(shape, dim=1)


def xy_diff(cell):
    return torch.maximum((cell//16-cell[:, :1]//16).abs(), (cell%16-cell[:, :1]%16).abs())


@torch.no_grad()
def region_parts(pair):
    """All ablation blocks in TL, TR, BL, BR order. No learned transforms."""
    if len(pair.refs) != 1 or pair.hw != (16,16):
        raise ValueError("requires 448 square, one support")
    a, b = pair.q, pair.refs[0]
    if a["h16"].shape != b["h16"].shape or a["h16"].shape[:2] != (256, 4):
        raise ValueError("bad h16 shapes")
    with torch.autocast(device_type=a["z"].device.type, enabled=False):
        q, r = (_unit(t["h16"]).flatten(0, 1) for t in (a,b))
        ids = _grid(q.device)
        sim = q @ r.T
        match, j = sim.max(1)
        d = 1-match
        top, w = _select(d, ids)
        def pool(x):
            return (w[:, :, None]*x).sum(1)
        p = top[:, 0]
        selected, ref = q[top], r[j[top]]
        delta = selected-ref
        u = pool(delta)
        mean_q = q.reshape(256, 4, -1).mean(1)
        mean_r = r[j].reshape(256, 4, -1).mean(1)
        context = pool(_neighbors(mean_q)[top//4])
        common = pool(_neighbors(mean_q-mean_r)[top//4])
        z = _unit(a["z"])
        shape = _shape(d, 1-sim.amax(0), ids, top, w, delta, u, common)
        return dict(peak=d[p, None], shape=shape, h_peak=q[p], diff_peak=q[p]-r[j[p]],
                    z_peak=z[p//4], z_pool=pool(z[top//4]), z_mean=z[ids[:, ::4]//4].mean(1),
                    mean=q[ids].mean(1), support=r[ids].mean(1), query=pool(selected),
                    ref=pool(ref), diff=u, absolute=pool(delta.abs()), common=common,
                    local=u-common, self_diff=pool(selected)-context,
                    shifted=pool(selected-r[(j[top]+512)%1024]))


def _extract(out):
    from .routes import Routes
    from .routes_map_extract import load, panel
    support = lru_cache(maxsize=8)(load)
    data = {}
    with (out/"ids.jsonl").open("x") as ids:
        for i,row in enumerate(panel()):
            q, qid, qsha = load(row["view_id"], row["image_sha256"])
            r, rid, rsha = support(row["support_view_ids"][0], row["support_sha256s"][0])
            pair = Routes(q, [r])
            parts = region_parts(pair)
            for name, x in parts.items():
                assert x.shape[0] == 4 and torch.isfinite(x).all()
                if i == 0:
                    data[name] = torch.empty(768, *x.shape)
                data[name][i] = x
            if i % 64 == 0:
                peak = torch.tensor(pair.wide).view(2,8,2,8).amax((1,3)).flatten()
                assert torch.equal(peak, parts["peak"].flatten())
                print(i, support.cache_info(), flush=True)
            print(json.dumps([row["group_id"], qid, qsha, rid, rsha]), file=ids)
    with (out/"features.pt").open("xb") as stream:
        torch.save(data, stream)
    print("done", i+1, {k:v.shape[-1] for k,v in data.items()})


if __name__ == "__main__":
    import sys
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0)) <= 4
    _extract(Path(sys.argv[1]))
