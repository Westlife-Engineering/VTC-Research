"""B2 spatial groups. The layout, embedding and comparison scalar are separate."""
from __future__ import annotations

from functools import lru_cache
from math import isqrt

import numpy as np
import torch

from .routes import _bins, _means

MERGE_NAMES = ("merge_avg", "merge_mean", "merge_anchor", "merge_peak", "merge_mix",
               "merge_half", "merge_roll", "merge_single", "reserve_mean", "reserve_peak", "reserve_mix")


@lru_cache(maxsize=3)
def _geometry(k):
    side = isqrt(k)
    coarse = _bins(16, 16, side//2, side//2)
    owner = np.empty(256, np.int64)
    for j, group in enumerate(coarse):
        owner[list(group)] = j
    coords = np.array(np.unravel_index(np.arange(256), (16, 16))).T
    dist = np.linalg.norm(coords[:, None] - coords[None], axis=2)
    dist[owner[:, None] != owner[None]] = np.inf
    return coarse, dist


def _reserve(d, k):
    """Guarantee one seed per coarse cell, then discount spatial duplicates."""
    coarse, dist = _geometry(k)
    seeds = [max(group, key=d.__getitem__) for group in coarse]
    nearest = dist[seeds].min(0)
    free = np.ones(len(d), bool)
    free[seeds] = False
    spacing = 16 / isqrt(k)
    positive = np.maximum(0., d)
    for _ in range(k - len(seeds)):
        score = positive * np.minimum(1., nearest / spacing)
        score[~free] = -np.inf
        # Flat or all-zero features still give a spread-out deterministic layout.
        if score.max() == 0:
            score = np.where(free, nearest, -np.inf)
        pick = int(score.argmax())
        seeds.append(pick)
        free[pick] = False
        np.minimum(nearest, dist[pick], out=nearest)
    seeds.sort()
    owner = dist[seeds].argmin(0)
    groups = [[] for _ in seeds]
    for i, j in enumerate(owner):
        groups[j].append(i)
    return groups, seeds


def _layout(name, d, k):
    side = isqrt(k)
    if name.startswith("reserve_"):
        groups, seeds = _reserve(d, k)
    else:
        groups = [list(g) for g in _bins(16, 16, side, side)]
        seeds = [g[0] for g in groups]
    peak = [max(g, key=d.__getitem__) for g in groups]
    anchors = seeds if name in ("merge_mean", "merge_avg") else peak
    order = sorted(range(k), key=anchors.__getitem__)
    groups, seeds, peak, anchors = [[a[i] for i in order] for a in (groups, seeds, peak, anchors)]
    if name.endswith("_peak"):
        mix = np.ones(k)
    elif name == "merge_half":
        mix = np.full(k, .5)
    elif name == "merge_single":
        mix = (np.asarray(peak) == int(d.argmax())).astype(float)
    elif name.endswith("_mix") or name == "merge_roll":
        # Emphasize unusually high peaks, independent of the population scale.
        median = np.median(d)
        mix = np.clip((d[peak] - median) / max(d.max() - median, 1e-6), 0., 1.)
        if name == "merge_roll":
            mix = np.roll(mix, k//2)
    else:
        mix = np.zeros(k)
    values = [float(d[g].mean()) for g in groups] if name == "merge_avg" else d[peak].tolist()
    meta = dict(name=name, k=k, hw=[16, 16], seeds=seeds, peaks=peak,
                peak_mix=mix.tolist(), selected_wide=values)
    return groups, anchors, meta


@torch.no_grad()
def merge_slot(routes, name, k):
    """Return one query slot, with values aligned to sorted original anchor coordinates."""
    if name not in MERGE_NAMES or k not in (16, 36, 64):
        raise ValueError("unsupported B2 route or budget")
    if routes.hw != (16, 16) or len(routes.refs) not in (1, 2):
        raise ValueError("expected 16x16 grid and one or two supports")
    d = np.asarray(routes.wide, dtype=np.float64)
    if d.shape != (256,) or not np.isfinite(d).all():
        raise ValueError("invalid wide field")
    groups, anchors, meta = _layout(name, d, k)
    z = routes.z
    idx = torch.tensor(anchors, dtype=torch.long, device=z.device)
    if name.endswith("_peak"):
        out = z.index_select(0, idx)
    else:
        out = _means(z, groups)
        if name.endswith("_mix") or name in ("merge_half", "merge_single", "merge_roll"):
            blend = z.new_tensor(meta["peak_mix"], dtype=torch.float32).unsqueeze(1)
            out = torch.lerp(out.float(), z[idx].float(), blend).to(z.dtype)
    return dict(z=out, idx=idx, sources=groups, meta=meta)


def _diagnostics(slot, d, z_proxy):
    """All predictions precede label access. Distances use merged-cell coordinates."""
    idx = slot["idx"].numpy()
    meta = slot["meta"]
    groups = slot["sources"]
    peak = np.asarray(meta.get("peaks", idx))
    mix = np.asarray(meta.get("peak_mix", np.ones(len(idx))))
    scalar = np.asarray(meta.get("selected_wide", d[idx]))
    coord = np.stack([idx//16, idx%16], axis=1)
    quadrant = (coord[:, 0] >= 8)*2 + (coord[:, 1] >= 8)
    # Linear coefficients describe how much of each original vector survives.
    weight = np.zeros(256)
    weighted = np.empty(len(groups))
    for j, g in enumerate(groups):
        weight[g] = (1 - mix[j]) / len(g)
        weight[peak[j]] += mix[j]
        weighted[j] = weight[g] @ d[g]
    assert np.isclose(weight.sum(), len(idx))
    top = np.argsort(-d, kind="stable")
    nearest = _distance()[idx].min(0)
    cover = np.unique((idx//64)*4 + (idx%16)//4)
    def two(scores):
        # Absent evidence contributes zero. Group ties remain in raster order.
        return int(np.argmax([np.sort(scores[quadrant == side])[-2:].sum() for side in range(4)]))
    return dict(cover=len(cover), radius=float(nearest.max()), distance=float(nearest.mean()),
                overlap=int(np.isin(idx, top[:len(idx)]).sum()),
                coeff8=float(weight[top[:8]].mean()), coeff1=float(weight[top[0]]),
                z_top=float(np.sort(z_proxy)[-2:].mean()),
                token_norm=float(slot["z"].float().norm(dim=1).mean()),
                scalar=int(quadrant[scalar.argmax()]), pair=two(scalar),
                linear=int(quadrant[weighted.argmax()]), merger=int(quadrant[z_proxy.argmax()]))


@lru_cache(maxsize=1)
def _distance():
    pts = np.array(np.unravel_index(np.arange(256), (16, 16))).T
    return np.linalg.norm(pts[:, None] - pts[None], axis=2)


def _collect(out):
    import json
    import os
    from .routes import Routes
    from .routes_map_extract import load, panel
    from torch.nn.functional import normalize
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0)) <= 6
    rows = panel()
    support = lru_cache(maxsize=120)(load)
    with (out/"diagnostics.jsonl").open("x") as stream:
        for i, row in enumerate(rows):
            q, qk, qhash = load(row["view_id"], row["image_sha256"])
            r, rk, rhash = support(row["support_view_ids"][0], row["support_sha256s"][0])
            pair = Routes(q, [r])
            d = np.asarray(pair.wide)
            item = dict(group=row["group_id"], query=qk, support=rk, query_hash=qhash,
                        support_hash=rhash, budgets={})
            ref = normalize(r["z"].float(), dim=1)
            for k in (16, 36, 64):
                slots = {name: merge_slot(pair, name, k) for name in MERGE_NAMES}
                slots["wide"] = pair.route("wide", k)
                assert torch.equal(slots["merge_mean"]["z"], pair.route("pool", k)["z"])
                assert all(torch.isfinite(slot["z"]).all() for slot in slots.values())
                z = normalize(torch.cat([s["z"] for s in slots.values()]).float(), dim=1)
                proxy = (1 - (z @ ref.T).amax(1)).reshape(len(slots), k).numpy()
                item["budgets"][k] = {name: _diagnostics(slot, d, p) for (name, slot), p in
                                      zip(slots.items(), proxy, strict=True)}
            stream.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
            if i % 32 == 0:
                print(i, flush=True)
    print("complete", len(rows), support.cache_info(), flush=True)


def _score(source, out):
    import json
    from .routes_map_extract import panel
    from .routes_map_score import folds, auc
    rows = panel()
    quad = ("upper-left", "upper-right", "lower-left", "lower-right")
    truth = np.array([quad.index(r["loc"]) if r["visibility"] == "visible" else -1 for r in rows])
    visible = truth >= 0
    tiny = np.array([0 < r["mask_pixels"] <= 1048 for r in rows])
    block = folds(rows)
    entries = [json.loads(s) for s in source.read_text().splitlines()]
    assert [r["group_id"] for r in rows] == [r["group"] for r in entries]
    result = {}
    for k in ("16", "36", "64"):
        result[k] = {}
        for name in ("wide", *MERGE_NAMES):
            vals = [r["budgets"][k][name] for r in entries]
            row = {key: float(np.mean([r[key] for r in vals])) for key in (
                "cover", "radius", "distance", "overlap", "coeff8", "coeff1", "token_norm")}
            confidence = np.asarray([r["z_top"] for r in vals])
            row["z_auc"] = auc(confidence[visible], confidence[~visible])
            for key in ("scalar", "pair", "linear", "merger"):
                hit = np.array([r[key] for r in vals]) == truth
                ref = np.array([r["budgets"][k]["wide"][key] for r in entries]) == truth
                assert not np.any(hit & ~visible)
                row[key] = dict(hit=int(hit.sum()), tiny=int((hit & tiny).sum()),
                                rescued=int((hit & ~ref).sum()), lost=int((~hit & ref).sum()),
                                folds=[int(hit[block == f].sum()) for f in range(4)])
            result[k][name] = row
            print(k, name, *(f"{row[t]:.3f}" for t in ("cover", "radius", "distance", "overlap",
                                                       "coeff8", "coeff1", "token_norm")),
                  *(f"{row[t]['hit']}({row[t]['tiny']})" for t in ("scalar","pair","linear","merger")))
    with (out/"summary.json").open("x") as file:
        json.dump(result, file, allow_nan=False, indent=2)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.score is None:
        _collect(args.out)
    else:
        _score(args.score, args.out)
