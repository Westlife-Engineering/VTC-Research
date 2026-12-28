"""B5. Reveal a second query cell, with no new image or position convention."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .routes import _bins, _means

GROUPS = _bins(16, 16, 8, 8)
CANDIDATES = ("near", "second", "edge")
CONTROLS = ("random", "near_random", "second_random", "edge_random")
BUDGET = {"base": 64, "stop": 67, **{a: 70 for a in (*CANDIDATES, *CONTROLS)}}
ACTION_NAMES = tuple(prefix + a + suffix for prefix in ("action_", "action_local_")
                     for a in BUDGET for suffix in (("",) if a == "base" else ("", "_repeat")))


def _boundary(z):
    x = z.float().reshape(8, 2, 8, 2, -1).mean((1, 3))
    x = F.normalize(x, dim=-1)
    horiz = (1 - (x[:, :-1] * x[:, 1:]).sum(-1)).clamp(0, 2)
    vert = (1 - (x[:-1] * x[1:]).sum(-1)).clamp(0, 2)
    total = (F.pad(horiz, (0, 1)) + F.pad(horiz, (1, 0))
             + F.pad(vert, (0, 0, 0, 1)) + F.pad(vert, (0, 0, 1, 0)))
    count = total.new_full((8, 8), 4)
    count[0] -= 1
    count[-1] -= 1
    count[:, 0] -= 1
    count[:, -1] -= 1
    return (total / count).flatten().tolist()


def _candidate_plan(d, boundary, seed):
    strength = np.asarray(d, dtype=np.float64)
    edge = np.asarray(boundary, dtype=np.float64)
    if (strength.shape != (256,) or edge.shape != (64,)
            or not np.isfinite(strength).all() or not np.isfinite(edge).all()):
        raise ValueError("invalid action fields")
    score = strength[np.asarray(GROUPS)].max(1)
    first = int(score.argmax())
    y, x = divmod(first, 8)
    dist = np.maximum(abs(np.arange(64)//8 - y), abs(np.arange(64)%8 - x))

    def best(mask, values):
        return int(np.where(mask, values, -np.inf).argmax())

    cells = dict(primary=first, near=best(dist == 1, score), second=best(dist > 1, score),
                 edge=best(dist > 1, edge))
    rng = np.random.default_rng(seed)
    cells["random"] = int(rng.choice(np.flatnonzero(dist > 0)))
    for a in CANDIDATES:
        cells[a+"_random"] = int(rng.choice(np.flatnonzero(dist == dist[cells[a]])))
    seen = {}
    canonical = {a: seen.setdefault(c, a) for a, c in cells.items()}
    median = np.median(score)
    cutoff = median + 2 * 1.4826 * np.median(abs(score-median))
    second = cells["second"]
    ratio_valid = bool(score[first] > 0 and score[second] > 0)
    features = dict(first=float(score[first]), second=float(score[second]),
                    ratio=float(score[second]/score[first]) if ratio_valid else 0., valid=ratio_valid,
                    second_distance=int(dist[second]), high_fraction=float((score > cutoff).mean()),
                    near=float(score[cells["near"]]), edge_strength=float(edge[cells["edge"]]),
                    edge_deviation=float(score[cells["edge"]]), edge_distance=int(dist[cells["edge"]]),
                    edge_equals_second=cells["edge"] == second)
    return dict(cells=cells, canonical=canonical, features=features,
                available={a: True for a in cells}, random_seed=seed)


@torch.no_grad()
def action_features(routes, field="wide"):
    """Action IDs and image-only predictors. Reuse plans within one immutable Routes instance."""
    if routes.hw != (16, 16) or len(routes.refs) != 1 or field not in ("wide", "local"):
        raise ValueError("B5 needs one locked support, 448 square and wide/local scores")
    if not hasattr(routes, "_action_plans"):
        with torch.autocast(device_type=routes.z.device.type, enabled=False):
            boundary = _boundary(routes.z)
        # Make the controls stable across batches without any file name or label as a seed.
        raw = routes.z[0, :64].detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        seed = int.from_bytes(hashlib.sha256(b"B5-42"+raw).digest()[:4], "little")
        routes._action_plans = dict(boundary=boundary, seed=seed)
    cache = routes._action_plans
    if field not in cache:
        d = routes.wide if field == "wide" else routes.deviation
        cache[field] = _candidate_plan(d, cache["boundary"], cache["seed"])
    return cache[field]


def choose_action(plan, ratio_cut):
    """Frozen training median control. A missing/nonpositive second peak falls back to near."""
    if not np.isfinite(ratio_cut) or not 0 <= ratio_cut <= 1:
        raise ValueError("invalid ratio threshold")
    f = plan["features"]
    return "second" if f["valid"] and f["ratio"] > ratio_cut else "near"


@torch.no_grad()
def action_slot(routes, name, k):
    """Actual query budget is 64 for base, 67 for stop and 70 for an additional reveal."""
    if name not in ACTION_NAMES:
        raise ValueError("unknown B5 action")
    field = "local" if name.startswith("action_local_") else "wide"
    action = name.removeprefix("action_").removeprefix("local_").removesuffix("_repeat")
    repeat = name.endswith("_repeat")
    if k != BUDGET[action]:
        raise ValueError(f"{name} requires k={BUDGET[action]}")
    plan = action_features(routes, field)
    cells = plan["cells"]
    opened = [] if action == "base" else [cells["primary"]]
    if action not in ("base", "stop"):
        opened.append(cells[action])
    repeated = opened[-1] if repeat else None
    # Group means carry their widest score. Repeat controls preserve the real action's
    # coordinates and scalar channel exactly, changing only the four merger vectors.
    wide = routes.wide
    layout = []
    for i, g in enumerate(GROUPS):
        if i in opened:
            layout.extend((j, list(g) if i == repeated else [j], wide[j]) for j in g)
        else:
            layout.append((g[0], list(g), max(wide[j] for j in g)))
    anchors, sources, scores = zip(*sorted(layout), strict=True)
    if len(anchors) != k or len(set(anchors)) != k:
        raise RuntimeError("B5 anchor collision")
    z = routes.z
    idx = torch.tensor(anchors, dtype=torch.long, device=z.device)
    values = _means(z, sources)
    cost = dict(query=k, delta_base=k-64, delta_stop=k-67, total_if_reference16=k+16,
                extra_slots=0, extra_tokens=0, deleted=0, repeated_mean_copies=3 if repeat else 0)
    meta = dict(name=name, hw=[16, 16], k=k, field=field, cost=cost, opened=opened,
                repeated=repeated, selected_wide=list(scores), plan=plan)
    return dict(z=values, idx=idx, sources=list(sources), meta=meta)


def _proxy(slot, distances):
    """Index the exact nearest-support distances of singleton and pooled merger vectors."""
    idx = slot["idx"].tolist()
    sources = slot["sources"]
    lookup = [g[0] if len(g) == 1 else 256 + (g[0]//32)*8 + (g[0]%16)//2 for g in sources]
    values = distances[lookup]
    peak = idx[int(np.argmax(values))]
    return dict(k=len(idx), quadrant=2*int(peak >= 128)+int(peak%16 >= 8),
                confidence=float(np.sort(values)[-2:].mean()))


def _collect(out):
    from .routes import Routes
    from .routes_map_extract import load, panel
    support = lru_cache(maxsize=120)(load)
    with (out/"candidates.jsonl").open("x") as stream:
        for i, row in enumerate(panel()):
            q, qk, qsha = load(row["view_id"], row["image_sha256"])
            r, rk, rsha = support(row["support_view_ids"][0], row["support_sha256s"][0])
            pair = Routes(q, [r])
            item = dict(group=row["group_id"], query=qk, query_sha256=qsha,
                        support=rk, support_sha256=rsha)
            vectors = torch.cat([pair.z, pair.route("pool", 64)["z"]])
            sim = F.normalize(vectors.float(), dim=-1) @ F.normalize(r["z"].float(), dim=-1).T
            distances = (1-sim.amax(1)).numpy()
            for field, prefix in (("wide", "action_"), ("local", "action_local_")):
                plan = action_features(pair, field)
                arms = {}
                for a, k in BUDGET.items():
                    slot = action_slot(pair, prefix+a, k)
                    arms[a] = _proxy(slot, distances)
                    if i < 4:
                        baseline = torch.stack([pair.z[g].float().mean(0) for g in slot["sources"]])
                        assert torch.equal(slot["z"], baseline.to(pair.z.dtype))
                item[field] = dict(plan=plan, arms=arms)
            stream.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
            if i % 64 == 0:
                print(i, flush=True)
    print("completed", i+1, support.cache_info(), flush=True)


def _mask(row):
    """Scoring only. Keep the native 1024 square mask and count foreground in 8x8 cells."""
    from io import BytesIO
    from PIL import Image
    from .data import read_member
    if row["role"] != "train" or row["visibility"] != "visible":
        raise ValueError("expected visible training view")
    uri = row["image"].rsplit("#", 1)[0].removesuffix(".jpg") + ".png#" + row["mask_sha256"]
    with Image.open(BytesIO(read_member(uri))) as image:
        if image.mode not in ("1", "L") or image.format != "PNG" or image.size != (1024, 1024):
            raise ValueError("mask format")
        counts = (np.asarray(image) > 0).reshape(8, 128, 8, 128).sum((1, 3))
    if (counts.sum() != row["mask_pixels"]
            or counts.reshape(2, 4, 2, 4).sum((1, 3)).ravel().tolist() != row["quadrant_counts"]):
        raise ValueError("mask mismatch")
    return counts.ravel() / counts.sum()


def _score(out):
    from .routes_map_extract import panel
    from .routes_map_score import auc
    rows = panel()
    samples = [json.loads(s) for s in (out/"candidates.jsonl").read_text().splitlines()]
    assert [s["group"] for s in samples] == [r["group_id"] for r in rows]
    truth = ("upper-left", "upper-right", "lower-left", "lower-right")
    loc = np.array([truth.index(r["loc"]) if r["visibility"] == "visible" else -1 for r in rows])
    pos = loc >= 0
    tiny = np.array([0 < r["mask_pixels"]*400 < 1024**2 for r in rows])
    masks = np.stack([_mask(r) if p else np.zeros(64) for p, r in zip(pos, rows, strict=True)])
    results = dict(visible=int(pos.sum()), tiny=int(tiny.sum()))
    for field in ("wide", "local"):
        plans = [s[field]["plan"] for s in samples]
        ratio = np.median([p["features"]["ratio"] for p in plans if p["features"]["valid"]])
        ids = np.arange(len(rows))
        cells = {a: np.array([p["cells"][a] for p in plans]) for a in plans[0]["cells"]}
        first = masks[ids, cells["primary"]]
        misses = pos & (first == 0)
        result = dict(primary_miss=int(misses.sum()), duplicate=int((cells["edge"] == cells["second"]).sum()),
                      ratio_median=float(ratio), arms={})
        hits = {}
        for a in (*BUDGET, "ratio"):
            actions = [choose_action(p, ratio) if a == "ratio" else a for p in plans]
            if a == "ratio":
                result["ratio_second"] = actions.count("second")
            arm = [s[field]["arms"][actual] for s, actual in zip(samples, actions, strict=True)]
            mass = np.zeros(len(rows)) if a == "base" else first.copy()
            if a not in ("base", "stop"):
                extra = np.array([p["cells"][actual] for p, actual in zip(plans, actions, strict=True)])
                mass += masks[ids, extra]
            assert np.all(mass <= 1+1e-12)
            hit = np.asarray([s["quadrant"] for s in arm]) == loc
            conf = np.asarray([s["confidence"] for s in arm])
            hits[a] = (mass > 0) & misses
            result["arms"][a] = dict(k=arm[0]["k"], overlap=int((mass > 0).sum()),
                covered=float(mass[pos].mean()), majority=int((mass >= .5).sum()),
                tiny_overlap=int((tiny & (mass > 0)).sum()), rescue=int(hits[a].sum()),
                proxy=int(hit.sum()), proxy_tiny=int((tiny & hit).sum()), auc=auc(conf[pos], conf[~pos]))
            if a == "stop":
                baseline = hit
            if a not in ("base", "stop"):
                result["arms"][a].update(won=int((hit & ~baseline).sum()), lost=int((baseline & ~hit).sum()))
        opportunities = sum(hits[a].astype(int) for a in CANDIDATES)
        result["any_rescue"] = int((opportunities > 0).sum())
        result["remaining"] = int(((opportunities == 0) & misses).sum())
        result["exclusive"] = {a: int((hits[a] & (opportunities == 1)).sum()) for a in CANDIDATES}
        results[field] = result
    with (out/"summary.json").open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0)) <= 6
    (_score if args.score else _collect)(args.out)
