"""Paper baselines that do not use the product normal library.

They read the post-merger visual rows of the image alone and then take E007's readout.

RAND     AnoPrune table 3 "Random": a uniform random subset, seeded by the image's pixels.
UNIFORM  AnoPrune table 3 "Uniform": the regular p x q grid with p * q closest to k, so it keeps
         a few rows more or less than k; the record holds the real count.
NORM     AnoPrune table 3 "Token norm": the k rows with the largest L2 norm of the entry embedding.
DIV      DivPrune (CVPR 2025, algorithm 1) as this topic ports it (E005, E006): greedy cosine
         k-center on the visual rows, i.e. the diversity term of the X endpoints by itself.
FASTV    FastV (ECCV 2024), in ``e008.fastv``: the first two layers see every row, then k rows.

``extras`` measures any of them on an image whose vision tower has already run, so a shard of
kind ``all`` gets them together with the core selections from one vision forward. None of these
is the authors' code.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np
import torch

from .common import budget, check_image, normalize, stable_top, trajectory
from .sweep import answers, header

PAPER = ("RAND", "UNIFORM", "NORM", "DIV")
FASTV = "FASTV"
BASELINES = (*PAPER, FASTV)


def random_cells(n, k, seed):
    return np.sort(np.random.default_rng(seed).choice(n, size=k, replace=False))


def uniform_grid(height, width, k):
    """Cells of the regular grid with p rows and q columns, p * q closest to k (ties: fewer rows)."""
    columns = lambda p: min(width, max(1, (2 * k + p) // (2 * p)))
    rows_n = min(range(1, height + 1), key=lambda p: (abs(p * columns(p) - k), p))
    cols_n = columns(rows_n)
    at = lambda size, count: np.floor((np.arange(count) + 0.5) * size / count).astype(np.int64)
    return np.sort((at(height, rows_n)[:, None] * width + at(width, cols_n)[None, :]).reshape(-1))


def paper_orders(prep, arms, longest):
    """Pick orders of the selectors that have one; a shorter budget reads a prefix of it."""
    height, width = prep["mapping"]["cells"]
    orders = {}
    if "NORM" in arms:
        orders["NORM"] = stable_top(prep["visual_tokens"].float().norm(dim=1).cpu().numpy(), longest)
    if "DIV" in arms:
        unit = normalize(prep["visual_tokens"])
        gram = (unit @ unit.T).cpu().numpy()
        orders["DIV"], _ = trajectory(height, width, np.float32(1) - gram, gram,
                                      np.zeros(prep["mapping"]["n"], dtype=np.float32), k=longest, lam=0.0)
    return orders


def extras(engine, prep, shard, arms):
    """Answers of the baseline arms in ``arms``, keyed by fraction then arm, for an image whose
    vision tower has run; and what is worth recording about them."""
    from . import fastv
    ratios = shard["ratios"]
    mapping = prep["mapping"]
    n, (height, width) = mapping["n"], mapping["cells"]
    torch.cuda.synchronize()
    t = time.perf_counter()
    selectors = [arm for arm in arms if arm in PAPER]
    orders = paper_orders(prep, selectors, budget(n, min(ratios)))
    head, attention, info = None, None, dict(seed=int(mapping["input_hash"][:16], 16))
    if "FASTV" in arms:
        layer = shard.get("layer", fastv.LAYER)
        head, weights = fastv.prefix(engine, prep, layer)
        visual = torch.nonzero(prep["input_ids"][0] == engine.model.config.image_token_id).flatten()
        assert len(visual) == n, "image placeholders"
        attention = weights.index_select(0, visual).cpu().numpy()
        info["fastv"] = dict(layer=layer, visual_attention=float(attention.sum()), visual_rows=n)
    torch.cuda.synchronize()
    info["select"] = time.perf_counter() - t
    out = {str(d): {} for d in ratios}
    for d in ratios:
        k = budget(n, d)
        picks = {}
        if "RAND" in arms:
            picks["RAND"] = random_cells(n, k, info["seed"])
        if "UNIFORM" in arms:
            picks["UNIFORM"] = uniform_grid(height, width, k)
        picks.update({arm: order[:k] for arm, order in orders.items()})
        if picks:
            got = answers(engine, prep, picks)
            assert all(got[arm]["length"] == mapping["text"] + len(np.unique(cells)) for arm, cells in picks.items()), "kept row count"
            out[str(d)].update(got)
        if head is not None:
            t2 = time.perf_counter()
            row = fastv.read_from(engine, prep, head, layer, stable_top(attention, k))
            torch.cuda.synchronize()
            assert row["length"] == mapping["text"] + k, "kept row count"
            out[str(d)]["FASTV"] = dict(row, seconds=time.perf_counter() - t2)
    return out, info


def prepare(engine, sample, cfg):
    torch.cuda.synchronize()
    began = time.perf_counter()
    image = check_image(sample)
    prep = engine.prepare(sample, image, resize=cfg.get("resize"), max_pixels=cfg.get("max_pixels"),
                          verify=bool(cfg.get("verify")))
    image.close()
    torch.cuda.synchronize()
    return prep, time.perf_counter() - began


def all_baselines(engine, sample, cfg, shard):
    """Shard of kind ``all`` without a core arm: one vision forward, every named baseline."""
    prep, vision = prepare(engine, sample, cfg)
    began = time.perf_counter()
    got, info = extras(engine, prep, shard, shard["arms"])
    seconds = dict(vision=vision, baselines=time.perf_counter() - began)
    seconds["total"] = vision + seconds["baselines"]
    record = dict(header(sample, engine, prep), ratios=got, seconds=seconds, **info)
    del prep
    return record


def paper(engine, sample, cfg, ratios, arms):
    prep, vision = prepare(engine, sample, cfg)
    t = time.perf_counter()
    got, info = extras(engine, prep, dict(ratios=ratios), arms)
    seconds = dict(vision=vision, select=info["select"], total=vision + time.perf_counter() - t)
    record = dict(header(sample, engine, prep),
                  ratios={d: dict(k=budget(prep["mapping"]["n"], int(d)), **part) for d, part in got.items()},
                  seconds=seconds, **info)
    del prep
    return record


def measure(engine, sample, cfg, shard):
    if shard["kind"] == "fastv":
        from . import fastv
        return fastv.measure(engine, sample, cfg, shard)
    if shard["kind"] == "all":
        return all_baselines(engine, sample, cfg, shard)
    return paper(engine, sample, cfg, shard["ratios"], shard["arms"])
