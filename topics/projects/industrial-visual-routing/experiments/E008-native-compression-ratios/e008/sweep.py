"""One image at several kept fractions.

Vision, library search and signals run once per image. Every fraction then gets the ten
selections (E007's nine endpoints and SETS) and their language answers. The routes are not
measured: they are replayed on these answers, as in E007.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .common import (ARMS8, D1_NEIGHBORS, ENDPOINTS, PREFIX, SETS, TAPS, budget, carried, check_image,  # noqa: F401  (also puts E007 on the path)
                     divergence, image_scores, residual_profile, select_all, stable_top)
from e007.bank import Bank
from e007.signals import concentration, fields, round_ratio


class Library(Bank):
    """E007's product library, plus the raw merger rows of its first reference image for SETS."""

    def __init__(self, folder, device):
        super().__init__(folder, device)
        raw = torch.load(folder / "bank.pt", map_location="cpu", mmap=True, weights_only=True)["merger"]
        self.template = raw[: self.n].to(device)

    def free(self):
        self.template = None
        super().free()


def header(sample, engine, prep, bank=None):
    """What every wave records about an image."""
    m = prep["mapping"]
    return dict(id=sample["id"], source=sample["source"], split=sample["split"], category=sample["category"],
                group_id=sample["group_id"], image=sample["sha256"], gold=int(sample["gold"]),
                micro=bool(sample.get("micro", False)), cells=list(m["cells"]), n=m["n"], text=m["text"],
                canvas=m["canvas"], original=list(sample["size"]), visual_hash=m["visual_hash"],
                position_hash=m["position_hash"], input_hash=m["input_hash"], vision_call=engine.attention,
                **({} if bank is None else dict(bank=bank.hash)))


def answers(engine, prep, picks):
    """One language answer per arm. ``picks`` maps an arm to its kept raster cells (any order)."""
    out = {}
    for arm, cells in picks.items():
        t = time.perf_counter()
        idx = None if cells is None else torch.as_tensor(np.sort(cells), dtype=torch.long, device=engine.device)
        row = engine.readout(prep, idx)
        torch.cuda.synchronize()
        out[arm] = dict(yes=row["yes"], no=row["no"], length=row["length"], seconds=time.perf_counter() - t)
    return out


def prefix_x(div, k):
    """x(k) at the prefix positions the routes read, carried to this budget, and at the plain ones."""
    return ({f"x{p}": int(div[int(carried(p, k, "scaled")) - 1]) for p in PREFIX}
            | {f"x{p}_plain": int(div[min(p, k) - 1]) for p in PREFIX})


def cp_pair(k):
    """CP31 read 48 of 192 cells: a quarter of the budget and the budget itself (192 of 576 at
    672 x 672). Both follow the kept row count of the image."""
    return round_ratio(1, 4, k), k


def sets_scores(query, template):
    """SETS-VLM: L1 distance between a cell's raw merger row and the same cell of the library's
    first reference image (AnoPrune v1 appendix A.2, E006's static-image port)."""
    assert query.shape == template.shape, "template grid"
    return (query.float() - template.float()).abs().sum(1).cpu().numpy()


def core(engine, bank, sample, cfg, ratios, extra=None):
    """The E007 selections and SETS at every fraction of ``ratios``. ``extra(prep)`` may add
    answers of other selections on the same image: a fraction-keyed table and notes on it."""
    torch.cuda.synchronize()
    began = time.perf_counter()
    image = check_image(sample)
    prep = engine.prepare(sample, image, resize=cfg.get("resize"), max_pixels=cfg.get("max_pixels"),
                          verify=bool(cfg.get("verify")))
    image.close()
    torch.cuda.synchronize()
    seconds = dict(vision=time.perf_counter() - began)
    mapping = prep["mapping"]
    height, width = mapping["cells"]
    assert (height, width) == bank.shape, "query grid differs from the product library"
    n = mapping["n"]
    t = time.perf_counter()
    feat = bank.features(prep)
    torch.cuda.synchronize()
    seconds["features"] = time.perf_counter() - t
    t = time.perf_counter()
    a0 = feat["a0"].cpu().numpy()
    gram, distance, anomaly = image_scores(feat["sim"].cpu().numpy(), a0)
    _, residual_sim, near_zero = residual_profile(feat["x"], bank.unit, feat["indices"], D1_NEIGHBORS)
    layer = {b: feat["layer"][b].cpu().numpy() for b in TAPS}
    a5 = {w: v.cpu().numpy() for w, v in feat["a5"].items()}
    reference16 = feat["reference16"].cpu().numpy()
    sets = sets_scores(prep["visual_tokens"], bank.template)
    del feat
    torch.cuda.synchronize()
    seconds["scores"] = time.perf_counter() - t
    maps = np.stack([a0, layer[8], layer[16], layer[24]]).astype(np.float32)
    signals = bank.model(maps)
    three = fields(maps, bank.model.loc, bank.model.disp)[1]  # the block 8/16/24 field CP31 is cut from
    assert list(ratios) == sorted(ratios), "fractions start with the one that keeps most"
    per = {}
    for i, d in enumerate(ratios):
        k = budget(n, d)
        t = time.perf_counter()
        orders, _ = select_all(gram, distance, anomaly, residual_sim, layer[16], reference16, a5, bank.shape, k)
        div = divergence(orders["X_OO_8_FR"].astype(np.int64), orders["X_OO_8_FO"].astype(np.int64))
        torch.cuda.synchronize()
        select = time.perf_counter() - t
        picks = {arm: orders[arm] for arm in ENDPOINTS}
        picks[SETS] = stable_top(sets, k)
        got = answers(engine, prep, picks)
        assert all(got[arm]["length"] == mapping["text"] + k for arm in ARMS8), "kept row count"
        entry = dict(k=k, select=select, cp=concentration(three, cp_pair(k)), **got, **prefix_x(div, k))
        if i == 0:  # X_OO_8 use a fixed beta, so a shorter budget reads a prefix of this divergence
            entry["xdiv"] = [int(v) for v in div]
        per[str(d)] = entry
    assert per[str(ratios[0])]["cp"] == signals["cp31"] if ratios[0] == 3 else True, "CP at 1/3 differs from E007's CP31"
    about = extra(prep) if extra is not None else None
    if about:
        for d, got in about[0].items():
            per[str(d)].update(got)
    seconds["total"] = time.perf_counter() - began
    record = dict(header(sample, engine, prep, bank), sig={key: float(v) for key, v in signals.items()},
                  small_residual_cells=near_zero, ratios=per, seconds=seconds,
                  **({} if about is None else dict(baselines=about[1])))
    assert all(np.isfinite(per[d][arm][key]) for d in per for arm in ARMS8 for key in ("yes", "no")), "nonfinite answer"
    del prep
    return record


def needs_library(shard):
    """A shard that measures any of the ten core selections needs the product library."""
    return shard["kind"] == "score" or (shard["kind"] == "all" and any(arm in ARMS8 for arm in shard.get("arms") or ARMS8))


def measure(engine, bank, sample, cfg, shard):
    """Entry of every wave. ``score``: the ten core selections. ``all``: any of them together with
    the baseline arms named in the shard (``e008.baselines``), on one vision forward."""
    arms = shard.get("arms") or list(ARMS8)
    if needs_library(shard):
        rest = [arm for arm in arms if arm not in ARMS8]
        if rest:
            from . import baselines
            extra = lambda prep: baselines.extras(engine, prep, shard, rest)  # noqa: E731
            return core(engine, bank, sample, cfg, shard["ratios"], extra)
        return core(engine, bank, sample, cfg, shard["ratios"])
    from . import baselines
    return baselines.measure(engine, sample, cfg, shard)
