"""One image end to end: vision, library search, nine selections, signals, ten language answers."""
from __future__ import annotations

import time

import numpy as np
import torch

from .common import ARMS, D1_NEIGHBORS, ENDPOINTS, TAPS
from .data import budget, check_image
from .features import residual_profile
from .select import image_scores, select_all


def process_image(engine, bank, sample, cfg):
    """Return a JSON-ready record and the pick orders (raster cell ids) of the nine endpoints."""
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
    n, k = mapping["n"], budget(mapping["n"])
    t = time.perf_counter()
    feat = bank.features(prep)
    torch.cuda.synchronize()
    seconds.update(feat["timer"])
    seconds["features_total"] = time.perf_counter() - t
    t = time.perf_counter()
    gram = feat["sim"].cpu().numpy()
    a0 = feat["a0"].cpu().numpy()
    gram, distance, anomaly = image_scores(gram, a0)
    torch.cuda.synchronize()
    timer = dict(residual=time.perf_counter() - t)
    residual_distance, residual_sim, near_zero = residual_profile(feat["x"], bank.unit, feat["indices"], D1_NEIGHBORS)
    layer = {b: feat["layer"][b].cpu().numpy() for b in TAPS}
    a5 = {w: v.cpu().numpy() for w, v in feat["a5"].items()}
    orders, trace = select_all(gram, distance, anomaly, residual_sim, layer[16], feat["reference16"].cpu().numpy(),
                               a5, bank.shape, k)
    maps = np.stack([a0, layer[8], layer[16], layer[24]]).astype(np.float32)
    seconds["select"] = time.perf_counter() - t
    t2 = time.perf_counter()
    signals = bank.model(maps)
    seconds["signals"] = time.perf_counter() - t2
    seconds["readout"] = {}
    yes, no, argmax, length, position = {}, {}, {}, {}, {}
    device = engine.device
    for arm in ARMS:
        t = time.perf_counter()
        idx = None if arm == "D" else torch.as_tensor(np.sort(orders[arm]), dtype=torch.long, device=device)
        row = engine.readout(prep, idx)
        torch.cuda.synchronize()
        seconds["readout"][arm] = time.perf_counter() - t
        yes[arm], no[arm], argmax[arm], length[arm], position[arm] = row["yes"], row["no"], row["argmax"], row["length"], row["position_hash"]
    seconds["total"] = time.perf_counter() - began
    record = dict(
        id=sample["id"], source=sample["source"], split=sample["split"], category=sample["category"],
        group_id=sample["group_id"], image=sample["sha256"], gold=int(sample["gold"]), micro=bool(sample.get("micro", False)),
        cells=[height, width], n=n, k=k, text=mapping["text"], canvas=mapping["canvas"], original=list(sample["size"]),
        visual_hash=mapping["visual_hash"], position_hash=mapping["position_hash"], input_hash=mapping["input_hash"],
        bank=bank.hash, vision_call=engine.attention, yes=yes, no=no, argmax=argmax, length=length, kept_position_hash=position,
        sig={key: float(v) for key, v in signals.items()},
        trace={arm: {key: int(value) if isinstance(value, (int, np.integer)) else float(value) for key, value in item.items()}
               for arm, item in trace.items()},
        small_residual_cells=near_zero, seconds=seconds,
    )
    assert all(np.isfinite(v) for v in yes.values()), "nonfinite answer"
    del prep, feat
    return record, orders
