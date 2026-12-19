"""Frozen E006 bank lookup and per-method CPU materialization."""

import csv
from dataclasses import dataclass
from functools import cache
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from .native import E006
from .policy import fit


LEGACY_ROOT = Path.home() / "VTC-Research-routing-E006/.tmp/e006"
LEGACY_RUN = LEGACY_ROOT / "efficiency/20261219T102510Z-gpu41-38cc2040e3424603922029a4fa7b4865"
LEGACY_RUN_HASHES = {
    "assets.json": "431e50a84bea2c2fdc65b7df000f50ccce522728c1ca66952e569a74ab3c71f1",
    "replay.json": "cacac6f669c97df27dfc82ded8c1ae0502e552e406a4873e433384d175f9ade0",
}
THRESHOLDS = E006 / "results/statistics/thresholds.csv"
THRESHOLDS_SHA256 = "275341dfc7df37df651904e9750354bfebefa6153909be9fa1e4a45870b04f3d"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"

AP192 = "AP192"
P61 = "P61-160510"
MERGER = "merger-only"
METHODS = (AP192, P61, MERGER)
TAPS = {AP192: (16,), P61: (8, 16, 24), MERGER: ()}
FIELDS = {
    AP192: ("layer16",),
    P61: ("merger", "layer8", "layer16", "layer24", "window3"),
    MERGER: ("merger", "window3"),
}


def verified_json(path, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"file hash changed: {path}")
    return json.loads(raw)


def tensor_hash(tensor):
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(raw).cast("B")).hexdigest()


@cache
def legacy_indexes():
    assets, replay = (
        verified_json(LEGACY_RUN / name, expected) for name, expected in LEGACY_RUN_HASHES.items()
    )
    return assets, replay


@cache
def legacy_constants():
    _, replay = legacy_indexes()
    pointer = replay["files"]["products.json"]
    return verified_json(pointer["path"], pointer["sha256"])


@cache
def legacy_cuts():
    raw = THRESHOLDS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != THRESHOLDS_SHA256:
        raise ValueError("frozen AP192/D threshold table changed")
    rows = csv.DictReader(raw.decode().splitlines())
    cuts = {
        (r["arm"], r["dataset"], r["category"]): float(r["cutoff"])
        for r in rows if r["arm"] in ("D", AP192) and r["status"] == "available"
    }
    for product, record in legacy_constants().items():
        ds, cat = product.split("/")
        if cuts["D", ds, cat] != record["cuts"]["D"]:
            raise ValueError(f"full threshold drift for {product}")
        cuts[P61, ds, cat] = record["cuts"][P61]
    return cuts


def historical_cutoff(method, dataset, category, k):
    """Return an old, arm-specific threshold only for its historical budget."""
    if (method == "D" and k == 576) or (method in (AP192, P61) and k == 192):
        return legacy_cuts()[method, dataset, category]
    return None


def _read_tensors(path, record, method, pin_memory):
    result = {}
    with safe_open(path, framework="pt", device="cpu") as archive:
        for key in FIELDS[method]:
            meta = record["fields"][key]
            tensor = archive.get_tensor(key)
            if (list(tensor.shape) != meta["shape"] or str(tensor.dtype) != meta["dtype"] or
                    tensor.nbytes != meta["bytes"] or tensor_hash(tensor) != meta["sha"]):
                raise ValueError(f"bank tensor changed: {path} {key}")
            result[key] = tensor.pin_memory() if pin_memory else tensor.clone()
    return result


def _parse_stats(m):
    return {
        k: tuple(np.asarray(value, dtype=np.float64) for value in m[k])
        for k in ("layers", "PKB0131", "MS0297")
    }


def frozen_merger_stats(dataset, category, references):
    product = f"{dataset}/{category}"
    expected = legacy_constants()[product]["normal_sha"]
    folder = LEGACY_ROOT / "extension/adaptive/library" / f"{dataset}-{category}"
    raw = (folder / "normal.npy").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"normal LOO maps changed: {product}")
    normal = np.load(io.BytesIO(raw), allow_pickle=False)
    if normal.shape != (references, 4, 576) or normal.dtype != np.float32:
        raise ValueError(f"normal LOO maps shape or dtype: {product}")
    return fit(normal[:, :1]), expected


@dataclass(frozen=True)
class HostBank:
    shape: tuple
    raw: dict
    stats: dict
    revision: str
    source_hash: str
    references: int
    normal_maps_hash: str | None

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.raw.values())


def read_legacy(method, dataset, category, pin_memory):
    assets, _ = legacy_indexes()
    product = f"{dataset}/{category}"
    record = assets["banks"][product]
    info = verified_json(record["info"]["path"], record["info"]["sha256"])
    if (info["revision"] != MODEL_REVISION or info["keyset"] != record["keyset"] or
            info["sha256"] != record["sha256"] or Path(record["file"]).stat().st_size != record["size"]):
        raise ValueError(f"bank metadata changed: {product}")
    stats, normal_hash = {}, None
    if method != AP192:
        constants = legacy_constants()[product]
        normal_hash = constants["normal_sha"]
        if method == P61:
            stats = _parse_stats(constants["stats"])
        else:
            stats, normal_hash = frozen_merger_stats(dataset, category, record["n"])
    tensors = _read_tensors(record["file"], record, method, pin_memory)
    return HostBank((24, 24), tensors, stats, MODEL_REVISION, record["sha256"], record["n"], normal_hash)


def read_asset(method, manifest_path, pin_memory):
    """Read a bank whose manifest pins training references, geometry and tensor hashes."""
    path = Path(manifest_path)
    record = json.loads(path.read_bytes())
    if record["revision"] != MODEL_REVISION or record["partition"] != "train-bank":
        raise ValueError("expected the frozen host revision and an independent train-bank partition")
    shape = tuple(record["shape"])
    refs = record["references"]
    if len(shape) != 2 or min(shape) < 1 or not 2 <= len(refs) <= 32:
        raise ValueError("invalid reference grid or count")
    required = ("id", "group_id", "sha256")
    if any(len({ref[k] for ref in refs}) != len(refs) for k in required):
        raise ValueError("duplicate bank reference")
    tensors = _read_tensors(path.parent / record["file"], record, method, pin_memory)
    stats = _parse_stats(record["stats"][method]) if method != AP192 else {}
    return HostBank(shape, tensors, stats, MODEL_REVISION, record["sha256"], len(refs),
                    record.get("normal_maps_sha256"))
