"""Validated, method-specific loading for E001 Real-IAD requests."""

import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from bank.assets import AP192, FIELDS, HostBank, MERGER, METHODS, MODEL_REVISION, P61, tensor_hash
from bank.router import BankRouter, FEATURE_DIM, PATCH_DIM

from .sources import (
    BINARY_CAL_SHA, BUDGETS, CAMERAS, CATALOG_SHA, CATEGORY_FORMAT, CELLS, DATASET, EDGE,
    GRID, LOCK_SHA, MIN_FIT, REFTOTAL, REVISION, SHA_FORMAT, digest, independent, member_sources,
)

SCHEMA = "realiad-e001-bank-v1"
RECIPE = "bank-seed42-rank-camera-round-robin-672-v1"
ARCHIVE = "bank.safetensors"


def read_bank_manifest(path, category):
    raw = path.read_bytes()
    record = json.loads(raw)
    if (
        record["schema"] != SCHEMA or record["recipe"] != RECIPE
        or (record["dataset"], record["dataset_revision"]) != (DATASET, REVISION)
        or (record["revision"], record["category"]) != (MODEL_REVISION, category)
        or record["partition"] != "train-bank"
        or (record["edge"], tuple(record["shape"]), tuple(record["budgets"])) != (EDGE, GRID, BUDGETS)
        or record["source_lock_sha256"] != LOCK_SHA or record["source_catalog_sha256"] != CATALOG_SHA
        or record["file"] != ARCHIVE or not SHA_FORMAT.fullmatch(record["sha256"])
        or not record["methods"] or not set(record["methods"]) <= set(METHODS)
    ):
        raise ValueError(f"unexpected Real-IAD E001 normal bank: {path}")
    refs, calibration = record["references"], record["calibration"]
    if (
        len(refs) != REFTOTAL or any(r["role"] != "bank" for r in refs)
        or any(r["role"] != "calibration" for r in calibration)
        or any(r["category"] != category or r["camera"] not in CAMERAS for r in refs + calibration)
        or [r["camera"] for r in refs] != sorted(r["camera"] for r in refs)
        or tuple(sum(r["camera"] == c for r in refs) for c in CAMERAS) != (7, 7, 6, 6, 6)
        or digest(refs) != record["reference_order_sha256"]
        or digest(calibration) != record["calibration_order_sha256"]
        or digest([member_sources(refs), member_sources(calibration)]) != record["source_manifest_sha256"]
    ):
        raise ValueError(f"invalid reference identity, camera counts or order: {path}")
    if MERGER in record["methods"]:
        if not MIN_FIT <= len(calibration) <= REFTOTAL or record["binary_calibration_sha256"] != BINARY_CAL_SHA:
            raise ValueError(f"independent merger calibration is missing: {path}")
    elif calibration:
        raise ValueError(f"unexpected calibration records: {path}")
    independent(refs, calibration)
    return record, hashlib.sha256(raw).hexdigest()


def verify_tensor(tensor, shape, dtype, sha):
    if tuple(tensor.shape) != shape or tensor.dtype != dtype or tensor_hash(tensor) != sha:
        raise ValueError("normal bank tensor does not match its ordered source fingerprint")


def risk_stats(record, method):
    count = 4 if method == P61 else 1
    entry = record["stats"][method]
    stats = {}
    for name, shape in (("layers", (1, count, 1)), ("PKB0131", (1,)), ("MS0297", (1,))):
        center, spread = (np.asarray(a, dtype=np.float64) for a in entry[name])
        if (center.shape != shape or spread.shape != shape or not np.isfinite(center).all()
                or not np.isfinite(spread).all() or (spread <= 0).any()):
            raise ValueError(f"invalid product calibration statistic: {name}")
        stats[name] = center, spread
    return stats


def load_product(method, bank_root, category, camera, *, pin_memory=True):
    if method not in METHODS or not CATEGORY_FORMAT.fullmatch(category) or camera not in CAMERAS:
        raise ValueError("expected a supported method, Real-IAD category and camera")
    path = Path(bank_root) / category / "bank.json"
    record, manifest_sha = read_bank_manifest(path, category)
    if method not in record["methods"]:
        raise ValueError(f"{category} bank lacks {method}")
    refs = record["references"]
    selected = [i for i, row in enumerate(refs) if row["camera"] == camera] if method == AP192 else range(len(refs))
    first, stop = selected[0], selected[-1] + 1
    refs = refs[first:stop]
    fields, feature_shas = {}, {}
    with safe_open(path.parent / ARCHIVE, framework="pt", device="cpu") as archive:
        if archive.metadata() != {"source_manifest_sha256": record["source_manifest_sha256"]}:
            raise ValueError(f"normal bank archive has a different source manifest: {path}")
        for field in FIELDS[method]:
            if field == "window3":
                tensor = archive.get_tensor(field)
                sha = record["fields"][field]["sha"]
                verify_tensor(tensor, (2, CELLS), torch.float32, sha)
            else:
                rows, width = (CELLS, FEATURE_DIM) if field == "merger" else (4 * CELLS, PATCH_DIM)
                tensor = archive.get_slice(field)[first * rows:stop * rows]
                shas = []
                for ref, image in zip(refs, tensor.split(rows), strict=True):
                    ref_sha = ref["features"][field]
                    verify_tensor(image, (rows, width), torch.bfloat16, ref_sha)
                    shas.append(ref_sha)
                sha = digest(shas)
            fields[field] = tensor.pin_memory() if pin_memory else tensor.clone()
            feature_shas[field] = sha
    stats = risk_stats(record, method) if method != AP192 else {}
    maps_sha = record["maps"][method]["sha256"] if stats else None
    key = {
        "method": method, "reference_sources": member_sources(refs), "features": feature_shas,
        "stats": record["stats"].get(method), "normal_maps_sha256": maps_sha,
    }
    bank = HostBank(GRID, fields, stats, MODEL_REVISION, digest(key), len(refs), maps_sha)
    scope = {
        "bank_manifest_sha256": manifest_sha,
        "bank_archive_sha256": record["sha256"],
        "bank_reference_camera": camera if method == AP192 else None,
        "bank_camera_counts": {c: sum(r["camera"] == c for r in refs) for c in sorted({r["camera"] for r in refs})},
        "bank_template_id": refs[0]["view_id"] if method == AP192 else None,
        "bank_calibration_views": len(record["calibration"]) if method == MERGER else len(refs) if method == P61 else 0,
    }
    return BankRouter(method, bank), scope


class RealBankSelector:
    """E001 selector interface. Pass the catalog camera to requests using a normal bank."""

    def __init__(self, bank_root, methods, products, *, pin_memory=True, delegate=None):
        self.delegate = delegate
        self.banks = {}
        chosen = set(methods) & set(METHODS)
        for dataset, category in sorted(set(products)):
            if dataset != DATASET:
                raise ValueError(f"expected {DATASET} normal bank product")
            for method in sorted(chosen):
                cameras = CAMERAS if method == AP192 else CAMERAS[:1]
                for camera in cameras:
                    key = (method, category, camera)
                    self.banks[key] = load_product(method, bank_root, category, camera, pin_memory=pin_memory)

    def pick(self, arm, p, product=None, trace=False, meter=None, *, camera=None):
        method = arm.method
        if method not in METHODS:
            if self.delegate is None:
                raise ValueError("a standard E001 selector delegate is required for unbanked arms")
            return self.delegate.pick(arm, p, trace=trace, meter=meter)
        if product is None or product[0] != DATASET or camera not in CAMERAS:
            raise ValueError("a banked query requires its frozen Real-IAD product and camera")
        k = arm.count(len(p.query))
        if p.shape != GRID or p.ref_n != 0 or k not in BUDGETS:
            raise ValueError("Real-IAD banked queries require one 672px image and K=192 or 72")
        key = (method, product[1], camera if method == AP192 else CAMERAS[0])
        router, scope = self.banks[key]
        kept, info = router.route(p.query, shape=p.shape, k=k, blocks=p.blocks, inverse_window=p.inverse,
                                  trace=trace, meter=meter)
        return kept, {**info, **scope, "query_camera": camera}
