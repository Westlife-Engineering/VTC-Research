"""Immutable, split-specific merger tensors for the three-head S0 experiment."""
from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load, save

from .capture import TRAIN_GRID
from .geometry import MODEL_REVISION, WIDTH
from .manifest import DATASET_REVISION, ELIGIBLE, is_digest
from .records import atomic_bytes, canonical, read_json, read_locked, sha_bytes, sha_file

SIZES = {"train":4096, "smoke":128, "design":512}
CHUNK = 16
SCHEMA = "real-iad-s0-merger-4096-v1"
GRID = TRAIN_GRID.n


def file_lock():
    here = Path(__file__).parent
    names = ("geometry.py","capture.py","manifest.py","e001.py","records.py",
             "materialized.py","extract4096.py")
    return sha_bytes(canonical({n:sha_file(here/n) for n in names}))


def split_ids(path: Path, expected: str):
    ids = read_json(path,expected)
    if set(ids)!=set(SIZES):
        raise ValueError("cache needs train, design and smoke only")
    for key, n in SIZES.items():
        sizes = (4096,8192) if key=="train" else (n,)
        if (not isinstance(ids[key],list) or len(ids[key]) not in sizes or len(set(ids[key]))!=len(ids[key])
                or not all(isinstance(x,str) and x for x in ids[key])):
            raise ValueError(f"invalid ID list for {key}")
    if not set(ids["smoke"]) <= set(ids["train"]) or set(ids["design"]) & set(ids["train"]):
        raise ValueError("smoke must be a training subset and design must be disjoint")
    return ids


def check_roles(manifest, ids):
    groups = {}
    for role in ("train","design"):
        views = [manifest.require(i,role) for i in ids[role]]
        groups[role] = {manifest.groups[i] for i in ids[role]}
        for status in ("normal","visible"):
            if {v.category for v in views if v.visibility==status} != set(manifest.training_categories):
                raise ValueError(f"missing category for {role}/{status}")
    if groups["train"] & groups["design"]:
        raise ValueError("training object or duplicate intersects design")
    status = {manifest.require(i,"train").visibility for i in ids["smoke"]}
    if not {"normal","visible"} <= status:
        raise ValueError("smoke must contain normal and visibly defective images")


def identity(sources, ids, role, host_sha, split_sha):
    purpose = "train" if role=="smoke" else role
    views = [sources.manifest.require(i,purpose) for i in ids[role]]
    return dict(schema=SCHEMA,role=role,source_sha256=sources.sha256,host_sha256=host_sha,
                split_sha256=split_sha,code=file_lock(),model=MODEL_REVISION,dataset=DATASET_REVISION,
                grid=[24,24],width=WIDTH,ids=[v.view_id for v in views],
                categories=[v.category for v in views],visibility=[v.visibility for v in views],
                objects=[v.object_id for v in views],groups=[sources.manifest.groups[v.view_id] for v in views])


def validate(rows, coverage, visibility):
    n = len(visibility)
    if (rows.shape!=(n,GRID,WIDTH) or rows.dtype!=torch.bfloat16 or rows.device.type!="cpu"
            or coverage.shape!=(n,GRID) or coverage.dtype!=torch.float32 or coverage.device.type!="cpu"
            or not torch.isfinite(rows).all() or not torch.isfinite(coverage).all()
            or (coverage<0).any() or (coverage>1).any() or not all(v in ELIGIBLE for v in visibility)):
        raise ValueError("expected finite, complete CPU BF16 merger grids and FP32 mask coverage")
    if (coverage>0).any(1).tolist()!=[v=="visible" for v in visibility]:
        raise ValueError("pixel coverage and view labels disagree")


def name(start):
    return f"part-{start:04d}.safetensors"


def write_part(folder, start, meta, rows, coverage):
    validate(rows,coverage,meta["visibility"][start:start+CHUNK])
    locked = sha_bytes(canonical(dict(info=meta,start=start)))
    data = save({"rows":rows.contiguous(),"coverage":coverage.contiguous(),
                 "identity":torch.tensor(list(bytes.fromhex(locked)),dtype=torch.uint8)})
    part = folder/name(start)
    entry = dict(start=start, file=part.name, bytes=len(data), sha256=sha_bytes(data))
    if part.exists():
        if sha_file(part)!=entry["sha256"]:
            raise ValueError(f"refusing to overwrite nonmatching interrupted part: {part}")
    else:
        atomic_bytes(part,data)
    atomic_bytes(folder/(part.name+".json"),canonical(entry))
    return entry


def read_part(folder,start,meta,entry):
    if entry["start"]!=start or entry["file"]!=name(start):
        raise ValueError("cache part moved or reordered")
    data = read_locked(folder/name(start),entry["sha256"])
    if len(data)!=entry["bytes"]:
        raise ValueError("cache length mismatch")
    tensors = load(data)
    check = sha_bytes(canonical(dict(info=meta,start=start)))
    if set(tensors)!={"rows","coverage","identity"} or bytes(tensors["identity"].tolist()).hex()!=check:
        raise ValueError("wrong cache metadata or starting offset")
    rows,coverage = tensors["rows"],tensors["coverage"]
    validate(rows,coverage,meta["visibility"][start:start+CHUNK])
    return rows,coverage


def load_split(root: Path, role: str, expected: str):
    """Require an independent index digest, not an unverified file next to the tensors."""
    if role not in SIZES:
        raise ValueError("unknown cache role")
    folder = root/role
    index = read_json(folder/"index.json",expected)
    meta = index["metadata"]
    data = root.parent/"data"
    frozen = split_ids(data/"splits.json",meta["split_sha256"])[role]
    n = len(frozen)
    if (set(index)!={"metadata","parts"} or meta["schema"]!=SCHEMA or meta["role"]!=role
            or meta["model"]!=MODEL_REVISION or meta["dataset"]!=DATASET_REVISION
            or meta["grid"]!=[24,24] or meta["width"]!=WIDTH or not is_digest(meta["host_sha256"])
            or meta["code"]!=file_lock() or len(index["parts"])!=n//CHUNK
            or any(len(meta[k])!=n for k in ("categories","visibility","ids","objects","groups"))):
        raise ValueError("stale or malformed visual archive")
    if meta["ids"]!=frozen:
        raise ValueError("features not aligned with locked cohort")
    if sha_file(data/"sources.json")!=meta["source_sha256"]:
        raise ValueError("source digest mismatch")
    rows = torch.empty((n,GRID,WIDTH),dtype=torch.bfloat16)
    coverage = torch.empty((n,GRID),dtype=torch.float32)
    for start,entry in zip(range(0,n,CHUNK),index["parts"],strict=True):
        x,y = read_part(folder,start,meta,entry)
        rows[start:start+CHUNK].copy_(x)
        coverage[start:start+CHUNK].copy_(y)
    return dict(**meta,rows=rows,coverage=coverage,sha256=expected)
