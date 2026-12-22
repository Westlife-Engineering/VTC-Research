"""Attest the official VisionSelector release against the locked 3B host and extract its head."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
import subprocess

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from selector import HOST_REVISION, INPUT_WIDTH, PREFIX, PROJECTION_WIDTH, REVISION, SHAPES

HERE = Path(__file__).resolve().parent
LOCK = HERE / "selector-lock.json"
HOST_LOCK = HERE.parents[1] / "E008-qwen25vl-3b-fourier-finetune/models.lock.json"
HEAD = "visionselector-3b-head.safetensors"
INDEX = "model.safetensors.index.json"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tensor(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().view(torch.uint8).numpy()).hexdigest()


def git_blob(path):
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def json_read(path):
    return json.loads(path.read_bytes())


def source_lock(directory, lock):
    revision = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
    if revision != lock["source_revision"]:
        raise ValueError(f"Unexpected VisionSelector code revision {revision}")
    for name, expected in lock["source_blobs"].items():
        if git_blob(directory / name) != expected:
            raise ValueError(f"Published implementation changed: {name}")


def release_lock(assets, lock):
    meta = json_read(assets / "hf-mirror-metadata.json")
    if (meta["sha"], meta["id"]) != (REVISION, lock["release"]):
        raise ValueError("Mirror returned another model or revision")
    siblings = {x["rfilename"]: x for x in meta["siblings"]}
    for name, expected in lock["release_blobs"].items():
        if siblings[name]["blobId"] != expected or git_blob(assets / name) != expected:
            raise ValueError(f"Published config/index failed Git blob verification: {name}")
    index = json_read(assets / INDEX)["weight_map"]
    used = {shard for key, shard in index.items() if key.startswith("visual.")}
    for name, expected in lock["shards"].items():
        info = siblings[name]["lfs"]
        if (info["size"], info["sha256"], name in used) != (
            expected["bytes"], expected["sha256"], expected["contains_vision"],
        ):
            raise ValueError(f"Release LFS metadata changed: {name}")
        if name in used and ((assets / name).stat().st_size != expected["bytes"]
                             or sha256_file(assets / name) != expected["sha256"]):
            raise ValueError(f"Downloaded VisionSelector shard failed full LFS verification: {name}")
    if {k.removeprefix(PREFIX) for k in index if k.startswith(PREFIX)} != set(SHAPES):
        raise ValueError("Release index does not contain exactly the four 3B head tensors")
    return {k: v for k,v in index.items() if k.startswith("visual.")}


def host_lock(host):
    lock = json_read(HOST_LOCK)["models"]["training_base"]
    if host.resolve().name != HOST_REVISION or lock["revision"] != HOST_REVISION:
        raise ValueError("Unexpected Qwen2.5-VL 3B host revision")
    visual = {k: v for k,v in json_read(host / INDEX)["weight_map"].items() if k.startswith("visual.")}
    for name in ("config.json", "preprocessor_config.json", INDEX):
        if git_blob(host / name) != lock["git_blob_sha1"][name]:
            raise ValueError(f"Vanilla config/index failed existing Git blob lock: {name}")
    hashes = {name: sha256_file(host / name) for name in sorted(set(visual.values()))}
    for name, value in hashes.items():
        if value != lock["lfs_sha256"][name] or (host / name).stat().st_size != lock["file_sizes_bytes"][name]:
            raise ValueError(f"Vanilla visual shard failed existing full LFS lock: {name}")
    return visual, hashes


def compare_config(assets, host):
    published, base = (json_read(path / "config.json")["vision_config"] for path in (assets, host))
    keys = ("out_hidden_size", "hidden_size", "depth", "hidden_act", "intermediate_size",
            "num_heads", "patch_size", "spatial_merge_size", "temporal_patch_size",
            "window_size", "fullatt_block_indexes")
    if any(published[key] != base[key] for key in keys) or published["out_hidden_size"] != INPUT_WIDTH:
        raise ValueError("Published VisionSelector and Vanilla 3B vision configs differ")
    if published["in_channels"] != base["in_chans"] or INPUT_WIDTH // 2 != PROJECTION_WIDTH:
        raise ValueError("Published VisionSelector and Vanilla 3B channel/projection dimensions differ")
    if (assets / "preprocessor_config.json").read_bytes() != (host / "preprocessor_config.json").read_bytes():
        raise ValueError("Published VisionSelector and Vanilla 3B preprocessing differ")
    return {key: base[key] for key in keys}


def prepare(assets, host, official):
    lock = json_read(LOCK)
    source_lock(official, lock)
    published = release_lock(assets, lock)
    visual_config = compare_config(assets, host)
    host_files, host_hashes = host_lock(host)
    head = {}
    comparison = {}
    if set(host_files) != {k for k in published if not k.startswith(PREFIX)}:
        raise ValueError("Published and Vanilla 3B vision modules expose different tensors")
    with ExitStack() as stack:
        left = {name: stack.enter_context(safe_open(assets / name, framework="pt", device="cpu"))
                for name in sorted(set(published.values()))}
        right = {name: stack.enter_context(safe_open(host / name, framework="pt", device="cpu"))
                 for name in sorted(set(host_files.values()))}
        for key, name in published.items():
            tensor = left[name].get_tensor(key)
            if key.startswith(PREFIX):
                parameter = key.removeprefix(PREFIX)
                if (tuple(tensor.shape) != SHAPES[parameter] or tensor.dtype != torch.bfloat16
                        or not torch.isfinite(tensor).all()):
                    raise ValueError(f"Unexpected 3B head tensor shape, dtype or values: {key}")
                head[parameter] = tensor
            else:
                vanilla = right[host_files[key]].get_tensor(key)
                weight_sha = sha256_tensor(tensor)
                if (vanilla.shape != tensor.shape or vanilla.dtype != tensor.dtype
                        or sha256_tensor(vanilla) != weight_sha):
                    raise ValueError(f"Published and Vanilla 3B vision tensors differ: {key}")
                comparison[key] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                                   "sha256": weight_sha}
    head_path = assets / HEAD
    if head_path.exists():
        raise FileExistsError(head_path)
    temporary = head_path.with_suffix(".partial")
    save_file(head, str(temporary), metadata={"revision": REVISION, "source": lock["release"]})
    os.replace(temporary, head_path)
    return {
        "revision": REVISION,
        "official_source_revision": lock["source_revision"],
        "source_blobs": lock["source_blobs"],
        "metadata_url": lock["metadata"],
        "metadata_sha256": sha256_file(assets / "hf-mirror-metadata.json"),
        "host_revision": HOST_REVISION,
        "host_path": str(host.resolve()),
        "host_visual_shards": host_hashes,
        "release_shards": {key: dict(value, downloaded=value["contains_vision"]) for key,value in lock["shards"].items()},
        "vision_config": visual_config,
        "preprocessor_git_blob": lock["release_blobs"]["preprocessor_config.json"],
        "visual_tensor_count": len(comparison),
        "visual_tensor_parity": comparison,
        "head_path": str(head_path.resolve()),
        "head_file_bytes": head_path.stat().st_size,
        "head_file_sha256": sha256_file(head_path),
        "head_tensors": {name: {"shape": list(value.shape), "dtype": str(value.dtype),
                                "sha256": sha256_tensor(value)} for name,value in head.items()},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", required=True, type=Path)
    cli.add_argument("--host", required=True, type=Path)
    cli.add_argument("--official-source", required=True, type=Path)
    args = cli.parse_args()
    evidence = prepare(args.assets, args.host, args.official_source)
    output = args.assets / "asset-check.json"
    with output.open("x") as stream:
        json.dump(evidence, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(f"{evidence['visual_tensor_count']} release/Vanilla visual tensors are byte-identical. "
          f"Verified 3B head SHA-256 {evidence['head_file_sha256']}")
