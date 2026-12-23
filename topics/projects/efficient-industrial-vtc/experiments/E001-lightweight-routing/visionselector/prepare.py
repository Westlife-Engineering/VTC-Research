"""Validate the pinned release and extract its four BF16 head tensors."""

import argparse
import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import PREFIX, TENSOR_SHAPES, load


RELEASE = "14fcfd71d53b56024efe0d4caf8f261c77ab1dd3"
SHARD = "model-00001-of-00004.safetensors"
SHARD_BYTES = 4_993_941_032
SHARD_SHA256 = "4adecadd7a21f2dd48972685ceb313d472655b8b417bc629c694e22f6bb09103"
HOST_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
INDEX = "model.safetensors.index.json"
SMALL_BLOBS = {
    "README.md": "65ae51f5f0be74389b9d6b0dde9f3de8a3742dbf",
    "config.json": "8db4ed9866c4b5d3c6a98e6b5c7c0fce563f817b",
    INDEX: "d0d74c8a2dce28f4f2275887423cec5f527f87f9",
    "preprocessor_config.json": "7f3b746825e5eef53ed8ed57a91df9e86ee62c0a",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(data).hexdigest()


def check_release(root: Path) -> dict[str, str]:
    for filename, expected in SMALL_BLOBS.items():
        data = (root / filename).read_bytes()
        actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if actual != expected:
            raise ValueError(f"Unexpected pinned Git blob OID for {filename}")
    shard = root / SHARD
    if shard.stat().st_size != SHARD_BYTES or file_sha256(shard) != SHARD_SHA256:
        raise ValueError("First weight shard failed pinned LFS verification")
    index = json.loads((root / INDEX).read_text())["weight_map"]
    if {key: shard for key, shard in index.items() if key.startswith(PREFIX)} != dict.fromkeys(
        TENSOR_SHAPES, SHARD
    ):
        raise ValueError("Published index did not assign all four head tensors to shard 1")
    return index


def compare_host(root: Path, host: Path, lock: Path, published_visual: dict[str, str]) -> dict:
    host_lock = json.loads(lock.read_text())["models"]["7B"]
    if host_lock["revision"] != HOST_REVISION:
        raise ValueError("Unexpected Qwen2.5-VL-7B-Instruct host revision")
    weight_map = json.loads((host / INDEX).read_text())["weight_map"]
    host_visual = defaultdict(list)
    for key, shard in weight_map.items():
        if key.startswith("visual."):
            host_visual[shard].append(key)
    filenames = {"config.json", INDEX, "preprocessor_config.json"} | host_visual.keys()
    verified_host_files = {}
    for name in sorted(filenames):
        path = host / name
        entry = host_lock["files"][name]
        digest = file_sha256(path)
        if path.stat().st_size != entry["bytes"] or digest != entry["sha256"]:
            raise ValueError(f"Host file failed existing revision lock: {name}")
        verified_host_files[name] = digest

    compared = {}
    with ExitStack() as stack:
        published = {
            name: stack.enter_context(safe_open(root / name, framework="pt", device="cpu"))
            for name in sorted(set(published_visual.values()))
        }
        for filename, keys in sorted(host_visual.items()):
            with safe_open(host / filename, framework="pt", device="cpu") as local:
                for key in sorted(set(keys) & published_visual.keys()):
                    local_tensor = local.get_tensor(key)
                    published_tensor = published[published_visual[key]].get_tensor(key)
                    local_sha = tensor_sha256(local_tensor)
                    published_sha = tensor_sha256(published_tensor)
                    compared[key] = {
                        "shape": list(local_tensor.shape),
                        "dtype": str(local_tensor.dtype),
                        "local_sha256": local_sha,
                        "published_sha256": published_sha,
                        "equal": local_tensor.shape == published_tensor.shape
                        and local_tensor.dtype == published_tensor.dtype
                        and local_sha == published_sha,
                    }

    host_visual_names = {key for keys in host_visual.values() for key in keys}
    return {
        "verified_files": verified_host_files,
        "host_only_visual_keys": sorted(host_visual_names - published_visual.keys()),
        "published_only_visual_keys": sorted(published_visual.keys() - host_visual_names),
        "compared": compared,
        "preprocessor_config_byte_equal": (
            (host / "preprocessor_config.json").read_bytes()
            == (root / "preprocessor_config.json").read_bytes()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--host-lock", type=Path, required=True)
    args = parser.parse_args()

    index = check_release(args.assets)
    out = args.assets / "visionselector-7b-head.safetensors"
    with safe_open(args.assets / SHARD, framework="pt", device="cpu") as shard:
        state = {name: shard.get_tensor(name) for name in TENSOR_SHAPES}
        for name, tensor in state.items():
            if tuple(tensor.shape) != TENSOR_SHAPES[name] or tensor.dtype != torch.bfloat16:
                raise ValueError(f"Unexpected dtype or shape in published tensor {name}")
            if not torch.isfinite(tensor).all().item():
                raise ValueError(f"Non-finite data in published tensor {name}")
    temporary = out.with_suffix(".part")
    save_file(state, temporary)
    head = load(temporary, "cpu")
    for name, tensor in head.state_dict().items():
        if tensor_sha256(state[PREFIX + name]) != tensor_sha256(tensor):
            raise ValueError(f"Head tensor changed after extraction: {name}")
    temporary.replace(out)

    published_visual = {
        key: shard for key, shard in index.items() if key.startswith("visual.") and key not in state
    }
    host = compare_host(args.assets, args.host, args.host_lock, published_visual)
    evidence = {
        "weight_revision": RELEASE,
        "shard_bytes": SHARD_BYTES,
        "shard_sha256": SHARD_SHA256,
        "head_file": str(out),
        "head_file_bytes": out.stat().st_size,
        "head_file_sha256": file_sha256(out),
        "head_tensors": {
            name: {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "sha256": tensor_sha256(tensor),
            }
            for name, tensor in state.items()
        },
        "host_path": str(args.host),
        "host_revision": HOST_REVISION,
        "host": host,
    }
    evidence_path = args.assets / "asset-check.json"
    evidence_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    identical = sum(record["equal"] for record in host["compared"].values())
    print(f"Head SHA-256 {evidence['head_file_sha256']} at {out}")
    print(f"Common visual tensors byte-identical: {identical}/{len(host['compared'])}")
    print(f"Host-only / release-only visual keys: {host['host_only_visual_keys']} / "
          f"{host['published_only_visual_keys']}")
    print(f"Preprocessor config byte-identical: {host['preprocessor_config_byte_equal']}")
    print(f"Asset evidence: {evidence_path}")


if __name__ == "__main__":
    main()
