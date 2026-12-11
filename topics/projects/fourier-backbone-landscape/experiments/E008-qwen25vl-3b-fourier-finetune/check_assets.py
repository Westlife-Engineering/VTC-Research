"""Verify the local HF checkpoint contents against the pinned Git/LFS objects."""
import argparse
import hashlib
import json
from importlib.util import find_spec
from pathlib import Path


def check(folder, model):
    for name, size in model["file_sizes_bytes"].items():
        path = folder / name
        if path.stat().st_size != size:
            raise ValueError(f"Wrong size: {path}")
        if name in model["lfs_sha256"]:
            expected = model["lfs_sha256"][name]
            digest = hashlib.sha256()
        else:
            expected = model["git_blob_sha1"][name]
            digest = hashlib.sha1(f"blob {size}\0".encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Wrong content: {path}")


def check_fourier():
    lock = json.loads(Path(__file__).with_name("models.lock.json").read_text())
    expected = lock["upstream"]["fourier_compressor"]
    package = find_spec("fourier_compressor")
    if not package or not package.origin:
        raise RuntimeError("The frozen Fourier inference package is missing")
    root = Path(package.origin).resolve().parent.parent
    for name, digest in expected["git_blob_sha1"].items():
        if name.startswith("fourier_compressor/") and name.endswith(".py"):
            data = (root / name).read_bytes()
            if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != digest:
                raise ValueError(f"Fourier inference file differs from lock: {name}")
    return expected["commit"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["training_base", "official_fourier_reference", "fourier_code"])
    parser.add_argument("folder", type=Path, nargs="?")
    args = parser.parse_args()
    if args.role == "fourier_code":
        print(check_fourier(), "verified")
        raise SystemExit(0)
    if not args.folder:
        parser.error("The model checkpoint directory is required")
    lock = json.loads(Path(__file__).with_name("models.lock.json").read_text())
    model = lock["models"][args.role]
    check(args.folder, model)
    print(model["repo"], model["revision"], "verified")
