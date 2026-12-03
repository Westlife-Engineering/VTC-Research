"""Fetch pinned checkpoints outside Git and verify shard completeness and LFS digests."""
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download

# Local aliases keep "llava" in the path for LLaVA's name-based loader.
ASSETS = json.loads(Path(__file__).with_name("weights.lock.json").read_text())


def digest(path, git_blob):
    h = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def main():
    root = Path(os.environ.get("FOURIER_HOME", "~/vtc-fourier-llava")).expanduser().resolve()
    repo = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
    if root == Path.home() or root == Path("/") or root.is_relative_to(repo):
        raise ValueError("Choose a dedicated directory outside Git")
    cache = root / "cache" / "hf-hub"
    for model_id, spec in ASSETS.items():
        sha = spec["revision"]
        files = spec["files"]
        snapshot = Path(snapshot_download(model_id, revision=sha, cache_dir=cache,
                                          allow_patterns=list(files), max_workers=2))
        if not model_id.startswith("openai/"):
            index, = snapshot.glob("*.index.json")
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if not shards or not shards.issubset(files):
                raise ValueError(f"Incomplete shard manifest: {model_id}")
        for name, expected in files.items():
            path = snapshot / name
            git_blob = "git_blob" in expected
            checksum = expected["git_blob" if git_blob else "sha256"]
            if path.stat().st_size != expected["bytes"] or digest(path, git_blob) != checksum:
                raise ValueError(f"Integrity failure: {model_id}/{name}")
        alias = root / "models" / model_id
        alias.parent.mkdir(parents=True, exist_ok=True)
        if not alias.exists() and not alias.is_symlink():
            alias.symlink_to(snapshot, target_is_directory=True)
        if alias.resolve() != snapshot.resolve():
            raise ValueError(f"Existing alias points to a different snapshot: {alias}")
        print(f"Verified {model_id}@{sha} -> {alias}", flush=True)


if __name__ == "__main__":
    main()
