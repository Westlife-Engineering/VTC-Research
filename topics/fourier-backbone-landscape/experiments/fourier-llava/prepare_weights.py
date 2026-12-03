"""Fetch pinned checkpoints into shared VTC_ASSETS_HOME and verify shard completeness and digests."""
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download

# Local aliases keep "llava" in the path for LLaVA's name-based loader.
ASSETS = json.loads(Path(__file__).with_name("weights.lock.json").read_text())


def digest(path: Path, git_blob: bool) -> str:
    h = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def ensure_outside_repo(path: Path, repo: Path, label: str) -> None:
    if path == Path.home() or path == Path("/") or path.is_relative_to(repo):
        raise ValueError(f"{label} must be a dedicated directory outside Git: {path}")


def ensure_symlink(alias: Path, target: Path) -> None:
    alias.parent.mkdir(parents=True, exist_ok=True)
    if not alias.exists() and not alias.is_symlink():
        alias.symlink_to(target, target_is_directory=True)
    if alias.resolve() != target.resolve():
        raise ValueError(
            f"Existing alias points to a different snapshot: {alias} -> {alias.resolve()} (expected {target.resolve()})"
        )


def main() -> None:
    assets_home = Path(os.environ.get("VTC_ASSETS_HOME", "~/vtc-assets")).expanduser().resolve()
    cache = Path(
        os.environ.get("HF_HUB_CACHE", str(assets_home / "cache" / "hf-hub"))
    ).expanduser().resolve()
    tmp_dir = Path(os.environ.get("TMPDIR", "~/tmp")).expanduser().resolve()
    repo = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())

    ensure_outside_repo(assets_home, repo, "VTC_ASSETS_HOME")
    ensure_outside_repo(cache, repo, "HF_HUB_CACHE")
    ensure_outside_repo(tmp_dir, repo, "TMPDIR")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp_dir)
    cache.mkdir(parents=True, exist_ok=True)

    for model_id, spec in ASSETS.items():
        sha = spec["revision"]
        files = spec["files"]
        snapshot = Path(
            snapshot_download(
                model_id,
                revision=sha,
                cache_dir=cache,
                allow_patterns=list(files),
                max_workers=2,
            )
        )
        if not model_id.startswith("openai/"):
            (index,) = snapshot.glob("*.index.json")
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if not shards or not shards.issubset(files):
                raise ValueError(f"Incomplete shard manifest: {model_id}")
        for name, expected in files.items():
            path = snapshot / name
            git_blob = "git_blob" in expected
            checksum = expected["git_blob" if git_blob else "sha256"]
            if path.stat().st_size != expected["bytes"] or digest(path, git_blob) != checksum:
                raise ValueError(f"Integrity failure: {model_id}/{name}")

        # Revision-pinned alias avoids cross-topic collisions on shared VTC_ASSETS_HOME.
        rev_alias = assets_home / "models-by-rev" / f"{model_id}@{sha[:12]}"
        ensure_symlink(rev_alias, snapshot)
        # Convenience alias keeps "llava" / "openai/clip-..." path structure.
        alias = assets_home / "models" / model_id
        ensure_symlink(alias, snapshot)
        print(f"Verified {model_id}@{sha} -> {alias} (pinned: {rev_alias})", flush=True)

    clip_dir = (assets_home / "models" / "openai/clip-vit-large-patch14-336").resolve()
    print(f"Verified local CLIP absolute path: {clip_dir}", flush=True)


if __name__ == "__main__":
    main()
