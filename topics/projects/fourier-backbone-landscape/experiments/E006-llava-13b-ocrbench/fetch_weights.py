"""Download the two revision-locked checkpoints and verify every locked file."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "E002-llava-fourier-budget-sweep"))
from prepare_weights import digest, ensure_symlink


def download(model_id, verify_only=False):
    spec = LOCK[model_id]
    revision = spec["revision"]
    location = ASSETS / "cache" / "hf-hub" / ("models--" + model_id.replace("/", "--"))
    snapshot = location / "snapshots" / revision
    snapshot.mkdir(parents=True, exist_ok=True)
    blobs = location / "blobs"
    blobs.mkdir(exist_ok=True)

    def fetch(item):
        filename, expected = item
        path = snapshot / filename
        key = "git_blob" if "git_blob" in expected else "sha256"
        checksum = expected[key]
        blob = blobs / checksum
        if not verify_only and not blob.is_file():
            partial = blob.with_suffix(".incomplete")
            url = f"{os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}/{model_id}/resolve/{revision}/{quote(filename)}?download=true"
            if not partial.is_file() or partial.stat().st_size < expected["bytes"]:
                subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                                "--connect-timeout", "12", "--speed-limit", "1024", "--speed-time", "60",
                                "--retry", "4", "--retry-connrefused", "--continue-at", "-",
                                "--output", str(partial), url], check=True)
            if partial.stat().st_size != expected["bytes"] or digest(partial, key == "git_blob") != checksum:
                raise ValueError(f"Integrity check failed: {partial}")
            partial.replace(blob)
        elif blob.stat().st_size != expected["bytes"] or digest(blob, key == "git_blob") != checksum:
            raise ValueError(f"Integrity check failed: {blob}")
        if not path.is_symlink():
            path.symlink_to(os.path.relpath(blob, snapshot))
        if path.resolve(strict=True) != blob:
            raise ValueError(f"Unexpected snapshot file: {path}")
        print(f"verified {filename}", flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, spec["files"].items()))
    (index,) = snapshot.glob("*.index.json")
    shards = set(json.loads(index.read_text())["weight_map"].values())
    if not shards or not shards.issubset(spec["files"]):
        raise ValueError(f"Incomplete shard manifest: {index}")
    ensure_symlink(ASSETS / "models-by-rev" / f"{model_id}@{revision[:12]}", snapshot)
    print(f"verified snapshot {snapshot}", flush=True)


ASSETS = Path(os.environ.get("VTC_ASSETS_HOME", "~/vtc-assets")).expanduser()
LOCK = json.loads((HERE / "weights.lock.json").read_text())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=LOCK)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    download(args.model, args.verify_only)
