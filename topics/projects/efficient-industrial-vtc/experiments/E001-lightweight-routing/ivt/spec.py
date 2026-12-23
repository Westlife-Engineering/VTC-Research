"""Frozen inputs, model verification and exact historical split reconstruction."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image

E1 = Path(__file__).resolve().parents[1]
TOPIC = E1.parents[1]
ROOT = TOPIC.parents[2]
OLD = TOPIC.parent / "industrial-visual-routing/experiments"
RUNS = Path(os.environ.get("IVT_RUNS", Path.home() / "vtc-runs/efficient-industrial-vtc"))
ASSETS = Path(os.environ.get("IVT_ASSETS", Path.home() / "vtc-assets"))
HISTORY = Path(os.environ.get("IVT_OLD", Path.home() / "VTC-Research-routing/.tmp/ivr"))
MODEL = ASSETS / "block-local-official/Qwen2.5-VL-7B-Instruct"
SRC = ASSETS / "baseline-sources/gpu41-official/S2Prune"
VS_PATH = RUNS / "visionselector/visionselector-7b-head.safetensors"
LEGACY = OLD / "E003-industrial-quality/results/assets.lock.json"
BASELINE = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
S2REV = "de3e6d497bc03e286c29fd79a3e443d76864a140"
TIMER_HASH = "85da7cd86aa84018bddedf1f34cadcd057c244defe4e66743db69c1101519dd5"
ANNOTATION = "c219c6b0c8794c017519d398374b72522fe18649d0fbac1bc0c563501de08143"
PROMPT = "Does this image show a defective product or surface? Answer yes or no only."
SEED = 42
BANKS = ("AP192", "P61-160510", "merger-only")
FREE = ("uniform", "norm", "div", "vs")
VERSIONS = {"vs": "official", "vs_fast": "matrix", "vs_mean": "mean_key"}
SIZES = (0.5, 0.67, 0.8, 0.9, 1.0)


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as src:
        for block in iter(lambda: src.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stable(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data):
    return hashlib.sha256(stable(data).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def put(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False)
        f.write("\n")


def verified_image(name, expected):
    path = Path(name)
    if sha(path) != expected:
        raise RuntimeError(f"Image changed: {path}")
    with Image.open(path) as im:
        return im.convert("RGB")


def command(*args, cwd=ROOT):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def inputs():
    assert sha(LEGACY) == "bff4c6217e488ce30c491f58a0f8d4233f4acc5d863db6be9bb84c0ca38d7589"
    return read(LEGACY)


def verify_assets():
    """Once per launch campaign, recompute every weight and patched source hash."""
    data = inputs()
    model, code = data["models"]["7B"], data["s2prune"]
    assert command("git", "rev-parse", "HEAD", cwd=SRC) == S2REV == code["revision"]
    assert model["revision"] == BASELINE
    idx = read(MODEL / "model.safetensors.index.json")["weight_map"]
    assert len(idx) == model["tensor_count"] == 729 and len(set(idx.values())) == 5
    files = {}
    for path, material in ((MODEL, model), (SRC / "s2prune", code)):
        for name, row in material["files"].items():
            p = path / name
            assert p.stat().st_size == row["bytes"] and sha(p) == row["sha256"], p
            files[str(p)] = [row["sha256"], p.stat().st_size, p.stat().st_mtime_ns]
    folder = RUNS / "provenance"
    folder.mkdir(exist_ok=True, parents=True)
    for target, args, cwd in (("pip.freeze", [sys.executable, "-m", "pip", "freeze"], ROOT),
                              ("s2prune.diff", ["git", "diff", "--binary"], SRC)):
        buf = subprocess.check_output(args, cwd=cwd)
        path = folder / target
        if path.exists():
            assert buf == path.read_bytes(), f"environment change: {path}"
        else:
            path.write_bytes(buf)
    assert sha(folder / "s2prune.diff") == code["patch"]["sha256"]
    result = dict(model=BASELINE, src=S2REV, files=files, patch=code["patch"]["sha256"],
                  packages=sha(folder / "pip.freeze"), host=command("hostname"))
    path = folder / "assets.json"
    if path.exists():
        assert read(path) == result
    else:
        put(path, result)
    print("Verified", len(files), "files", sha(path), flush=True)


def fast_check():
    rec = read(RUNS / "provenance/assets.json")
    assert rec["model"] == BASELINE and rec["src"] == S2REV and len(rec["files"]) == 21
    for path, (_, nbytes, modified) in rec["files"].items():
        st = Path(path).stat()
        assert nbytes == st.st_size and modified == st.st_mtime_ns, path


def historical():
    """Use the old ordered file for replay only. Calibration images never include MMAD parents."""
    source = HISTORY / "inputs"
    lock = inputs()["data"]
    assert sha(source / "timing.json") == TIMER_HASH
    timer = read(source / "timing.json")["real"]["defect"]
    lookup, new = {}, {}
    for d in ("VisA", "MVTec", "KSDD2"):
        p = source / (d + ".json")
        assert sha(p) == lock[d]["sha256"]
        for r in read(p):
            assert r["id"] not in lookup and r["prompt"] == PROMPT and r["source"] == d
            lookup[r["id"]] = r
    for part in ("timed", "warm"):
        new[part] = []
        for row in timer[part]:
            r = lookup[row["id"]]
            assert (r["group_id"], r["sha256"], r["gold"], r["split"], r["size"]) == (
                row["group"], row["sha"], row["truth"], "test", row["size"])
            new[part].append(r)
    assert len({r["group_id"] for r in new["timed"] + new["warm"]}) == 110
    dev = [r for r in lookup.values() if r["source"] == "KSDD2" and r["split"] == "dev"]
    dev.sort(key=lambda r: digest([SEED, r["group_id"]]))
    new["smoke"], new["cal"], new["calwarm"] = dev[:8], dev[8:32], dev[32:42]
    rows = sum(new.values(), [])
    assert len(rows) == len({r["group_id"] for r in rows}) == len({r["sha256"] for r in rows})
    for r in rows:
        p = Path(r["image_path"]).resolve()
        assert (ASSETS / "datasets/industrial").resolve() in p.parents
        r["image_path"] = str(p)
    return new


if __name__ == "__main__":
    verify_assets()
    history = historical()
    print("Historical split:", {k: len(v) for k, v in history.items()}, digest(history))
    path = RUNS / "provenance/historical.json"
    if not path.exists():
        put(path, history)
    assert read(path) == history
