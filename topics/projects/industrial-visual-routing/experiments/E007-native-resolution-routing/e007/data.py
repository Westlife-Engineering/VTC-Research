"""Frozen E005/E006 image roles: manifests, product banks and ordered query cohorts."""
from __future__ import annotations

import collections
import hashlib
import io
import json
import os
from pathlib import Path

from .common import DATASETS, E006_ARCHIVE, INPUT_HOME, PROMPT, R, TOPIC, digest, log, sha256_file

LOCK = TOPIC / "experiments/E003-industrial-quality/results/assets.lock.json"


def rank(sample):
    """E005 protocol.rank: a salted hash of the group id, then the image id."""
    return hashlib.sha256(("42|E005|" + sample["group_id"]).encode()).hexdigest(), sample["id"]


def partition(rows):
    """E005 protocol.partition: only pure-normal dev groups supply a product bank."""
    seen, groups, by_pixel = set(), collections.defaultdict(list), {}
    for r in rows:
        assert r["id"] not in seen, "duplicate image"
        seen.add(r["id"])
        if r["split"] == "quarantined":
            continue
        assert r["split"] in ("dev", "cal", "test") and r["gold"] in (0, 1), "bad label/split"
        assert r["official"] == ("test" if r["split"] == "test" else "train"), "official leakage"
        assert r["split"] != "cal" or not r["gold"], "positive calibration"
        g = r["group_id"]
        assert by_pixel.setdefault(r["pixel_sha"], g) == g, "pixel duplicate across groups"
        groups[g].append(r)
    candidates = collections.defaultdict(list)
    for members in groups.values():
        assert len({(r["category"], r["split"]) for r in members}) == 1, "group leakage"
        if members[0]["split"] == "dev" and not any(r["gold"] for r in members):
            candidates[members[0]["category"]].append(min(members, key=rank))
    banks = {c: sorted(pool, key=rank)[:32] for c, pool in candidates.items()}
    occupied = {r["group_id"] for pool in banks.values() for r in pool}
    query = [s for g, items in groups.items() if g not in occupied for s in items]
    return banks, sorted(query, key=lambda s: (s["category"], *rank(s)))


def install_manifests():
    """Copy the E006 input manifests into this worktree and verify them against the asset lock."""
    lock = json.loads(LOCK.read_bytes())
    out = R / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for ds in DATASETS:
        src = E006_ARCHIVE / "inputs" / f"{ds}.json"
        want = lock["data"][ds]["sha256"]
        assert sha256_file(src) == want, f"manifest drift {src}"
        dst = out / f"{ds}.json"
        if not dst.exists():
            raw = src.read_bytes()
            tmp = dst.with_name(f".{ds}.{os.getpid()}.partial")
            tmp.write_bytes(raw)
            try:
                os.link(tmp, dst)  # publish without clobbering a concurrent copy
            except FileExistsError:
                pass
            tmp.unlink()
        assert sha256_file(dst) == want
        report[ds] = dict(sha256=want, bytes=dst.stat().st_size, source=str(src),
                          revision=lock["data"][ds]["revision"])
    return report


class Dataset:
    def __init__(self, ds, folder=None):
        self.name = ds
        path = (Path(folder) if folder else R / "inputs") / f"{ds}.json"
        self.manifest_sha = sha256_file(path)
        rows = json.loads(path.read_bytes())
        assert all(r["source"] == ds and r["prompt"] == PROMPT for r in rows), "input contract"
        self.banks, self.query = partition(rows)
        self.cal = [r for r in self.query if r["split"] == "cal"]
        self.test = [r for r in self.query if r["split"] == "test"]
        self.cats = sorted(self.banks)
        sizes = {}
        for s in rows:
            if s["split"] in ("cal", "test"):
                sizes.setdefault(s["category"], set()).add(tuple(s["size"]))
        assert all(len(v) == 1 for v in sizes.values()), "a product mixes image sizes"
        self.size = {c: next(iter(v)) for c, v in sizes.items()}
        self.keyset = {
            phase: digest([[s[k] for k in ("source", "split", "id", "category", "group_id", "sha256")]
                           for s in rows_])
            for phase, rows_ in (("cal", self.cal), ("test", self.test))
        }


def check_image(sample):
    from PIL import Image
    raw = Path(sample["image_path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sample["sha256"], f"image bytes {sample['id']}"
    with Image.open(io.BytesIO(raw)) as im:
        image = im.convert("RGB")
    assert list(image.size) == sample["size"], f"decoded size {sample['id']}"
    assert hashlib.sha256(image.tobytes()).hexdigest() == sample["pixel_sha"], f"pixels {sample['id']}"
    return image


def cells(size, factor=28):
    """Processor smart_resize for images inside [min_pixels, max_pixels]: multiples of the factor."""
    w, h = size
    hb = max(factor, round(h / factor) * factor)
    wb = max(factor, round(w / factor) * factor)
    return hb // factor, wb // factor  # rows, columns of merged cells


def budget(n, denominator=3):
    """Keep one third of the visual rows, rounded to the nearest integer (N=576 gives 192)."""
    return (n + denominator // 2) // denominator
