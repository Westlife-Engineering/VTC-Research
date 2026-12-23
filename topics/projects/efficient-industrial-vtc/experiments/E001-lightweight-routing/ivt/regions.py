"""Evaluation-only join to exact old test images. No input to the model, scorer head or router."""
from __future__ import annotations

from collections import Counter, defaultdict
import json

import numpy as np
from PIL import Image

from .spec import HISTORY, RUNS, digest, inputs, put, read, sha


def intersections(mask, rows=24, cols=24):
    """Positive native pixels are unit squares. Count exact overlaps in integer area units."""
    h, w = mask.shape
    assert mask.dtype == np.bool_ and h >= rows and w >= cols and mask.any()
    y, x = np.nonzero(mask)

    def borders(index, side, grid):
        # Source coordinate multiplied by grid. Each merger cell has length side.
        base, offset = np.divmod(index * grid, side)
        first = np.minimum(side-offset, grid)
        return ((base, first), (base+1, grid-first))

    mass = np.zeros(rows*cols, np.int64)
    for i, dy in borders(y, h, rows):
        for j, dx in borders(x, w, cols):
            live = (dy > 0) & (dx > 0)
            np.add.at(mass, i[live]*cols + j[live], dx[live]*dy[live])
    assert mass.min() >= 0 and mass.max() <= h*w
    assert mass.sum() == mask.sum() * rows * cols
    return mass


def join():
    manifest = RUNS / "mmad/manifest.jsonl"
    assert sha(manifest) == "7f66fdda6f3d3e8c872dd7f56e6339b00ce26344c823141fe5ae939ec0acd24b"
    queries = [json.loads(line) for line in manifest.open()]
    assert len({r["sha256"] for r in queries}) == len(queries) == 8366
    assert len({r["reference_sha256"] for r in queries}) == 3554
    lookup = defaultdict(list)
    for name in ("MVTec", "VisA"):
        path = HISTORY / "inputs" / (name + ".json")
        assert sha(path) == inputs()["data"][name]["sha256"]
        for old in read(path):
            if old["split"] == "test":
                lookup[old["sha256"]].append(old)

    records, seen, counts = {}, {}, Counter()
    for q in queries:
        old = lookup.get(q["sha256"], [])
        if q["source"] not in ("MVTec-AD", "VisA"):
            assert not old
            continue
        assert len(old) == 1
        r = old[0]
        assert r["source"] == {"MVTec-AD": "MVTec", "VisA": "VisA"}[q["source"]]
        assert r["category"] == q["category"]
        assert bool(r["gold"]) == (q["status"] == "abnormal")
        counts[q["source"], q["status"]] += 1
        if not r["gold"]:
            continue
        assert r["annotation_sha256"] == sha(r["mask_path"])
        with Image.open(r["mask_path"]) as im:
            assert im.mode == "L" and im.size == tuple(r["size"])
            mask = np.asarray(im) > 0
        area = int(mask.sum())
        assert area == r["area"] and area > 0
        assert abs(area/mask.size - r["fraction"]) < 1e-9
        micro = int(area) * 400 < mask.size
        assert micro == r["micro"]
        key = r["group_id"]
        assert seen.setdefault(key, (q["source"], q["category"], micro)) == (q["source"], q["category"], micro)
        mass = intersections(mask)
        nz = np.flatnonzero(mass)
        records[q["id"]] = dict(source=q["source"], category=q["category"], group=key, area=area,
                                shape=list(mask.shape), micro=micro, image=q["sha256"],
                                annotation=r["annotation_sha256"], cells=nz.tolist(), mass=mass[nz].tolist())
    assert len(records) == 2424 and len(seen) == 2423 and sum(r["micro"] for r in records.values()) == 845
    return records, counts


if __name__ == "__main__":
    result, counts = join()
    target = RUNS / "mmad/evaluation-regions.json"
    if not target.exists():
        put(target, result)
    assert read(target) == result
    print("matched", counts, "mask counts by source", Counter((r["source"], r["micro"]) for r in result.values()))
    print("content", digest(result), "SHA-256", sha(target))
