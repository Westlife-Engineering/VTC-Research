"""Annotation-only check before holdout. Do not consult model outputs or change splits."""

from shared.specs import *
from decimal import Decimal
from statistics import median
from collections import Counter
from trodo import project
from defects import sparsify
import numpy as np


def repair(s):
    if s["category"] != "analog" or not s["gold"]:
        return "skip", {}
    chars = [v for v in s["all_chars"] if v[0].isdigit()]
    if len(chars) < 6:
        return "five_annotations", {}
    largest = sorted(chars, key=lambda v: v[1][1] - v[1][3])[:6]
    seq = sorted(largest, key=lambda v: v[1][0] + v[1][2])
    if seq == s["verified_chars"]:
        return "agree", {}
    new = "".join(v[0] for v in seq)
    if Decimal(new) != Decimal(s["numeric"]):
        # A different partial glyph on the last wheel would change the mileage.
        assert len(s["gold"]) == 6 and s["gold"][:-1] == new[:-1]
        return "conflicting_wheel", {}
    assert new.lstrip("0") == s["gold"].lstrip("0")
    points = [((l + r) / 2, (t + b) / 2) for _, (l, t, r, b) in seq]
    heights = [b - t for _, (l, t, r, b) in seq]
    h = median(heights)
    distances = [math.dist(x, y) / h for x, y in zip(points, points[1:])]
    assert min(heights) / h >= 0.60 and max(heights) / h <= 1.50
    assert min(distances) > 0.5 and max(distances) < 1.8
    w, H = s["size"]
    maps = [project(b, w, H) for _, b in seq]
    fields = dict(
        gold=new,
        verified_chars=seq,
        char_maps=[sparsify(m) for m in maps],
        target=sparsify(np.sum(maps, axis=0)),
        char_height_672=h * 672 / H,
        leading=new.startswith("0"),
        reason="verified_wheel_geometry",
    )
    return ("leading" if new != s["gold"] else "position"), fields


def main():
    original = manifest("TRODO")
    examples = load(original)
    result = {}
    counts = Counter()
    for s in examples:
        why, patch = repair(s)
        if why == "skip":
            continue
        counts[s["split"] + "_" + why] += 1
        if why not in ("agree",):
            result[s["id"]] = dict(
                split=s["split"],
                group=s["group_id"],
                original=s["gold"],
                kind=why,
                changes=patch,
                annotation_sha256=s["annotation_sha256"],
            )
    assert sum(counts.values()) == 652
    assert counts["test_leading"] == 7 and counts["test_position"] == 5
    assert counts["dev_leading"] == 4 and counts["dev_position"] == 1
    # The frozen timing test still has exactly the same IDs and reference strings.
    real = load(R / "inputs/timing.json")["real"]["reading"]
    for cell in real.values():
        for r in cell:
            if r["id"] in result:
                assert result[r["id"]]["changes"].get("gold", r["truth"]) == r["truth"]
    obj = dict(base=digest(original), counts=dict(counts), by_id=result)
    target = R / "inputs/TRODO.review.json"
    if target.exists():
        assert load(target) == obj
    else:
        atomic(target, obj)
    print(digest(target), counts)


if __name__ == "__main__":
    main()
