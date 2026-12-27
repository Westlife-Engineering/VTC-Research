"""R04. Audit low-pass exterior context, relative coordinates and support clipping."""

import json
import numpy as np

from common import EXPAND, PRODUCTS, OUT, parent_file, save
from evidence.verify import groups
from focus.patches import raw
from focus.score import lookup, candidate_maps, evaluate, combine
from scorecard import table
from synth.fuse import zscores
from vision.analyze import reduce


def main():
    source, check, r02, *jobs = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    original = json.loads(parent_file(r02, "summary.json").read_text())
    index = {json.loads(parent_file(job, "spec.json").read_text())["product"]: job for job in jobs}
    assert len(index) == len(jobs) == 6
    records, draws = [], []
    rng = np.random.default_rng(32749)
    for p in PRODUCTS + EXPAND:
        rows, h, g, refs = groups(p)
        seq = rows + h
        x = raw(source, p, seq, 392)
        y = raw(source, p, seq, 672)
        first = zscores(reduce(x, 2))
        old_cube, old_spec = lookup(original["index"][p], p, seq, refs)
        old = candidate_maps(x, y, old_cube, old_spec)
        cube, spec = lookup(index[p], p, seq, refs)
        assert spec["source"] == source and np.array_equal(
            np.array(spec["origin"])[:, 0], np.array(old_spec["origin"])[:, 0]
        )
        arms = candidate_maps(x, y, cube, spec)
        for key in ("native", "lowpass"):
            arms[key] = old[key]
        # Excluding exterior reference cells can only increase a nearest distance
        # up to roundoff from the alternative GEMM shape.
        gap = arms["clipped"][0] - arms["full"][0]
        assert gap.min() > -3e-6
        stats, d = evaluate(p, seq, g, first, arms, check, rng)
        records.extend(stats)
        draws.append(d)
    table("products.csv", records)
    total, intervals = combine(records, draws, "context")
    for key in ("native", "lowpass", "wide", "full", "stop"):
        assert original["total"][key] == total[key]
    save(
        "summary.json",
        dict(index=index, total=total, intervals=intervals, columns=["roc05", "micro", "fp", "win"]),
    )


if __name__ == "__main__":
    main()
