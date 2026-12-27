"""R17. Matched vs unmatched low-pass controls with address contrasts."""

import json
import numpy as np

from common import PRODUCTS, EXPAND, OUT, parent_file, save
from concordance.evaluate import donor
from evidence.verify import groups, mask_cells
from focus.patches import raw
from focus.score import lookup, candidate_maps, evaluate, combine
from scorecard import table
from synth.fuse import zscores
from vision.analyze import reduce


def main():
    source, check, r13, *jobs = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    prior = json.loads(parent_file(r13, "summary.json").read_text())
    index = {json.loads(parent_file(run, "spec.json").read_text())["product"]: run for run in jobs}
    assert len(index) == len(jobs) == 6
    records, draws, effects = [], [], []
    rng = np.random.default_rng(32749)
    keys = ("absolute", "mean_true")
    controls = ("blur", "matched", "reverse", "donor")
    for p in PRODUCTS + EXPAND:
        rows, h, g, refs = groups(p)
        seq = rows + h
        x = raw(source, p, seq, 392)
        y = raw(source, p, seq, 672)
        first = zscores(reduce(x, 2))
        cube, spec = lookup(index[p], p, seq, refs)
        assert spec["donor"] == donor(seq).tolist()
        arms = candidate_maps(x, y, cube, spec)
        original = candidate_maps(x, y, *lookup(prior["index"][p], p, seq, refs))
        arms.update({k: original[k] for k in keys})
        results, d = evaluate(p, seq, g, first, arms, check, rng)
        records.extend(results)
        draws.append(d)
        data = json.loads((OUT / (p + "-predictions.json")).read_text())
        pos = g["pos"]
        active = pos[g["tiny"][pos] & np.asarray(data["gate"])[pos]]
        if not len(active):
            continue
        masks = mask_cells([rows[i] for i in active], 24)
        for key in keys:

            def hit(name):
                peaks = np.asarray(data["peaks"][name])[active]
                return np.take_along_axis(masks, peaks, axis=1).sum(1) > 0

            baseline = hit(key)
            for c in controls:
                other = c + "_" + key
                ctrl = hit(other)
                for i, a, b in zip(active, baseline, ctrl, strict=True):
                    effects.append(
                        dict(id=seq[i]["id"], product=p, key=key, control=c, actual=int(a), alt=int(b))
                    )
    table("products.csv", records)
    table("hits.csv", effects)
    total, intervals = combine(records, draws, "mean_true")
    _, alt = combine(records, draws, "absolute")
    for k in intervals:
        intervals[k]["absolute"] = alt[k]["absolute"]
    for k in ("wide", *keys):
        assert total[k] == prior["total"][k]
    paired = {}
    for key in keys:
        for c in controls:
            both = [r for r in effects if r["key"] == key and r["control"] == c]
            counts = np.bincount([r["actual"] * 2 + r["alt"] for r in both], minlength=4)
            assert counts.sum() == 94
            paired[c + "_" + key] = counts.tolist()
    save(
        "summary.json",
        dict(
            total=total,
            intervals=intervals,
            paired=paired,
            index=index,
            columns=["roc05", "micro", "fp", "win"],
            cells=["neither", "control", "actual", "both"],
        ),
    )


if __name__ == "__main__":
    main()
