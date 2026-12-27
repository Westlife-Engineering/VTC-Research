"""R19. Fill unobserved support from the low-frequency first pass. No extra vision calls."""

import json
import numpy as np
from common import PRODUCTS, EXPAND, OUT, parent_file, save
from concordance.evaluate import donor
from evidence.verify import groups
from focus.patches import raw
from focus.score import lookup, candidate_maps, evaluate, combine
from scorecard import table
from synth.spatial import normalize, overlap, rerank


def fill(exterior, values, grid):
    dest = exterior.copy()
    np.put_along_axis(dest, grid, values, axis=1)
    return dest, np.broadcast_to(np.arange(576), dest.shape)


def main():
    source, check, r13 = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    prior = json.loads(parent_file(r13, "summary.json").read_text())
    records, draws = [], []
    rng = np.random.default_rng(32749)
    for p in PRODUCTS + EXPAND:
        rows, h, g, refs = groups(p)
        seq = rows + h
        x = raw(source, p, seq, 392)
        y = raw(source, p, seq, 672)
        arms = candidate_maps(x, y, *lookup(prior["index"][p], p, seq, refs))
        base = {k: arms[k] for k in ("wide", "absolute", "mean_true", "oracle")}
        lo, first = normalize(x.astype(float), 2)
        hi, _ = normalize(y.astype(float), 6)
        a = overlap(14, 24)
        scaled = (a @ lo.reshape(-1, 14, 14) @ a.T).reshape(-1, 576)
        outside = dict(outer=scaled, rotate=scaled[:, ::-1], other=rerank(scaled, donor(seq)), true=hi)
        for key in ("absolute", "mean_true", "oracle"):
            crop, ix = base[key]
            inner, _ = normalize(crop.astype(float), 6)
            for name, v in outside.items():
                base[key + "_" + name] = fill(v, inner, ix)
        results, d = evaluate(p, seq, g, first, base, check, rng)
        records.extend(results)
        draws.append(d)
    table("products.csv", records)
    total, intervals = combine(records, draws, "mean_true")
    _, alt = combine(records, draws, "absolute")
    for k in intervals:
        intervals[k]["absolute"] = alt[k]["absolute"]
    for k in ("wide", "absolute", "mean_true", "oracle"):
        assert total[k] == prior["total"][k]
    save("summary.json", dict(total=total, intervals=intervals, columns=["roc05", "micro", "fp", "win"]))


if __name__ == "__main__":
    main()
