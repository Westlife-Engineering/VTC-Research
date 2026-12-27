"""R13. Exact full-grid replay and paired context controls."""

import json
import numpy as np

from common import PRODUCTS, EXPAND, OUT, parent_file, save
from evidence.verify import groups
from focus.patches import raw
from focus.score import lookup, candidate_maps, evaluate, combine
from focus.fixed_score import refit
from scorecard import table
from synth.fuse import zscores
from synth.refit import exact
from vision.analyze import reduce


def main():
    source, check, r04, r09, *jobs = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    prior = json.loads(parent_file(r09, "summary.json").read_text())
    clip = json.loads(parent_file(r04, "summary.json").read_text())
    index = {json.loads(parent_file(run, "spec.json").read_text())["product"]: run for run in jobs}
    assert len(index) == len(jobs) == 6
    records, draws, deleted = [], [], []
    rng = np.random.default_rng(32749)
    equal = {}
    for p in PRODUCTS + EXPAND:
        rows, h, g, refs = groups(p)
        seq = rows + h
        x = raw(source, p, seq, 392)
        y = raw(source, p, seq, 672)
        first = zscores(reduce(x, 2))

        def read(run):
            cube, spec = lookup(run, p, seq, refs)
            return candidate_maps(x, y, cube, spec)

        arms = read(index[p])
        control = read(prior["index"][p])
        for k in ("native_clip", "first_clip", "average_clip"):
            arms[k] = control[k]
        original = read(clip["index"][p])["clipped"][0]
        diff = arms["oracle"][0] - original
        meta = json.loads(parent_file(index[p], "summary.json").read_text())
        equal[p] = dict(
            n=meta["count"],
            exact=meta["exact"],
            map_mismatch=int((diff != 0).sum()),
            max=float(abs(diff).max()),
        )
        results, d = evaluate(p, seq, g, first, arms, check, rng)
        records.extend(results)
        draws.append(d)
        deleted.append(refit(first, arms, rows, g))
    table("products.csv", records)
    total, intervals = combine(records, draws, "mean_true")
    for key in ("wide", "first_clip", "native_clip", "average_clip"):
        assert total[key] == prior["total"][key]
    out = {}
    for name in deleted[0]:
        vals = np.stack([item[name] for item in deleted])
        out[name] = {k: exact(vals[:, :, i]) for i, k in enumerate(("micro", "fp", "calls", "tp"))}
    save(
        "summary.json",
        dict(
            total=total,
            intervals=intervals,
            deleted=out,
            index=index,
            columns=["roc05", "micro", "fp", "win"],
            equal=equal,
        ),
    )


if __name__ == "__main__":
    main()
