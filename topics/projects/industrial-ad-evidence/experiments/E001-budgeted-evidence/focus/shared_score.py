"""R09. Local query, local or full reference encoding, identical support or a halo."""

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
    source, check, r02, r04, r07, *jobs = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    history = [json.loads(parent_file(run, "summary.json").read_text()) for run in (r02, r04, r07)]
    index = {json.loads(parent_file(run, "spec.json").read_text())["product"]: run for run in jobs}
    assert len(index) == len(jobs) == 6
    records, draws, deleted = [], [], []
    rng = np.random.default_rng(32749)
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
        for prior, keys in zip(
            history, [("native",), ("context", "normal", "clipped"), ("first", "average")], strict=True
        ):
            origin = read(prior["index"][p])
            for k in keys:
                arms[k] = origin[k]
        results, d = evaluate(p, seq, g, first, arms, check, rng)
        records.extend(results)
        draws.append(d)
        deleted.append(refit(first, arms, rows, g))
    table("products.csv", records)
    total, intervals = combine(records, draws, "first_halo")
    for key in ("native", "context", "normal", "first", "average", "wide"):
        assert total[key] == history[-1]["total"][key]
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
        ),
    )


if __name__ == "__main__":
    main()
