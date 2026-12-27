"""R07. Object-level controls and sensitivity of high-resolution context gates."""

import json
import numpy as np

from common import EXPAND, PRODUCTS, OUT, parent_file, save
from evidence.verify import groups
from focus.patches import raw
from focus.score import lookup, candidate_maps, evaluate, combine
from scorecard import table
from synth.fuse import zscores
from synth.refit import schedules, exact
from vision.analyze import reduce


def refit(first, arms, rows, g):
    n = len(rows)
    pos = g["pos"]
    tiny = pos[g["tiny"][pos]]
    neg = g["neg"]
    keep = np.arange(16)
    data = {}
    for key, (heat, _) in arms.items():
        score = reduce(heat, 6)
        vals = []
        for drop in keep:
            k = keep[keep != drop]
            _, calls, alert = schedules(first, score, k)["near"]
            vals.append([alert[tiny].sum(), alert[neg].sum(), calls[16:n].sum(), alert[pos].sum()])
        data[key] = np.array(vals)
    return data


def main():
    source, check, r02, r04, *jobs = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    initial = json.loads(parent_file(r02, "summary.json").read_text())
    matched = json.loads(parent_file(r04, "summary.json").read_text())
    index = {json.loads(parent_file(run, "spec.json").read_text())["product"]: run for run in jobs}
    assert len(index) == len(jobs) == 6
    records, draws, deleted = [], [], []
    errors = []
    rng = np.random.default_rng(32749)
    for p in PRODUCTS + EXPAND:
        rows, h, g, refs = groups(p)
        seq = rows + h
        x = raw(source, p, seq, 392)
        y = raw(source, p, seq, 672)
        first = zscores(reduce(x, 2))

        def read(job):
            cube, spec = lookup(job, p, seq, refs)
            return candidate_maps(x, y, cube, spec)

        examples = read(index[p])
        original = read(initial["index"][p])
        context = read(matched["index"][p])
        for name in ("native", "lowpass", "opposite", "other"):
            examples[name] = original[name]
        for name in ("context", "reverse", "normal", "clipped"):
            examples[name] = context[name]
        stats, d = evaluate(p, seq, g, first, examples, check, rng)
        records.extend(stats)
        draws.append(d)
        deleted.append(refit(first, examples, rows, g))
        errors.extend(json.loads(parent_file(index[p], "summary.json").read_text())["checks"].values())
    table("products.csv", records)
    total, intervals = combine(records, draws, "first")
    for key in ("native", "lowpass", "context", "reverse", "normal", "clipped", "wide"):
        assert total[key] == matched["total"][key]
    out = {}
    for key in deleted[0]:
        v = np.stack([r[key] for r in deleted])
        out[key] = {k: exact(v[:, :, i]) for i, k in enumerate(("micro", "fp", "calls", "tp"))}
    error = dict(
        origins=len(errors),
        mean=float(np.mean([r["cosine_error"] for r in errors])),
        worst=max(r["worst"] for r in errors),
    )
    print(error)
    save(
        "summary.json",
        dict(
            index=index,
            total=total,
            intervals=intervals,
            columns=["roc05", "micro", "fp", "win"],
            checks=error,
            deleted=out,
        ),
    )


if __name__ == "__main__":
    main()
