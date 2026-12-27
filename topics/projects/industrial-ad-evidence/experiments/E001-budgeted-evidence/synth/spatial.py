"""D15. Match physical area, retaining each map's value histogram under placebos."""

import json
import numpy as np

from common import OUT, PRODUCTS, EXPAND, parent_file, save
from concordance.evaluate import assess, donor, select
from evidence.verify import groups, mask_cells
from scorecard import table
from support.score import changes, compare, bootstrap
from synth.fuse import zscores
from vision.analyze import reduce


def overlap(source, target):
    # Integer coordinates on [0, source*target] independently on each axis.
    start = np.arange(source)[None, :] * target
    left = np.arange(target)[:, None] * source
    shared = np.minimum(start + target, left + source) - np.maximum(start, left)
    matrix = np.maximum(shared, 0) / source
    np.testing.assert_allclose(matrix.sum(1), 1)
    np.testing.assert_allclose(matrix.sum(0), target / source)
    return matrix


def rerank(x, alt):
    order = np.argsort(x[alt], axis=1, kind="stable")
    moved = np.empty_like(x)
    np.put_along_axis(moved, order, np.sort(x, axis=1), axis=1)
    assert np.array_equal(np.sort(x, axis=1), np.sort(moved, axis=1))
    return moved


def normalize(grid, k):
    scores = reduce(grid, k)
    return (grid - scores[:16].mean()) / scores[:16].std(), zscores(scores)


def candidates(lo, hi, alt):
    low, first = normalize(lo.astype(float), 2)
    high, second = normalize(hi.astype(float), 6)
    a = overlap(14, 24)
    proj = (a @ low.reshape(-1, 14, 14) @ a.T).reshape(-1, 576)
    assert np.allclose(low.mean(1), proj.mean(1))
    ix_hi, backup = select(high, 6)
    assert np.allclose(backup, second)
    output = {
        "hi": (ix_hi, second),
        "first": (None, first),
        "late": (ix_hi, (first + second) / 2),
        "projected": select(proj, 6),
    }
    for key, plane in [("same", proj), ("rotate", proj[:, ::-1]), ("donor", rerank(proj, alt))]:
        ix, score = select((plane + high) / 2, 6)
        output[key] = (ix, score)
        # Keep the two peak maps separate, but use one to choose where to read.
        guided = np.take_along_axis(high, np.argsort(-plane, axis=1, kind="stable")[:, :6], axis=1)
        output[key + "_guide"] = (None, (first + guided.mean(1)) / 2)
    for key in ("late", "same", "rotate", "donor"):
        x = output[key][1]
        output[key + "_high"] = (None, np.where(first > 1, x, first))
        output[key + "_refit_high"] = (None, np.where(first > 1, zscores(x), first))
    return output


def product(p, source, check):
    rows, h, g, _ = groups(p)
    ids = [r["id"] for r in rows + h]
    prior = json.loads(parent_file(check, p + ".json").read_text())
    assert prior["ids"] == ids
    grids = []
    for side in (392, 672):
        meta = json.loads(parent_file(source, f"{p}-{side}.json").read_text())
        assert meta["ids"] == ids and meta["channels"][0] == "direct"
        x = np.load(parent_file(source, f"{p}-{side}.npy"))
        grids.append(x[:, 0])
    alt = donor(rows + h)
    arms = candidates(*grids, alt)
    for key, k in [
        ("first", "stop"),
        ("hi", "b20.6.alone"),
        ("late", "b20.6.always"),
        ("late_high", "b20.6.high"),
    ]:
        assert np.array_equal(arms[key][1], prior["scores"][k])
    save(
        p + ".json",
        dict(
            ids=ids,
            donors=alt.tolist(),
            arms={
                k: dict(scores=v.tolist(), ix=None if ix is None else ix.tolist())
                for k, (ix, v) in arms.items()
            },
        ),
    )
    counts = mask_cells([rows[i] for i in g["pos"]], 24)
    stats, paired = {}, {}
    for key, (ix, v) in arms.items():
        stats[key], paired[key] = assess(p, 672, key, ix, v, rows, h, g, counts)
    return stats, paired


def main():
    source, check = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    outputs, focus = [], {}
    products = PRODUCTS + EXPAND
    for p in products:
        stats, samples = product(p, source, check)
        outputs.extend(stats.values())
        focus[p] = {key: compare(samples["same"], samples[key]) for key in ("rotate", "donor", "hi", "late")}
    table("products.csv", outputs)
    summary = {}
    for key in stats:
        rows = [r for r in outputs if r["arm"] == key]
        sums = ("micro", "fp", "win", "near_win", "tiny_hit", "tiny_alert_hit", "null")
        means = ("tiny_roc05", "auc_all", "tiny_pixel", "tiny_joint05")
        total = summary[key] = {k: sum(r[k] for r in rows) for k in sums if k in rows[0]}
        total.update({k: float(np.mean([r[k] for r in rows])) for k in means if k in rows[0]})
        print(key, *[round(total.get(k, 0), 4) for k in sums + means])
    keys = list(focus[products[0]])
    intervals = bootstrap(focus, keys)
    delta = {}
    for key in keys:
        vals = {k: np.concatenate([focus[p][key][k] for p in products]) for k in focus[products[0]][key]}
        delta[key] = dict(**changes(vals), **intervals[key])
    save("summary.json", dict(total=summary, aligned_minus=delta))


if __name__ == "__main__":
    main()
