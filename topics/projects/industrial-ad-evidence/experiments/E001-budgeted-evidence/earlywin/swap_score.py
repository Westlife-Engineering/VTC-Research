"""K19. Workpiece-paired conditional intervals for K18 fixed assignment vectors."""

import csv
import numpy as np
from common import metrics, parent_file, save, sha
from earlywin.core import PRODUCTS6, population
from earlywin.score import paired_roc, top2, readpos
from earlywin.swap import ARMS
from evidence.verify import mask_cells
from scorecard import read, parents, roc_weights, table
from vision.analyze import reduce

SWAPS = ("shift1", "shift5", "shift11")
ARMS_ALL = ARMS + ("center",)


def load(job, p, rows, check):
    data = np.load(parent_file(job, p + ".npy"))
    for r, x in zip(rows, data, strict=True):
        assert sha(x.tobytes()) == check[r["id"]]
    return data


def compare(q, v):
    return {m: q[m].astype(float) - v[m].astype(float) for m in q}


def avg(seq):
    return {k: np.mean([s[k] for s in seq], 0) for k in seq[0]}


def main():
    k18, k15 = parents()[:2]
    a, b = read(k18), read(k15)
    assert a["n"] == b["n"] == 602 and tuple(a["arms"]) == ARMS
    checks = [
        {r["id"]: r["sha"] for r in csv.DictReader(parent_file(j, "checks.csv").open())} for j in (k18, k15)
    ]
    products = []
    allboot = []
    deltas = []
    nulls = []
    n = 4000
    for pid, p in enumerate(PRODUCTS6):
        refs, rows = population(p)
        maps = load(k18, p, rows, checks[0])
        control = load(k15, p, rows, checks[1])
        assert np.array_equal(maps[:, 0], control[:, b["arms"].index("mean_cache_both"), 2])
        cells = {arm: maps[:, i] for i, arm in enumerate(ARMS)}
        cells["center"] = control[:, b["arms"].index("fixed_cache_both"), 2]
        scores = {arm: reduce(x, 2) for arm, x in cells.items()}
        save(
            p + "-predictions.json",
            dict(ids=[r["id"] for r in rows], scores={arm: x.tolist() for arm, x in scores.items()}),
        )
        tiny = np.array([r["tiny"] for r in rows], bool)
        label = np.array([r["label"] for r in rows], bool)
        neg = ~label
        neg[:16] = False
        mask = mask_cells([r for r in rows if r["tiny"]], 14)
        own = cells["own"] > -1e3
        # Every other donor from the same product dev split, excluding the query.
        cov = mask @ own[16:].astype(float).T
        same = cov[np.arange(len(mask)), np.flatnonzero(tiny[16:])]
        expected = ((cov > 0).sum(1) - (same > 0)) / (cov.shape[1] - 1)
        nulls.append(
            dict(
                product=p,
                n=len(mask),
                own=int((same > 0).sum()),
                other=float(expected.sum()),
                unique=int(len(np.unique(own[16:], axis=0))),
            )
        )
        rocs = paired_roc(scores, neg, tiny, [8162, pid], n)
        rng = np.random.default_rng([9881, pid])
        indices = {
            key: rng.integers(int(group.sum()), size=(n, int(group.sum())))
            for key, group in [("tiny", tiny), ("neg", neg)]
        }
        observed = {}
        boot = {}
        reference = scores["own"][16:] > max(scores["own"][:16])
        for arm, z in scores.items():
            sel = cells[arm] > -1e3
            assert (sel.sum(1) == 96).all()
            if arm in SWAPS:
                assert np.array_equal(sel[16:].sum(0), own[16:].sum(0))
                assert np.array_equal(sel[:16].sum(0), own[:16].sum(0))
            source = sel[tiny]
            alarm = z > z[:16].max()
            hit = readpos(mask, top2(cells[arm][tiny])).any(1)
            covered = (source * mask).sum(1) > 0
            rec, _ = metrics(z[16:], label[16:], tiny[16:], z[:16], reference)
            rec.update(
                product=p,
                arm=arm,
                covered=int(covered.sum()),
                hit=int(hit.sum()),
                hit_and_alert=int((hit & alarm[tiny]).sum()),
                roc05=float(roc_weights(z, neg)[tiny].mean()),
                identical=int((sel[16:] == own[16:]).all(1).sum()),
                same_cells=int((sel[16:] & own[16:]).sum()),
                fixed_micro=int((z[tiny] > max(scores["own"][:16])).sum()),
                fixed_fp=int((z[neg] > max(scores["own"][:16])).sum()),
            )
            products.append(rec)
            observed[arm] = {k: np.array(rec[k]) for k in ("roc05", "micro", "hit", "covered", "fp")}
            boot[arm] = dict(
                roc05=rocs[arm],
                micro=alarm[tiny][indices["tiny"]].sum(1),
                hit=hit[indices["tiny"]].sum(1),
                covered=covered[indices["tiny"]].sum(1),
                fp=alarm[neg][indices["neg"]].sum(1),
            )
        observed["swap_mean"] = avg([observed[s] for s in SWAPS])
        boot["swap_mean"] = avg([boot[s] for s in SWAPS])
        deltas.append({arm: compare(observed["own"], x) for arm, x in observed.items()})
        allboot.append({arm: compare(boot["own"], x) for arm, x in boot.items()})
    table("products.csv", products)
    table("coverage.csv", nulls)
    summary = []
    for arm in ARMS_ALL:
        rows = [r for r in products if r["arm"] == arm]
        r = dict(
            arm=arm,
            auc=float(np.mean([z["auc"] for z in rows])),
            roc05=float(np.mean([z["roc05"] for z in rows])),
        )
        for name in (
            "micro",
            "fp",
            "tp",
            "micro_up",
            "micro_down",
            "covered",
            "hit",
            "hit_and_alert",
            "identical",
            "fixed_micro",
            "fixed_fp",
        ):
            r[name] = sum(z[name] for z in rows)
        r["mean_overlap"] = sum(z["same_cells"] for z in rows) / 506 / 96
        summary.append(r)
    table("summary.csv", summary)
    pairs = []
    for arm in (*ARMS_ALL[1:], "swap_mean"):
        for col in ("roc05", "micro", "fp", "hit", "covered"):
            agg = np.mean if col == "roc05" else np.sum
            diff = np.stack([z[arm][col] for z in deltas])
            leave = [agg(np.delete(diff, j)) for j in range(6)]
            samples = agg([z[arm][col] for z in allboot], axis=0)
            lo, hi = np.quantile(samples, [0.025, 0.975])
            pairs.append(
                dict(
                    base=arm,
                    metric=col,
                    own_minus_base=agg(diff),
                    lo=lo,
                    hi=hi,
                    min_leave=min(leave),
                    max_leave=max(leave),
                )
            )
    table("paired.csv", pairs)
    save(
        "summary.json",
        dict(
            summary=summary,
            coverage=nulls,
            interval="Conditional on fixed donor assignments and fit, stratified within-product resampling, 4000 draws",
        ),
    )


if __name__ == "__main__":
    main()
