"""How much uncertainty in alarm changes comes from the normal calibration set?"""

from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import sys, math
import numpy as np
from shared.evidence import raw_rows, prepared, parentruns, atomic
from shared.statistics_utils import read, write, weights, ci
from analysis_core import verified_file
from quality import bootstrap_cutoffs, bootstrap_alarm
from threshold_precision import full_cutoffs
from timing_health import labels


def index(run, d, split, source, arms):
    cells = {i["id"]: n for n, i in enumerate(source)}
    assert len(cells) == len(source)
    found = {(a, b): np.full(len(cells), np.nan) for a in arms for b in ("eager", "sdpa")}
    for pair in raw_rows(verified_file(run, f"{d}-{split}.jsonl.gz")):
        for b in ("eager", "sdpa"):
            r = pair[b]
            a = r["arm"]
            pos = cells[r["id"]]
            x = source[pos]
            assert (
                all(r[t] == x[t] for t in ("category", "source", "split", "gold"))
                and r["group"] == x["group_id"]
            )
            assert not np.isfinite(found[a, b][pos])
            found[a, b][pos] = r["s"]
    assert all(np.isfinite(k).all() for k in found.values())
    return found


def compare(run, scale, d, book, prev, named, entries):
    normal = prepared(d, "cal")
    sample = prepared(d, "test")
    arms = labels(scale)
    w = weights(sample)
    y = np.array([s["gold"] for s in sample], bool)
    groups = np.array([s["category"] for s in sample])
    species = np.array([s["category"] for s in normal])
    assert set(groups) == set(species) and not {s["group_id"] for s in normal} & {
        s["group_id"] for s in sample
    }
    ref = index(run, d, "cal", normal, arms)
    val = index(run, d, "test", sample, arms)
    pools = defaultdict(list)
    for j, c in enumerate(sorted(set(groups))):
        mask = np.flatnonzero(groups == c)
        sel = np.flatnonzero(species == c)
        wc = weights([normal[i] for i in sel], seed=np.random.SeedSequence([42, 1, j]))
        for a in arms:
            th = {b: bootstrap_cutoffs(ref[a, b][sel], wc) for b in ("eager", "sdpa")}
            for b, t in th.items():
                assert t[0] == book[scale, b, d, c, a]
            for role, b, threshold in [
                ("base", "eager", "eager"),
                ("carried", "sdpa", "eager"),
                ("own", "sdpa", "sdpa"),
            ]:
                for how in ("fixed", "joint"):
                    t = th[threshold]
                    if how == "fixed":
                        t = np.full_like(t, t[0])
                    pair = bootstrap_alarm(val[a, b][mask], y[mask], w[:, mask], t)
                    for k, ds in zip(("recall", "fpr"), pair, strict=True):
                        pools[a, role, how, k].append(ds)
    avg = {k: np.mean(v, axis=0) for k, v in pools.items()}
    for a in arms:
        for k in ("recall", "fpr"):
            for stage, before, after in [
                ("reuse", "base", "carried"),
                ("reestimate", "base", "own"),
                ("update", "carried", "own"),
            ]:
                row = dict(
                    scale=scale,
                    source=d,
                    arm=a,
                    stage=stage,
                    metric=k,
                    categories=len(set(groups)),
                    calibration=len(normal),
                    positive=int(y.sum()),
                    negative=int((~y).sum()),
                )
                values = []
                for how in ("fixed", "joint"):
                    shift = avg[a, after, how, k] - avg[a, before, how, k]
                    r = ci(shift)
                    assert r["valid_reps"] == 2000
                    values.append(r["value"])
                    row[how + "_low"] = r["low"]
                    row[how + "_high"] = r["high"]
                    row[how + "_valid"] = r["valid_reps"]
                    if how == "fixed" and stage == "reestimate":
                        p = named[d, a, k]
                        for i, field in (
                            ("value", "delta"),
                            ("low", "delta_low"),
                            ("high", "delta_high"),
                        ):
                            assert math.isclose(r[i], float(p[field]), abs_tol=1e-9)
                assert values[0] == values[1]
                assert math.isclose(
                    values[0], float(prev[scale, d, a, stage][k + "_delta"]), abs_tol=1e-9
                )
                row["delta"] = values[0]
                entries.append(row)


def main():
    dest = Path(sys.argv[1])
    r3, r7, transfer, exact = parentruns()
    book = full_cutoffs(verified_file(exact, "thresholds_exact.csv"))
    prev = {
        (r["scale"], r["source"], r["arm"], r["stage"]): r
        for r in read(verified_file(transfer, "transfer.csv"))
    }
    rows = []
    for scale, p in (("3B", r3), ("7B", r7)):
        named = {(r["source"], r["arm"], r["metric"]): r for r in read(verified_file(p, "quality.csv"))}
        for d in ("KSDD2", "MVTec", "VisA"):
            compare(p, scale, d, book, prev, named, rows)
            print(scale, d, len(rows), flush=True)
    assert len(rows) == 360
    write(dest / "calibration_intervals.csv", rows)
    atomic(
        dest / "summary.json",
        dict(
            entries=len(rows),
            seed=42,
            reps=2000,
            point_mismatches=0,
            matched_fixed_intervals=120,
            exploratory=True,
            scope="paired normal-group resampling independent of test draws, shared across methods and backends",
        ),
    )


if __name__ == "__main__":
    main()
