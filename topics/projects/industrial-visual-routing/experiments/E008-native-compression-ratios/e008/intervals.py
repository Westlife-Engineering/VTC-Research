"""Paired bootstrap intervals across fractions and configurations, with E006's procedure.

E006's ``stats_bootstrap6.py`` is loaded unmodified (through ``e007.bootstrap``): 2,000 draws,
seed 42. Inside every product it redraws the calibration groups and the test groups with
replacement and takes the threshold again from the redrawn calibration groups. Every fraction,
configuration and variant sees the same draw of its product, so a difference between two
fractions of one configuration, or between two configurations at one fraction, is paired. Counts
are pooled over products; AUROC and AP are product means. An interval is the 2.5% and 97.5%
quantile of the draws. Row 0 is the observed reading and must equal the point table. Besides every configuration against D
and against each comparator present, a route is compared with itself at 1/3 (``comparator``
``itself``) and a ``cp_image`` variant with the default reading of its route at the same fraction.

    python -m e008.intervals            # writes results/intervals.csv
"""
from __future__ import annotations

import copy
import csv
import time
from pathlib import Path

import numpy as np

from .collect import METRICS, RESULTS, VARIANTS, point, read
from .common import DATASETS, ROUTE_NAMES, R, log, sha256_file  # noqa: F401  (also puts E007 on the path)
from e007.bootstrap import DRAWS, E006, KEYS, SEED, sb

COMPARATORS = ("P61_160510", "AP192", "AN", "ST", "SETS", "RAND", "UNIFORM", "NORM", "DIV", "FASTV")


def sources(entry):
    """One column table for a fraction: the fixed arms once, then the routes under every variant."""
    arms = entry["arms"]
    points = [point(entry["cal"], entry["test"], arms, variant) for variant in VARIANTS]
    names = list(points[0]["names"])
    columns, cal_columns, observed = [points[0]["columns"]], [points[0]["cal_columns"]], []
    for i, p in enumerate(points):
        stack = np.stack([p["result"][m] for m in METRICS], axis=-1)
        observed.append(stack if i == 0 else stack[len(arms):])
        if i:
            names += p["names"][len(arms):]
            columns.append(p["columns"][:, len(arms):])
            cal_columns.append(p["cal_columns"][:, len(arms):])
    cuts = {product: np.concatenate([points[0]["result"]["cuts"][product]]
                                    + [p["result"]["cuts"][product][len(arms):] for p in points[1:]])
            for product in entry["test"].products}
    return dict(names=names, columns=np.concatenate(columns, 1), cal_columns=np.concatenate(cal_columns, 1),
                cuts=cuts, observed=np.concatenate(observed))


def dataset_series(table, draws=DRAWS, seed=SEED):
    """Per fraction an array (draws + 1, configurations, metrics); the draws are shared. A partial
    fraction has only its products; its ``third`` is the fraction 1/3 on the same products, drawn
    with the same draws."""
    rng = tuple(np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    points = {d: sources(entry) for d, entry in table.items()}
    reference = table.get(3, table[min(table)])  # the fraction 1/3 comes from E007 and is never partial
    assert not reference["partial"], "the reference fraction is complete"
    products = list(reference["test"].products)
    for entry in table.values():
        if not entry["partial"]:
            assert entry["cal"].ids.tolist() == reference["cal"].ids.tolist() \
                and entry["test"].ids.tolist() == reference["test"].ids.tolist(), "fractions cover the same images"
    series = {d: [] for d in table}
    for product in products:
        saved = tuple(copy.deepcopy(g.bit_generator.state) for g in rng)
        for d, entry in table.items():
            if product not in entry["test"].index:
                continue
            for g, state in zip(rng, saved, strict=True):
                g.bit_generator.state = copy.deepcopy(state)
            cal, test, src = entry["cal"], entry["test"], points[d]
            ci, ti = cal.index[product], test.index[product]
            series[d].append(sb.product_estimates(
                cal.scores[ci[:, None], src["cal_columns"][ci]], test.scores[ti[:, None], src["columns"][ti]],
                test.label[ti], cal.group[ci].tolist(), test.group[ti].tolist(), src["cuts"][product], draws, *rng))
    out, thirds = {}, {}
    for d, entry in table.items():
        aggregate = sb.aggregate(series[d])
        out[d] = np.stack([aggregate[k] for k in KEYS], axis=-1)
        assert np.isfinite(out[d]).all(), "a draw without a defined reading"
        assert np.abs(out[d][0] - points[d]["observed"]).max() < 1e-9, "observed row differs from the point table"
        moved = np.abs(out[d][1:] - out[d][:-1]).max(axis=(0, 1))  # per metric; a count can be flat on few products
        assert np.isfinite(moved).all() and moved.max() > 0, "the draws do not move"
        if 3 in table:
            kept = [p for p in products if p in table[d]["test"].index]  # every fraction carries the 1/3 readings
            drawn = [s for p, s in zip(products, series[3]) if p in kept]
            aggregate = sb.aggregate(drawn)
            observed = points[3]["observed"] if kept == products else sources(dict(
                table[3], cal=entry["third"]["cal"], test=entry["third"]["test"]))["observed"]
            thirds[d] = dict(names=points[3]["names"], array=np.stack([aggregate[k] for k in KEYS], axis=-1), observed=observed)
            assert np.abs(thirds[d]["array"][0] - thirds[d]["observed"]).max() < 1e-9, "third differs from the point table"
    return out, points, thirds


def interval(a, b, **keys):
    d = a - b
    return dict(**keys, draws=len(a), seed=SEED, delta_low=float(np.quantile(d, 0.025)),
                delta_high=float(np.quantile(d, 0.975)), share_up=float((d > 0).mean()), share_down=float((d < 0).mean()),
                excludes_zero=bool(np.quantile(d, 0.025) > 0 or np.quantile(d, 0.975) < 0))


def rows_for(ds, d, array, names, third, observed):
    out = []
    index = {name: j for j, name in enumerate(names)}

    def paired(column, other, metric, **keys):
        row = interval(column, other, metric=metric, **keys)
        k = METRICS.index(metric)
        row["delta"] = float(observed[index[keys["config"]], k] - observed[index[keys["comparator"]], k]) \
            if keys["comparator_fraction"] == keys["fraction"] else float("nan")
        return row
    for j, name in enumerate(names):
        base = name.split("@")[0]
        for k, metric in enumerate(METRICS):
            column = array[1:, j, k]
            if base != "D" and "D" in index:
                out.append(paired(column, array[1:, index["D"], k], metric, dataset=ds, fraction=f"1/{d}", config=name,
                                  comparator="D", comparator_fraction=f"1/{d}"))
            if name == base:  # every configuration against each comparator present; a variant only against its default
                for comparator in COMPARATORS:
                    if comparator in index and index[comparator] != j:
                        out.append(paired(column, array[1:, index[comparator], k], metric, dataset=ds, fraction=f"1/{d}",
                                          config=name, comparator=comparator, comparator_fraction=f"1/{d}"))
            if base in ROUTE_NAMES and third is not None and d != 3 and name in third["names"]:
                row = interval(column, third["array"][1:, third["names"].index(name), k], dataset=ds, fraction=f"1/{d}",
                               config=name, comparator="itself", comparator_fraction="1/3", metric=metric)
                row["delta"] = float(observed[j, k] - third["observed"][third["names"].index(name), k])
                out.append(row)
            if name != base and base in index:  # a variant against the default reading of the same route
                out.append(paired(column, array[1:, index[base], k], metric, dataset=ds, fraction=f"1/{d}",
                                  config=name, comparator=base, comparator_fraction=f"1/{d}"))
    return out


def build(folder=RESULTS, draws=DRAWS, seed=SEED, out=None, keep=None):
    out = Path(out) if out else folder
    rows = []
    for ds in DATASETS:
        began = time.time()
        table = read(ds, folder)
        arrays, points, thirds = dataset_series(table, draws, seed)
        if keep:
            Path(keep).mkdir(parents=True, exist_ok=True)
            with (Path(keep) / f"draws_{ds}.npz").open("wb") as fp:
                np.savez_compressed(fp, **{f"d{d}": arrays[d][1:] for d in arrays},
                                    **{f"names{d}": np.array(points[d]["names"]) for d in arrays}, metrics=np.array(METRICS))
        for d in sorted(arrays):
            rows += rows_for(ds, d, arrays[d], points[d]["names"], thirds.get(d), points[d]["observed"])
        log("intervals", ds, draws, "draws", len(arrays), "fractions", f"{time.time() - began:.0f}s",
            "e006 module", sha256_file(E006 / "stats_bootstrap6.py")[:12])
    if rows:
        with (out / "intervals.csv").open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return rows


if __name__ == "__main__":
    build(keep=R / "intervals" if R.exists() else None)  # never recreates the run tree after the cleanup
