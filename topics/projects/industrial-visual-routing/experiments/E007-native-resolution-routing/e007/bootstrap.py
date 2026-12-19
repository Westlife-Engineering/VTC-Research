"""Paired bootstrap intervals with the E006 procedure: 2,000 draws, seed 42.

E006's ``stats_bootstrap6.py`` is loaded unmodified. Inside every product it redraws
the calibration groups and the test groups with replacement (test groups stratified
by the labels they contain) and takes the threshold again from the redrawn
calibration groups. Both resolutions and every configuration see the same draw, so
"native minus 672 x 672" and "configuration minus comparator" are paired
differences. Counts are pooled over products; AUROC and AP are product means. An
interval is the 2.5% and 97.5% quantile of the draws. Row 0 is the observed reading
and must equal the point estimates of ``e007.replay.metrics``. The routes are also read under
every other way of carrying their quantities, on the same draws, so "variant minus default" is
paired as well.

    python -m e007.tables            # writes intervals_table1.csv and intervals_table2.csv
"""
from __future__ import annotations

import copy
import csv
import importlib.util
import time
from pathlib import Path

import numpy as np

from .common import EXP, log, sha256_file

E006 = EXP.parent / "E006-diversity-anomaly-suppression"
DRAWS = 2000
SEED = 42
METRICS = ("micro", "fp", "tp", "auroc", "ap")
KEYS = ("micro_tp", "fp", "tp", "auroc", "ap")  # the same metrics in stats_bootstrap6
COMPARATORS = ("AP192", "D", "P61_160510")  # every native configuration against these


def load_e006():
    spec = importlib.util.spec_from_file_location("stats_bootstrap6", E006 / "stats_bootstrap6.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sb = load_e006()


def dataset_series(entry, draws, seed, with_variants=False):
    """Observed row and paired draws: (draws + 1, configurations, metrics, sources). With
    ``with_variants`` a second array of every native configuration, variants included:
    (draws + 1, all configurations, metrics)."""
    cal_native, test_native = entry["native"]["cal"], entry["native"]["test"]
    for phase in ("cal", "test"):
        mine, ref = entry["native"][phase], entry["reference"][phase]
        assert mine.ids.tolist() == ref.ids.tolist() and mine.group.tolist() == ref.group.tolist(), "paired image and group order"
    rng = tuple(np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    series = [[] for _ in entry["sources"]]
    every, variants = entry.get("variants"), []
    for product in test_native.products:
        saved = tuple(copy.deepcopy(g.bit_generator.state) for g in rng)
        for s, (cal, test, cal_columns, columns) in enumerate(entry["sources"]):
            for g, state in zip(rng, saved, strict=True):
                g.bit_generator.state = copy.deepcopy(state)
            ci, ti = cal.index[product], test.index[product]
            series[s].append(sb.product_estimates(
                cal.scores[ci[:, None], cal_columns[ci]], test.scores[ti[:, None], columns[ti]],
                test.label[ti], cal.group[ci].tolist(), test.group[ti].tolist(),
                entry["cuts"][s][product], draws, *rng))
        if every:  # the native splits again: the loop above left ``cal`` and ``test`` on its last source
            for g, state in zip(rng, saved, strict=True):
                g.bit_generator.state = copy.deepcopy(state)
            ci, ti = cal_native.index[product], test_native.index[product]
            variants.append(sb.product_estimates(
                cal_native.scores[ci[:, None], every["cal_columns"][ci]], test_native.scores[ti[:, None], every["columns"][ti]],
                test_native.label[ti], cal_native.group[ci].tolist(), test_native.group[ti].tolist(),
                every["cuts"][product], draws, *rng))
    values = [np.stack([a[k] for k in KEYS], axis=-1) for a in map(sb.aggregate, series)]
    array = np.stack(values, axis=-1)
    if not with_variants:
        return array
    assert every, "the entry carries no variants"
    every_series = sb.aggregate(variants)
    return array, np.stack([every_series[k] for k in KEYS], axis=-1)  # (draws + 1, all configurations, metrics)


def run(tables, out, draws=DRAWS, seed=SEED):
    """``tables``: per dataset, names, the native and reference splits with their
    column tables, the observed thresholds and point readings of both, the sources
    ``[(cal, test, calibration columns, test columns), ...]``, and (if present) the same for
    every native configuration under ``variants``."""
    table1, table2, table3 = [], [], []
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for ds, entry in tables.items():
        began = time.time()
        names = entry["names"]
        every = entry.get("variants")
        if every:
            array, all_array = dataset_series(entry, draws, seed, with_variants=True)
            assert np.isfinite(all_array).all(), "a draw without a defined reading"
            assert np.abs(all_array[0] - every["point"]).max() < 1e-9, "observed row differs from the point reading"
            assert np.array_equal(all_array[:, every["plain"]], array[:, :, :, 0]), "the variants do not see the draws of table 1"
            assert np.abs(all_array[1:, :, 0] - all_array[:-1, :, 0]).max() > 0
        else:
            array = dataset_series(entry, draws, seed)
        assert np.isfinite(array).all(), "a draw without a defined reading"
        for s, point in enumerate(entry["point"]):
            assert np.abs(array[0, :, :, s] - point).max() < 1e-9, "observed row differs from the point reading"
        native, reference = array[1:, :, :, 0], array[1:, :, :, 1]
        with (out / f"draws_{ds}.npz").open("wb") as fp:
            np.savez_compressed(fp, native=native, reference=reference, names=np.array(names), metrics=np.array(METRICS))
        for j, name in enumerate(names):
            for k, metric in enumerate(METRICS):
                a, b = native[:, j, k], reference[:, j, k]
                d = a - b
                table1.append(dict(dataset=ds, config=name, metric=metric, draws=draws, seed=seed,
                                   native_low=float(np.quantile(a, 0.025)), native_high=float(np.quantile(a, 0.975)),
                                   ref_low=float(np.quantile(b, 0.025)), ref_high=float(np.quantile(b, 0.975)),
                                   delta_low=float(np.quantile(d, 0.025)), delta_high=float(np.quantile(d, 0.975)),
                                   share_delta_up=float((d > 0).mean()), share_delta_down=float((d < 0).mean())))
        def interval(a, b, **keys):
            d = a - b
            return dict(**keys, draws=draws, seed=seed, delta_low=float(np.quantile(d, 0.025)),
                        delta_high=float(np.quantile(d, 0.975)), share_up=float((d > 0).mean()), share_down=float((d < 0).mean()))

        for j, name in enumerate(names):
            for comparator in COMPARATORS:
                c = names.index(comparator)
                if c == j:
                    continue
                for k, metric in enumerate(METRICS):
                    table2.append(interval(native[:, j, k], native[:, c, k], dataset=ds, config=name,
                                           comparator=comparator, metric=metric))
        if every:
            with (out / f"draws_{ds}_variants.npz").open("wb") as fp:
                np.savez_compressed(fp, native=all_array[1:], names=np.array(every["names"]), metrics=np.array(METRICS))
            for j, name in enumerate(every["names"]):
                route_name, _, variant = name.partition("@")
                if not variant:
                    continue
                d0 = every["names"].index(route_name)
                for k, metric in enumerate(METRICS):
                    table3.append(interval(all_array[1:, j, k], all_array[1:, d0, k], dataset=ds, route=route_name,
                                           variant=variant, comparator="default", metric=metric))
        log("bootstrap", ds, draws, "draws", len(names), "configurations",
            f"{len(every['names']) if every else 0} with the variants", f"{time.time() - began:.0f}s",
            "e006 module", sha256_file(E006 / "stats_bootstrap6.py")[:12])
    return table1, table2, table3


def write(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
