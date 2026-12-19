"""One per-image table of every fraction, and the tables read from it.

``collect`` reads E007's committed scores (the fraction 1/3 and the full input) and every
finished E008 shard, and writes ``results/scores_<dataset>.csv`` and ``results/cost.csv``.
Everything downstream (``e008.intervals``, ``e008.report``, ``e008.figures``) reads that CSV
only, so every reading can be rebuilt from the repository once the run tree is gone.

A fraction that the stop cut short stays in for the products whose every image has it (``fractions.csv``).
Every reading is written exactly as it was measured, as E007's were. The model's yes and no are
log-probabilities whose difference lies on a grid of eighths up to last-bit float noise
(``grid.json``); readings on the same grid point are therefore not exact ties, and their order
under the threshold rule is settled by that noise, as in E007. ``on_grid`` snaps them to the grid
for the sensitivity check of ``e008.closeout checks``; it is never used for the tables.

    python -m e008.collect            # scores, cost, and the point tables
"""
from __future__ import annotations

import copy
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import (ARMS8, DATASETS, ENDPOINTS, E007_RESULTS, PREFIX, R, ROUTE_NAMES, ROUTES, SETS, SIGNALS,  # noqa: F401
                     budget, carried, load)
from e007.replay import BRANCH, Split, metrics, route, write_csv

EXP = Path(__file__).resolve().parents[1]
RESULTS = EXP / "results"
PAPER_ARMS = ("RAND", "UNIFORM", "NORM", "DIV")
FASTV = "FASTV"
ALL_ARMS = (*ENDPOINTS, SETS, *PAPER_ARMS, FASTV, "D")
LIBRARY = {arm: "用正常库" for arm in (*ENDPOINTS, SETS, *ROUTE_NAMES)}
LIBRARY.update({arm: "不用正常库" for arm in (*PAPER_ARMS, FASTV)})
LIBRARY["D"] = "全量输入"
KIND = {**{arm: "固定动作" for arm in ENDPOINTS}, SETS: "论文基线", **{arm: "论文基线" for arm in PAPER_ARMS},
        FASTV: "论文基线", "D": "全量输入", **{name: "路由" for name in ROUTE_NAMES}}
WAVE_OF = {"score": (*ENDPOINTS, SETS), "paper": PAPER_ARMS, "fastv": (FASTV,),
           "all": (*ENDPOINTS, SETS, *PAPER_ARMS, FASTV)}
METRICS = ("micro", "fp", "tp", "auroc", "ap")
BASE = ("dataset", "split", "id", "group_id", "category", "gold", "micro", "visual_rows")
VARIANTS = ("default", "cp_image")  # CP31 follows the kept rows, or the image as in E007
CP_KEYS = ("cp", "x41", "x41_plain", "x178", "x178_plain", "x180", "x180_plain")
GRID = 8.0  # the readings lie on a grid of eighths (the model's log-probabilities)
NEAR = 1e-4  # two readings closer than this lie on the same grid point


def collect(ds, on_grid=False):
    """Rows of one dataset in manifest order, the timing sums of every stage, the (fraction, arm)
    pairs that not every image has yet, the comparison with E007 and with readings taken twice,
    and how far the readings lie from the grid of eighths."""
    from e007.data import Dataset
    data = Dataset(ds)
    rows = {}
    with (E007_RESULTS / f"scores_{ds}.csv").open(newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row["dataset"] != ds:
                continue
            new = {key: row[key] for key in BASE}
            new["kept_3"], new["s_D"], new["cp@3"] = row["kept_rows"], row["s_D"], row["sig_cp31"]
            new.update({f"s_{arm}@3": row[f"s_{arm}"] for arm in ENDPOINTS})
            new.update({f"sig_{key}": row[f"sig_{key}"] for key in SIGNALS})
            new.update({f"x{p}@3": row[f"x{p}"] for p in PREFIX})
            new.update({f"x{p}_plain@3": row[f"x{p}_plain"] for p in PREFIX})
            rows[row["id"]] = new
    order = [s["id"] for s in data.cal] + [s["id"] for s in data.test]
    assert set(order) == set(rows), "E007's scores cover exactly the measured images"
    timing = defaultdict(lambda: [0.0, 0])
    repeat = dict(signals_compared=0, signals_not_identical=0, signals_max_gap=0.0, readings_compared=0,
                  readings_not_identical=0, readings_max_gap=0.0)
    grid = dict(readings=0, max_distance=0.0, off_grid=0)

    def add(key, value):
        timing[key][0] += value
        timing[key][1] += 1

    for kind, arms in WAVE_OF.items():
        for path in sorted((R / "out" / kind / ds).glob("*/*/*.jsonl")):
            key = path.stem
            if key.startswith("00") or not (R / "queue/done" / f"{key}.json").exists():
                continue  # a check shard, or a shard whose completion record is not published yet
            wave = load(R / "queue/done" / f"{key}.json").get("wave", kind)  # two waves share the kind "all"
            for line in path.read_text().splitlines():
                rec = json.loads(line)
                row = rows[rec["id"]]
                assert (row["split"], row["category"], row["gold"], row["micro"]) == (
                    rec["split"], rec["category"], str(rec["gold"]), str(int(rec["micro"]))), "manifest fields"
                assert int(row["visual_rows"]) == rec["n"], "visual rows differ from E007"
                for name, value in rec["seconds"].items():
                    add((wave, name), value)
                for name, value in rec.get("sig", {}).items():
                    # GPU arithmetic is not bit-reproducible on every image: a few signals differ from E007's
                    # in the last bits. Anything beyond that is a different pipeline.
                    gap = abs(value - float(row[f"sig_{name}"]))
                    repeat["signals_compared"] += 1
                    repeat["signals_not_identical"] += gap > 0
                    repeat["signals_max_gap"] = max(repeat["signals_max_gap"], gap)
                    repeat["signals_max_relative_gap"] = max(repeat.get("signals_max_relative_gap", 0.0), gap / max(1.0, abs(value)))
                    assert gap <= 1e-6 * max(1.0, abs(value)), f"signal {name} differs from E007 by {gap}"
                for d, part in rec["ratios"].items():
                    k = budget(rec["n"], int(d))  # a shard without a core selection records no k
                    assert part.get("k", k) == k, "kept row count"
                    row[f"kept_{d}"] = k
                    for arm, answer in part.items():
                        if isinstance(answer, dict) and "yes" in answer:
                            assert arm in arms, f"{arm} is not a {kind} arm"
                            name = f"s_{arm}@{d}"
                            kept = answer["length"] - int(rec["text"])
                            # UNIFORM keeps the regular grid closest to k: a few rows more or less
                            assert kept == k or arm == "UNIFORM", f"{arm} kept {kept} rows at 1/{d}, budget {k}"
                            if arm == "UNIFORM":
                                row[f"rows_UNIFORM@{d}"] = kept
                            again = answer["yes"] - answer["no"]
                            steps = again * GRID
                            grid["readings"] += 1
                            grid["max_distance"] = max(grid["max_distance"], abs(steps - round(steps)) / GRID)
                            grid["off_grid"] += abs(steps - round(steps)) > GRID * 1e-4
                            if on_grid:
                                again = round(steps) / GRID
                            if name in row:  # measured twice (a shard run again after a code change)
                                gap = abs(float(row[name]) - again)
                                repeat["readings_compared"] += 1
                                repeat["readings_not_identical"] += gap > 0
                                repeat["readings_max_gap"] = max(repeat["readings_max_gap"], gap)
                                assert gap <= 0.5, f"{name} of {rec['id']}: two readings {gap} apart"
                            row[name] = again
                            add((wave, f"readout:{arm}@{d}"), answer["seconds"])
                            add((wave, f"length:{arm}@{d}"), answer["length"])
                    if "select" in part:
                        add((wave, f"select:@{d}"), part["select"])  # selection time is summed, not kept per image
                    for name in ("k", *CP_KEYS):
                        if name in part:
                            row[f"kept_{d}" if name == "k" else f"{name}@{d}"] = part[name]
    ordered = [rows[i] for i in order]
    names = list(dict.fromkeys(key for row in ordered for key in row))
    missing = sorted(name for name in names if any(row.get(name) in (None, "") for row in ordered))
    return ordered, timing, missing, repeat, grid


class Positions:
    """x(k) of one image at one fraction, as far as the table keeps it: the positions the routes
    read. Any other position is a KeyError, not a wrong number."""

    def __init__(self, row, d, keep):
        self.keep = keep
        self.values = {int(carried(p, keep, "scaled")) - 1: int(row[f"x{p}@{d}"]) for p in PREFIX}
        self.values.update({min(p, keep) - 1: int(row[f"x{p}_plain@{d}"]) for p in PREFIX})

    def __len__(self):
        return self.keep

    def __getitem__(self, index):
        return self.values[index]


def has(row, names):
    return all(row.get(name) not in (None, "") for name in names)


def fractions_of(names):
    return sorted(int(name[5:]) for name in names if name.startswith("kept_")
                  and all(f"{key}@{name[5:]}" in names for key in CP_KEYS))


def make_split(mine, d, arms):
    """The rows of one split at one fraction. ``sig`` carries CP31 following the kept rows,
    ``sig_image`` E007's image-relative CP31."""
    keep = np.array([int(row[f"kept_{d}"]) for row in mine])
    image = np.array([[float(row[f"sig_{key}"]) for key in SIGNALS] for row in mine])
    follows = image.copy()
    follows[:, SIGNALS.index("cp31")] = [float(row[f"cp@{d}"]) for row in mine]
    split = Split(
        np.array([row["id"] for row in mine]), np.array([row["category"] for row in mine]),
        np.array([bool(int(row["gold"])) for row in mine]), np.array([bool(int(row["micro"])) for row in mine]),
        np.array([[float(row["s_D"] if arm == "D" else row[f"s_{arm}@{d}"]) for arm in arms] for row in mine]),
        follows, [Positions(row, d, int(row[f"kept_{d}"])) for row in mine],
        np.array([int(row["visual_rows"]) for row in mine]), keep, group=[row["group_id"] for row in mine])
    split.sig_image = image
    split.cp_budget = np.array([float(row[f"cp@{d}"]) for row in mine])
    split.real = {arm: np.array([int(row[f"rows_{arm}@{d}"]) for row in mine])  # rows a selection really kept
                  for arm in arms if has(mine[0], [f"rows_{arm}@{d}"])}
    return split


def owed_products(rows, categories, names):
    """Products that have a fraction's own readings (kept rows, CP31, the carried positions) but lack
    an arm there that another product of that fraction has: the stop kept their last shards from
    running. Product -> where and what is missing."""
    out = {}
    for d in fractions_of(names):
        own = [f"kept_{d}", *(f"{key}@{d}" for key in CP_KEYS)]
        here = [c for c in categories if all(has(row, own) for row in rows if row["category"] == c)]
        full = {arm for arm in ALL_ARMS if arm != "D" and any(
            all(has(row, [f"s_{arm}@{d}"]) for row in rows if row["category"] == c) for c in here)}
        for c in here:
            lack = sorted(arm for arm in full if not all(has(row, [f"s_{arm}@{d}"]) for row in rows if row["category"] == c))
            if lack:
                out.setdefault(c, []).append(f"1/{d}（{' '.join(lack)}）")
    return out


def read(ds, folder=RESULTS):
    """Per fraction: the fixed arms measured there and the calibration and test splits. A fraction
    cut short by the stop is read for the products whose every image has it (``products``;
    ``partial`` is then true) and, for the routes, the fraction 1/3 is also read on those products
    alone (``third``), so that every comparison stays on the same images. A product that owes an arm
    at a fraction it otherwise has (``owed_products``) is left out of the whole dataset."""
    with (Path(folder) / f"scores_{ds}.csv").open(newline="", encoding="utf-8") as fp:
        rows = [row for row in csv.DictReader(fp) if row["dataset"] == ds]
    names = list(rows[0])
    categories = list(dict.fromkeys(row["category"] for row in rows))
    owed = owed_products(rows, categories, names)
    rows = [row for row in rows if row["category"] not in owed]
    categories = [c for c in categories if c not in owed]
    out = {}
    for d in fractions_of(names):
        need = [f"kept_{d}", *(f"{key}@{d}" for key in CP_KEYS)]
        complete = [c for c in categories if all(has(row, need) for row in rows if row["category"] == c)]
        if not complete:
            continue
        arms = [arm for arm in ALL_ARMS if arm == "D" or all(has(row, [f"s_{arm}@{d}"])
                                                               for row in rows if row["category"] in complete)]
        entry = dict(arms=arms, products=complete, partial=complete != categories)
        for phase in ("cal", "test"):
            mine = [row for row in rows if row["split"] == phase and row["category"] in complete]
            assert len({row["id"] for row in mine}) == len(mine), "duplicate image"
            entry[phase] = make_split(mine, d, arms)
        out[d] = entry
    for d, entry in out.items():
        if entry["partial"] and 3 in out:  # the reference fraction on the products of a partial one
            entry["third"] = {phase: make_split([row for row in rows if row["split"] == phase
                                                 and row["category"] in entry["products"]], 3, out[3]["arms"])
                              for phase in ("cal", "test")}
    return out


def fraction_rows(table):
    """What each fraction of one dataset holds."""
    return [dict(fraction=f"1/{d}", arms=len(e["arms"]), arm_names=" ".join(e["arms"]), products=len(e["products"]),
                 partial=int(e["partial"]), calibration_images=len(e["cal"].ids), test_images=len(e["test"].ids))
            for d, e in sorted(table.items())]


def point(cal, test, arms, variant="default"):
    """Readings of the fixed arms and of every route. ``names`` carries the variant as a suffix."""
    columns = [np.tile(np.arange(len(arms)), (len(test.ids), 1))]
    cal_columns = [np.tile(np.arange(len(arms)), (len(cal.ids), 1))]
    names, actions = list(arms), {}
    for name in ROUTE_NAMES:
        a, b = copy.copy(test), copy.copy(cal)
        if variant != "default":
            a.sig, b.sig = a.sig_image, b.sig_image
        actions[name] = route(a, ROUTES[name])
        columns.append(actions[name][:, None])
        cal_columns.append(route(b, ROUTES[name])[:, None])
        names.append(name if variant == "default" else f"{name}@{variant}")
    columns, cal_columns = np.concatenate(columns, 1), np.concatenate(cal_columns, 1)
    result, per_product = metrics(cal, test, columns, cal_columns)
    return dict(names=names, columns=columns, cal_columns=cal_columns, result=result, per_product=per_product,
                actions=actions)


def value(result, metric, j):
    return int(result[metric][j]) if metric in ("micro", "fp", "tp") else float(result[metric][j])


def tie_counts(cal, test, p):
    """Per configuration: the test images whose reading lies on the grid point of their product's
    threshold. Whether one of them alarms is settled by last-bit float noise, except those equal to
    the threshold bit for bit, which never alarm. A tied test image that is not equal to the threshold
    alarms with about the share of the calibration readings on that point, other than the bit for bit
    equal ones, that lie above it (one added on each side, so that a point with no other reading gives
    one half); the count of these alarms has the standard deviation of that many such draws."""
    width = len(p["names"])
    out = dict(micro_on_cut=np.zeros(width, int), normal_on_cut=np.zeros(width, int),
               micro_on_cut_equal=np.zeros(width, int), normal_on_cut_equal=np.zeros(width, int),
               micro_on_cut_alarmed=np.zeros(width, int), normal_on_cut_alarmed=np.zeros(width, int),
               micro_sd=np.zeros(width), normal_sd=np.zeros(width))
    for product, cuts in p["result"]["cuts"].items():
        ci, ti = cal.index[product], test.index[product]
        label = test.label[ti]
        for j in range(width):
            score = cal.scores[ci, p["cal_columns"][ci, j]]
            on = np.abs(score - cuts[j]) < NEAR
            same = int((on & (score == cuts[j])).sum())
            share = float((on & (score > cuts[j])).sum() + 1) / (int(on.sum()) - same + 2)
            got = test.scores[ti, p["columns"][ti, j]]
            tied = np.abs(got - cuts[j]) < NEAR
            for name, mask in (("micro", label == 1), ("normal", label == 0)):
                n = int((tied & mask).sum())
                equal = int((tied & mask & (got == cuts[j])).sum())
                out[f"{name}_on_cut"][j] += n
                out[f"{name}_on_cut_equal"][j] += equal
                out[f"{name}_on_cut_alarmed"][j] += int((tied & mask & (got > cuts[j])).sum())
                out[f"{name}_sd"][j] += (n - equal) * share * (1 - share)
    out["micro_sd"], out["normal_sd"] = np.sqrt(out["micro_sd"]), np.sqrt(out["normal_sd"])
    return out


def curve_rows(ds, d, entry, variant="default"):
    arms, cal, test = entry["arms"], entry["cal"], entry["test"]
    p = point(cal, test, arms, variant)
    ties = tie_counts(cal, test, p)
    keep = test.keep
    rows = []
    for j, name in enumerate(p["names"]):
        route_name = name.split("@")[0]
        kind = KIND[route_name] if route_name in KIND else None
        assert kind is not None, name
        kept = test.cells if route_name == "D" else getattr(test, "real", {}).get(route_name, keep)  # what was really kept
        rows.append(dict(
            dataset=ds, fraction=f"1/{d}", kept_rows_min=int(kept.min()), kept_rows_max=int(kept.max()),
            kept_rows_mean=round(float(kept.mean()), 1), kept_share_mean=round(float((kept / test.cells).mean()), 5),
            config=name, kind=kind, library=LIBRARY[route_name],
            **{metric: value(p["result"], metric, j) for metric in METRICS},
            micro_on_cut=int(ties["micro_on_cut"][j]), micro_on_cut_equal=int(ties["micro_on_cut_equal"][j]),
            micro_on_cut_alarmed=int(ties["micro_on_cut_alarmed"][j]), micro_tie_sd=round(float(ties["micro_sd"][j]), 3),
            normal_on_cut=int(ties["normal_on_cut"][j]), normal_on_cut_equal=int(ties["normal_on_cut_equal"][j]),
            normal_on_cut_alarmed=int(ties["normal_on_cut_alarmed"][j]),
            normal_tie_sd=round(float(ties["normal_sd"][j]), 3),
            micro_n=p["result"]["micro_n"], normal_n=p["result"]["normal_n"], positive_n=p["result"]["positive_n"],
            calibration_images=len(cal.ids), test_images=len(test.ids)))
    return rows, p


def product_rows(ds, d, test, p):
    out = []
    for item in p["per_product"]:
        label = test.label[test.index[item["product"]]]
        micro, normal, positive = label == 1, label == 0, label > 0
        for j, name in enumerate(p["names"]):
            hit = item["hit"][:, j]
            out.append(dict(dataset=ds, fraction=f"1/{d}", product=item["product"], config=name,
                            kind=KIND[name.split("@")[0]], micro=int(micro.sum()), normal=int(normal.sum()),
                            positive=int(positive.sum()), micro_hit=int((hit & micro).sum()),
                            false_alarms=int((hit & normal).sum()), positive_hit=int((hit & positive).sum()),
                            auroc=float(item["auroc"][j]), ap=float(item["ap"][j])))
    return out


def threshold_rows(ds, d, cal, p):
    out = []
    for product, cuts in p["result"]["cuts"].items():
        ci = cal.index[product]
        for j, name in enumerate(p["names"]):
            score = cal.scores[ci, p["cal_columns"][ci, j]]
            out.append(dict(dataset=ds, fraction=f"1/{d}", product=product, config=name, cut=float(cuts[j]),
                            calibration_images=len(ci), calibration_alarms=int((score > cuts[j]).sum()),
                            kept_rows=int(cal.keep[ci[0]])))
    return out


def branch_rows(ds, table):
    """Per route and fraction: where its test images go, and how many take the same arm as at 1/3
    (on the same products when the fraction is a partial one)."""
    out = []
    reference = point(table[3]["cal"], table[3]["test"], table[3]["arms"])["actions"] if 3 in table else {}
    for d, entry in table.items():
        actions = point(entry["cal"], entry["test"], entry["arms"])["actions"]
        third = point(entry["third"]["cal"], entry["third"]["test"], table[3]["arms"])["actions"] \
            if entry["partial"] and "third" in entry else reference
        for name in ROUTE_NAMES:
            arms = actions[name]
            out.append(dict(dataset=ds, fraction=f"1/{d}", route=name, test_images=len(arms), products=len(entry["products"]),
                            partial=int(entry["partial"]),
                            **{f"share_{BRANCH[b]}": round(float((arms == b).mean()), 4) for b in range(6)},
                            same_arm_as_third=round(float((arms == third[name]).mean()), 4) if third else ""))
    return out


def gate_rows(ds, table):
    """What the carried quantities come to for each product and fraction."""
    out = []
    for d, entry in table.items():
        cal = entry["cal"]
        for product in cal.products:
            keep = int(cal.keep[cal.index[product][0]])
            out.append(dict(dataset=ds, fraction=f"1/{d}", product=product, visual_rows=int(cal.cells[cal.index[product][0]]),
                            kept_rows=keep, prefix_41=int(carried(41, keep, "scaled")),
                            prefix_178=int(carried(178, keep, "scaled")), prefix_180=int(carried(180, keep, "scaled")),
                            swaps_1=int(carried(1, keep, "scaled")), swaps_4=int(carried(4, keep, "scaled")),
                            cp_top=max(1, (keep + 2) // 4), cp_over=keep))
    return out


def cp_rows(ds, table):
    """CP31 per fraction on the normal calibration images and on the test images, against the gate."""
    from e007.replay import CENTER
    out = []
    for d, entry in table.items():
        for phase in ("cal", "test"):
            split = entry[phase]
            for label, values in (("follows_kept_rows", split.cp_budget), ("image_as_e007", split.sig_image[:, SIGNALS.index("cp31")])):
                out.append(dict(dataset=ds, fraction=f"1/{d}", split=phase, definition=label, images=len(values),
                                median=round(float(np.median(values)), 4), q05=round(float(np.quantile(values, 0.05)), 4),
                                q95=round(float(np.quantile(values, 0.95)), 4), gate_u=round(CENTER, 4), gate_u_exact=CENTER,
                                share_at_or_above_gate=round(float((values >= CENTER).mean()), 4)))
    return out


def cost_rows(ds, timing):
    out = []
    for (kind, name), (total, count) in sorted(timing.items()):
        stage, _, rest = name.partition(":")
        arm, _, d = rest.partition("@")
        out.append(dict(dataset=ds, wave=kind, stage=stage, arm=arm, fraction=f"1/{d}" if d else "",
                        mean=round(total / count, 6), count=count))
    return out


def build(folder=RESULTS, out=None, on_grid=False):
    """Write the per-image tables and every point table; return what was written."""
    out = Path(out) if out else folder
    out.mkdir(parents=True, exist_ok=True)
    curve, variants, products, thresholds, branches, gates, cps, cost, fractions, third, scope = [], [], [], [], [], [], [], [], [], [], []
    partial, repeats, grids = {}, {}, {}
    for ds in DATASETS:
        rows, timing, missing, again, grid = collect(ds, on_grid)
        partial[ds] = missing
        repeats[ds] = again
        grids[ds] = grid
        categories = list(dict.fromkeys(row["category"] for row in rows))
        # A column not every image has stays in the table only if some product has it on all of its
        # images: that fraction is then read for those products alone (``read``).
        shared = {name for name in missing
                  if any(all(row.get(name) not in (None, "") for row in rows if row["category"] == c) for c in categories)}
        for row in rows:
            for name in missing:
                if name not in shared:
                    row.pop(name, None)
        scope += [dict(dataset=ds, product=c, missing="；".join(v))
                  for c, v in owed_products(rows, categories, list(rows[0])).items()]
        write_csv(out / f"scores_{ds}.csv", rows)
        cost += cost_rows(ds, timing)
        table = read(ds, out)
        fractions += [dict(dataset=ds, **f) for f in fraction_rows(table)]
        for d, entry in table.items():  # the fraction 1/3 read on the products of a partial fraction
            if entry["partial"] and "third" in entry:
                third += [dict(row, on_products_of=f"1/{d}") for row in curve_rows(ds, 3, dict(entry["third"], arms=table[3]["arms"]))[0]]
        for d, entry in table.items():
            for variant in VARIANTS:
                made, p = curve_rows(ds, d, entry, variant)
                (curve if variant == "default" else variants).extend(made)
                if variant == "default":
                    products += product_rows(ds, d, entry["test"], p)
                    thresholds += threshold_rows(ds, d, entry["cal"], p)
        branches += branch_rows(ds, table)
        gates += gate_rows(ds, table)
        cps += cp_rows(ds, table)
        print(ds, "fractions", sorted(table), "arms", {d: len(e["arms"]) for d, e in table.items()}, "not complete yet", missing)
    for name, rows in (("curve", curve), ("variants", variants), ("products", products), ("thresholds", thresholds),
                       ("branches", branches), ("gates", gates), ("cp_distribution", cps), ("cost", cost),
                       ("fractions", fractions), ("third", third), ("scope", scope)):
        if rows:
            write_csv(out / f"{name}.csv", rows)
        elif name == "scope":
            (out / "scope.csv").unlink(missing_ok=True)  # nothing left out now: an earlier table's note must not stay
    (out / "repeat.json").write_text(json.dumps(repeats, indent=1, sort_keys=True) + "\n")
    if not on_grid:
        (out / "grid.json").write_text(json.dumps(grids, indent=1, sort_keys=True) + "\n")
    return dict(partial=partial, repeats=repeats, curve=len(curve), variants=len(variants))


if __name__ == "__main__":
    build()
