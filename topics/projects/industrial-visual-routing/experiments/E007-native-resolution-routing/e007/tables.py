"""Assemble the E007 deliverables in results/ from the native measurements and the 672 x 672
reference.

    python -m e007.tables            # after every shard is complete
    python -m e007.tables --dry      # the whole assembly on the 672 x 672 reference, as if it were
                                     # the native run: every difference must then be exactly zero

  table1_same_config.csv      per configuration and dataset: native, 672 x 672 and the difference,
                              with denominators, realized visual rows and kept rows, and the archived
                              E006 file and row behind every 672 x 672 number
  table2_native_internal.csv  every configuration side by side at the native resolution
  table2_mapping_variants.csv each route under the other ways of carrying its quantities
  branches.csv                images per branch with their alarm outcomes
  products.csv                per product readings, with the 672 x 672 reading of the same product
  thresholds.csv              alarm thresholds; every one comes from calibration images
  grids.csv                   actual resolution, visual rows and kept rows per product
  scores_<dataset>.csv        per-image scores, signals, the prefix positions the routes read and the
                              default route decisions; e007.replay.load_scores replays every native
                              table from them
  signal_distribution.csv     routing signals per product and pooled, at both resolutions
  reference672.csv            the 672 x 672 readings recomputed from the E006 archives
  intervals_table1.csv        paired bootstrap: native minus 672 x 672
  intervals_table2.csv        paired bootstrap: a native configuration minus AP192, D or P61_160510
  intervals_variants.csv      paired bootstrap: a route under another way of carrying minus its default

The bootstrap draws themselves stay in the run tree; they can be rebuilt from the scores.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import time
from pathlib import Path

import numpy as np

from .bootstrap import DRAWS
from .common import DATASETS, EXP, R, log
from .replay import (BRANCH, CENTER, ROUTES, SIGNALS, VARIANT_LABEL, VARIANTS_USED, evaluate, grid_rows_for, load_native,
                     load_ref672, per_image_rows, route, write_csv)

EXT = EXP.parent / "E006-diversity-anomaly-suppression/extension"
P61 = EXT / "peak_prefix/results/comparison/representatives.csv"
P58 = EXT / "linked_concentration/results/comparison/representatives.csv"
P53 = EXT / "normal_switch/results/comparison/representatives.csv"
FIXED = EXT / "results/overview/fixed.csv"
METRICS = ("micro", "fp", "tp", "auroc", "ap")
FILES = dict(table1="table1_same_config.csv", table2="table2_native_internal.csv",
             variants="table2_mapping_variants.csv", branches="branches.csv", products="products.csv",
             thresholds="thresholds.csv", grids="grids.csv", reference672="reference672.csv",
             signals="signal_distribution.csv")


def rows_of(path):
    with Path(path).open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def published(config, ds):
    """The archived E006 reading of one configuration: values, file, and the row it sits in."""
    if config.startswith("P61_"):
        rows, key, file, want = rows_of(P61), "position", P61, config[4:]
    elif config.startswith("P58_"):
        rows, key, file, want = rows_of(P58), "position", P58, config[4:]
    elif config.startswith("P53_"):
        rows, key, file, want = rows_of(P53), "position", P53, config[4:]
    else:
        rows, key, file, want = rows_of(FIXED), "arm", FIXED, config
    hit = [r for r in rows if r[key] == want]
    assert len(hit) == 1, (config, ds, len(hit))
    prefix = "VisA" if ds == "VisA" else "MVTec"
    values = [float(hit[0][f"{prefix}_{name}"]) for name in ("micro", "fp", "tp", "AUROC", "AP")]
    return values, str(file.relative_to(EXP.parent)), f"{key}={want}"


def reading(result, j):
    return dict(micro=int(result["micro"][j]), fp=int(result["fp"][j]), tp=int(result["tp"][j]),
                auroc=float(result["auroc"][j]), ap=float(result["ap"][j]))


def hits(hit, label):
    return dict(micro=int((hit & (label == 1)).sum()), fp=int((hit & (label == 0)).sum()), tp=int((hit & (label > 0)).sum()))


def signal_rows(ds, phase, split, resolution):
    """Distribution of the routing signals inside every product: where the carried gates fall."""
    out = []
    for product in split.products:
        i = split.index[product]
        column = lambda key: split.sig[i, SIGNALS.index(key)]
        row = dict(dataset=ds, cohort=phase, product=product, resolution=resolution, images=len(i))
        for key in ("pkb", "tm", "ms", "cp31"):
            row[f"{key}_median"] = float(np.median(column(key)))
            row[f"{key}_q90"] = float(np.quantile(column(key), 0.9))
        row["share_risk_pkb"] = float((column("pkb") >= ROUTES["P61_160510"]["t"]).mean())
        row["share_risk_tm"] = float((column("tm") >= ROUTES["P58_95916"]["t"]).mean())
        row["share_concentrated"] = float((column("cp31") >= CENTER).mean())
        row["full_input_yes_rate"] = float((split.scores[i, -1] >= 0).mean())  # D is the last arm
        out.append(row)
    return out


POOL = "全部"


def pooled_signals(ds, phase, split, resolution):
    """The same shares over every calibration or test image of a dataset, whatever the product."""
    return dict(dataset=ds, cohort=phase, product=POOL, resolution=resolution, images=len(split.ids),
                share_risk_pkb=float((split.sig[:, SIGNALS.index("pkb")] >= ROUTES["P61_160510"]["t"]).mean()),
                share_risk_tm=float((split.sig[:, SIGNALS.index("tm")] >= ROUTES["P58_95916"]["t"]).mean()),
                share_concentrated=float((split.sig[:, SIGNALS.index("cp31")] >= CENTER).mean()),
                full_input_yes_rate=float((split.scores[:, -1] >= 0).mean()))


def transitions(now, was, label):
    """Alarm changes of one configuration between the two resolutions on the same images:
    what the native resolution adds and what it loses, for each label class."""
    out = {}
    for name, mask in (("micro", label == 1), ("normal", label == 0), ("positive", label > 0)):
        out[f"{name}_gain"] = int((now & ~was & mask).sum())
        out[f"{name}_loss"] = int((~now & was & mask).sum())
    return out


def assemble(native, reference):
    """All result tables of both datasets, and what the bootstrap needs."""
    out = {k: [] for k in (*FILES, "scores")}
    bootstrap = {}
    for ds in DATASETS:
        cal, test, rcal, rtest = native[ds]["cal"], native[ds]["test"], reference[ds]["cal"], reference[ds]["test"]
        for phase in ("cal", "test"):
            assert native[ds][phase].ids.tolist() == reference[ds][phase].ids.tolist(), \
                f"{ds} {phase}: the native run does not cover exactly the E006 images"
        names, columns, result, per_product, actions, cal_col = evaluate(cal, test, VARIANTS_USED)
        ref_names, ref_columns, ref, ref_products, ref_actions, ref_cal = evaluate(rcal, rtest, ("default",))
        plain = [j for j, n in enumerate(names) if "@" not in n]
        assert [names[j] for j in plain] == ref_names and result["micro_n"] == ref["micro_n"]
        label = test.label
        denominators = dict(micro_n=result["micro_n"], normal_n=result["normal_n"], positive_n=result["positive_n"],
                            calibration_images=len(cal.ids), test_images=len(test.ids))
        rows = sorted({int(x) for x in test.cells})
        kept = sorted({int(x) for x in test.keep})
        moved = {}
        for j in plain:
            name, r = names[j], plain.index(j)
            hit_now = np.concatenate([product["hit"][:, j] for product in per_product])
            hit_was = np.concatenate([product["hit"][:, r] for product in ref_products])
            moved[name] = transitions(hit_now, hit_was, label)
            for metric, key in (("micro", "micro"), ("fp", "normal"), ("tp", "positive")):
                assert moved[name][f"{key}_gain"] - moved[name][f"{key}_loss"] == int(result[metric][j]) - int(ref[metric][r])
        for j in plain:
            name, r = names[j], plain.index(j)
            now, was = reading(result, j), reading(ref, r)
            values, source, key = published(name, ds)
            assert [was["micro"], was["fp"], was["tp"]] == values[:3] and all(
                abs(a - b) <= 1e-9 for a, b in zip((was["auroc"], was["ap"]), values[3:])), (ds, name, was, values)
            out["table2"].append(dict(dataset=ds, config=name, **now, **denominators))
            out["table1"].append(dict(
                dataset=ds, config=name,
                **{f"native_{k}": v for k, v in now.items()},
                **{f"ref672_{k}": v for k, v in was.items()},
                **{f"delta_{k}": now[k] - was[k] for k in METRICS}, **moved[name],
                native_visual_rows=f"{rows[0]}-{rows[-1]}", native_kept_rows=f"{kept[0]}-{kept[-1]}",
                ref672_visual_rows=576, ref672_kept_rows=192, ref672_source_file=source, ref672_source_row=key,
                **denominators))
            out["reference672"].append(dict(dataset=ds, config=name, **was, source_file=source, source_row=key))
        for j, name in enumerate(names):
            if "@" in name:
                route_name, variant = name.split("@")
                out["variants"].append(dict(dataset=ds, route=route_name, variant=variant, variant_label=VARIANT_LABEL[variant],
                                            **reading(result, j), **denominators))
        for product, was in zip(per_product, ref_products, strict=True):
            p = product["product"]
            ti, ci = test.index[p], cal.index[p]
            lab, cells, keep = label[ti], int(test.cells[ti[0]]), int(test.keep[ti[0]])
            for j, name in enumerate(names):
                out["products"].append(dict(
                    dataset=ds, product=p, config=name, **hits(product["hit"][:, j], lab),
                    micro_n=product["micro"], normal_n=product["normal"], positive_n=product["positive"],
                    auroc=float(product["auroc"][j]), ap=float(product["ap"][j]),
                    visual_rows=cells, kept_rows=keep, calibration_images=len(ci), test_images=len(ti)))
                if "@" not in name:
                    r = plain.index(j)
                    out["products"][-1].update(
                        **{f"ref672_{k}": v for k, v in hits(was["hit"][:, r], lab).items()},
                        ref672_auroc=float(was["auroc"][r]), ref672_ap=float(was["ap"][r]))
                out["thresholds"].append(dict(
                    dataset=ds, product=p, config=name, calibration_images=len(ci),
                    threshold=float(result["cuts"][p][j]),
                    calibration_alarms=int((cal.scores[ci, cal_col[ci, j]] > result["cuts"][p][j]).sum())))
        allocations = [("native", cal, test, cal_col, columns, result["cuts"], actions)]
        allocations.append(("ref672", rcal, rtest, ref_cal, ref_columns, dict(ref["cuts"]), ref_actions))
        for resolution, csplit, tsplit, ccol, col, cuts, acts in allocations:
            rlabel = tsplit.label
            for key, action in acts.items():
                route_name, _, variant = key.partition("@")
                j = ref_names.index(key if variant != "default" else route_name) if resolution == "ref672" else \
                    names.index(key if variant != "default" else route_name)
                cal_action = route(csplit, ROUTES[route_name], variant)
                hit = np.zeros(len(action), dtype=bool)
                for product in tsplit.products:
                    ti = tsplit.index[product]
                    hit[ti] = tsplit.scores[ti, col[ti, j]] > cuts[product][j]
                for code, branch in BRANCH.items():
                    m, mc = action == code, cal_action == code
                    out["branches"].append(dict(
                        dataset=ds, resolution=resolution, route=route_name, variant=variant,
                        variant_label=VARIANT_LABEL[variant], branch=branch,
                        calibration_images=int(mc.sum()), test_images=int(m.sum()),
                        micro_n=int((m & (rlabel == 1)).sum()), normal_n=int((m & (rlabel == 0)).sum()),
                        positive_n=int((m & (rlabel > 0)).sum()), **hits(hit & m, rlabel)))
        for product in test.products:
            out["grids"].extend(grid_rows_for(ds, product, test, cal))
        out["scores"].extend(per_image_rows(ds, native[ds]))
        for phase, mine, was in (("cal", cal, rcal), ("test", test, rtest)):
            out["signals"] += signal_rows(ds, phase, was, "ref672") + signal_rows(ds, phase, mine, "native")
            out["signals"] += [pooled_signals(ds, phase, was, "ref672"), pooled_signals(ds, phase, mine, "native")]
        bootstrap[ds] = dict(
            names=ref_names, native=native[ds], reference=reference[ds],
            sources=[(cal, test, cal_col[:, plain], columns[:, plain]), (rcal, rtest, ref_cal, ref_columns)],
            cuts=[{p: result["cuts"][p][plain] for p in test.products}, dict(ref["cuts"])],
            point=[np.stack([result[k][plain] for k in METRICS], axis=-1),
                   np.stack([ref[k] for k in METRICS], axis=-1)],
            # every native configuration, the variants included, for variant minus default
            variants=dict(names=names, plain=plain, cal_columns=cal_col, columns=columns,
                          cuts={p: result["cuts"][p] for p in test.products},
                          point=np.stack([result[k] for k in METRICS], axis=-1)))
    return out, bootstrap


def main(results, draws=DRAWS, dry=False):
    """``dry`` runs the whole assembly on the 672 x 672 reference as if it were the native run."""
    from . import bootstrap as boot
    results = Path(results)
    began = time.time()
    native = {ds: load_ref672(ds) for ds in DATASETS} if dry else {ds: load_native(ds) for ds in DATASETS}
    reference = {ds: load_ref672(ds) for ds in DATASETS}
    out, tables = assemble(native, reference)
    for key, name in FILES.items():
        write_csv(results / name, out[key])
    if not dry:  # where the 672 x 672 reference came from: E006 run IDs and score hashes
        shutil.copyfile(R / "ref672" / "SOURCES.json", results / "reference672_sources.json")
    for ds in DATASETS:
        write_csv(results / f"scores_{ds}.csv", [r for r in out["scores"] if r["dataset"] == ds])
    table1, table2, variants = boot.run(tables, R / "bootstrap" / results.name, draws=draws)
    boot.write(results / "intervals_table1.csv", table1)
    boot.write(results / "intervals_table2.csv", table2)
    if variants:
        boot.write(results / "intervals_variants.csv", variants)
    log("tables written", results, f"{time.time() - began:.1f}s", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(EXP / "results"))
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.dry and Path(a.results) == EXP / "results":  # the rehearsal never overwrites the real tables
        a.results = str(R / "dry-results")
    main(a.results, a.draws, a.dry)
