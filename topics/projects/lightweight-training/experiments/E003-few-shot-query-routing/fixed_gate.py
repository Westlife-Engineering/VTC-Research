"""CPU-only paired three-question audit at sealed per-arm dev1 visibility thresholds."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re

import numpy as np

import analysis_record
import dispatch
import engine as e
import formal_stats as stats
import quality
import utilization


_STRATA = dict(visible=96, normal=48, invisible=48)
_DRAWS = 2000


def select_pairs(receipt, requested=()):
    """Take the exact ordered contrasts from one receipt, or name its arms explicitly."""
    arms = receipt["arms"]
    pairs = [tuple(pair) for pair in (requested or receipt["contrasts"])]
    e.check(pairs and all(len(pair) == 2 and pair[0] != pair[1] and
                         all(isinstance(name, str) and name in arms for name in pair)
                         for pair in pairs), "expected pairs of distinct arms from this receipt")
    e.check(len(set(pairs)) == len(pairs), "duplicate paired contrasts")
    return pairs


def _valid_lock(lock):
    n = _STRATA["normal"]
    if not isinstance(lock, dict):
        return False
    value, alarms, ties = (lock.get(key) for key in ("value", "calibration_alarms", "boundary_ties"))
    ids_hash = lock.get("calibration_ids_sha256")
    return (type(value) in (int, float) and isfinite(value) and lock.get("operator") == ">"
            and lock.get("target_fpr") == 0.1 and lock.get("calibration_n") == n
            and lock.get("max_calibration_alarms") == n // 10 and type(alarms) is type(ties) is int
            and 0 <= alarms <= n // 10 < alarms + ties <= n
            and isinstance(ids_hash, str) and re.fullmatch(r"[0-9a-f]{64}", ids_hash) is not None)


def analyze(panel, pairs, thresholds):
    """Replay each arm's gate and bootstrap paired workpiece outcomes by category."""
    pairs = select_pairs(dict(arms=panel.specs, contrasts=pairs))
    names = {name for pair in pairs for name in pair}
    states = np.asarray([r["visibility"] for r in panel.rows])
    e.check(panel.split in ("dev1", "dev2") and Counter(states) == _STRATA, "invalid development panel strata")
    e.check(all(_valid_lock(thresholds.get(name)) for name in names), "invalid or missing dev1 threshold")
    if panel.split == "dev2":
        e.check(all(panel.thresholds.get(name) == thresholds[name] for name in names), "dev2 frozen threshold drift")
    ids = np.asarray([r["group_id"] for r in panel.rows])
    products = np.asarray([r["category"] for r in panel.rows])
    masks = {state: states == state for state in _STRATA}
    questions = stats._questions(panel.rows)
    budgets = stats._validate_predictions({name: panel.pred[name] for name in sorted(names)}, questions)
    outcomes = {}
    for name in sorted(names):
        e.check(budgets[name] == panel.specs[name]["k"], f"prediction budget drift for {name}")
        observed, applied = stats._observations(panel.rows, panel.pred[name], budgets[name],
                                               masks["normal"], ids,
                                               thresholds[name] if panel.split == "dev2" else None)
        e.check(applied == thresholds[name], f"sealed dev1 threshold drift for {name}")
        metrics = observed.metrics
        alarms = metrics["threshold_visible_recall"]
        outcomes[name] = dict(visible_joint=alarms & metrics["visible_type"] & metrics["visible_loc"],
                              visible_recall=alarms, normal_fpr=alarms, invisible_fpr=alarms)

    rows = []
    for base, other in pairs:
        row = dict(base=base, other=other, base_k=budgets[base], other_k=budgets[other],
                   base_threshold=thresholds[base]["value"], other_threshold=thresholds[other]["value"])
        for metric, state in (("visible_joint", "visible"), ("visible_recall", "visible"),
                              ("normal_fpr", "normal"), ("invisible_fpr", "invisible")):
            keep = masks[state]
            joint = metric == "visible_joint"
            rates = stats._paired_rates(outcomes[base][metric][keep], outcomes[other][metric][keep],
                                        ids[keep], products[keep], _DRAWS, joint, False)
            values = dict(
                n=rates["n"], products=rates["products"], base_count=rates["base"]["numerator"],
                other_count=rates["other"]["numerator"], base_rate=rates["base"]["rate"],
                other_rate=rates["other"]["rate"], net=rates["increased"] - rates["decreased"],
                delta=rates["delta"], ci_lo=rates["ci95"]["lo"], ci_hi=rates["ci95"]["hi"],
            )
            if joint:
                values.update({key: rates[key] for key in ("rescued", "lost", "retained", "rescue_denominator",
                                                          "loss_denominator", "retention_rate")})
            row.update({f"{metric}_{key}": value for key, value in values.items()})
        rows.append(row)
    return rows


def _check_source_inventory(receipt):
    sources = receipt["sources"]
    names = [name for source in sources for name in source["arms"]]
    paths = [Path(source["path"]).resolve() for source in sources]
    e.check(set(names) == receipt["arms"].keys() and len(names) == len(set(names))
            and len(paths) == len(set(paths)), "duplicate or missing arms or source workers in quality receipt")


def _dev2_inputs(receipt):
    """Verify the frozen dev1 lineage and exact dev2 manifest before replay."""
    _, attempts, locks = analysis_record.check_sources(Path(e.ROOT).resolve(), receipt["sources"], "dev2")
    confirmations = []
    for config, _, _, _ in attempts.values():
        spec = config["spec"]
        dispatch.check_confirmation(spec)
        confirmations.append(spec["confirmation"])
    confirmation = confirmations[0]
    e.check(all(item == confirmation for item in confirmations), "mixed dev2 confirmation conditions")
    manifests = analysis_record.validate_panel_inputs(e, receipt, attempts)
    selected = {}
    for source in receipt["sources"]:
        worker = Path(source["path"])
        selected[source["path"]] = locks[str(worker.parent)][int(worker.name.removeprefix("worker-"))]
    return manifests, selected, confirmation


def _check_frozen_design(lock, receipt, design, thresholds, pairs):
    """Require the complete signed, directed dev2 comparison set and original cutoffs."""
    import confirmation as cc
    index = Path(lock["index"])
    analysis_record.verified(index, lock["sha256"])
    item, = [x for x in cc.inspect(index.parent) if x["tag"] == lock["tag"]]
    frozen = e.read(index.with_name(item["tag"] + ".json"))
    e.check(item["design"] == design and pairs == list(map(tuple, item["design"]["pairs"])),
            "expected complete frozen dev2 contrasts in the signed direction and order")
    e.check(receipt["arms"] == {a["name"]: a for a in frozen["arms"]}
            and thresholds == frozen["thresholds"], "dev2 arm or threshold differs from confirmation")
    e.check((receipt["seed"], receipt["batch"], receipt["reorder"]) ==
            (item["support_seed"], item["batch"], item["reorder"]), "wrong dev2 condition")


def report(receipt_path, out, requested=()):
    receipt_path, out = Path(receipt_path).resolve(), Path(out)
    receipt_hash = e.digest(receipt_path)
    split = e.read(receipt_path)["split"]
    e.check(split in ("dev1", "dev2"), "expected a dev1 or dev2 quality receipt")
    receipt, design = analysis_record.receipt_inputs(receipt_path, split)
    pairs = select_pairs(receipt, requested)
    names = {name for pair in pairs for name in pair}
    _check_source_inventory(receipt)
    for filename, digest in receipt["outputs"].items():
        analysis_record.verified(receipt_path.with_name(filename), digest)
    threshold_path = receipt_path.with_name("thresholds.json")
    raw = threshold_path.read_bytes()
    e.check(sha256(raw).hexdigest() == receipt["outputs"][threshold_path.name], "changed threshold evidence")
    thresholds = json.loads(raw)
    e.check(thresholds.keys() == receipt["arms"].keys(), "threshold arms differ from quality receipt")

    manifests, locks, confirmation = _dev2_inputs(receipt) if split == "dev2" else ({}, {}, None)
    if split == "dev2":
        _check_frozen_design(confirmation, receipt, design, thresholds, pairs)
    panel, parents = utilization.collect_receipts([receipt_path], names, split)
    e.check(len(panel.rows) == receipt["n"] and parents == [dict(path=str(receipt_path), sha256=receipt_hash)],
            "development panel size or quality receipt changed during replay")
    if split == "dev2":
        for source in panel.sources:
            lock = locks[source["path"]]
            analysis_record.verified(Path(lock["path"]), lock["sha256"])
            e.check(all(thresholds[name] == lock["thresholds"][name] for name in source["arms"]),
                    "quality thresholds differ from frozen dev1 source")
    rows = analyze(panel, pairs, thresholds)
    analysis_record.verified(receipt_path, receipt_hash)

    out.mkdir(parents=True, exist_ok=False)
    table = out / "gate-pairs.csv"
    quality.csv_table(table, rows)
    e.write(out / "receipt.json", dict(
        split=split, seed=panel.seed, batch=panel.batch, reorder=panel.reorder, n_workpieces=len(panel.rows),
        pairs=pairs, arms=panel.specs, sources=panel.sources, parent_receipts=parents,
        threshold_source="sealed_dev1_reverified" if split == "dev1" else "locked_dev1",
        threshold_receipt=dict(path=str(threshold_path), sha256=receipt["outputs"][threshold_path.name]),
        thresholds={name: thresholds[name] for name in sorted(names)}, dev1_locks=locks, manifests=manifests,
        confirmation=confirmation,
        draws=_DRAWS, bootstrap=dict(unit="category", seed=stats._SEED, draws=_DRAWS, percentiles=[2.5, 97.5]),
        definitions=dict(visibility="Yes minus No candidate logits strictly above the arm's dev1-normal cutoff",
                         joint="thresholded visibility and original greedy first-answer type and location",
                         delta="other minus base on the same workpieces, with fixed thresholds in every draw",
                         rates="fractions within the metric's visibility stratum"),
        analysis={Path(path).name: e.digest(path) for path in
                  (__file__, analysis_record.__file__, dispatch.__file__, quality.__file__, stats.__file__,
                   utilization.__file__)},
        outputs={table.name: e.digest(table)},
    ))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--receipt", required=True, type=Path, help="quality.report receipt.json")
    parser.add_argument("--pair", nargs=2, action="append", metavar=("BASE", "OTHER"),
                        help="dev1 ordered pair, repeatable. dev2 requires the complete signed list")
    args = parser.parse_args(argv)
    e.check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run with CUDA_VISIBLE_DEVICES='' via with-e001.sh")
    if (Path(e.ROOT) / ".ops-20270101").exists():
        analysis_record.quota(Path(e.ROOT))
    rows = report(args.receipt, args.out, args.pair)
    print(f"{len(rows)} verified fixed-gate contrasts written to {args.out}")


if __name__ == "__main__":
    main()
