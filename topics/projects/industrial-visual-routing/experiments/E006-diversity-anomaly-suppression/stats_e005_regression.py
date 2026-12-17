"""Verify E006 statistics against the five frozen E005 arms and published tables.

The E005 run root is read-only. This entry point only reads its finalized cal,
test and analysis artifacts, and does not execute either experiment.
"""

import argparse
from collections import Counter
import csv
import gzip
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

from statistics6 import DATASETS, analyze, calibrate


HERE = Path(__file__).resolve().parent
E005 = HERE.parent / "E005-divprune-anomaly-routing"
RESULTS = E005 / "results"
E005_ARMS = ("D", "V", "AN", "ST", "DY")
LAM = {"D": 0., "V": 0., "AN": 0., "ST": 4., "DY": 4.}
TOL = 5e-15

sys.path.insert(0, str(E005))
from protocol import hashfile, jobs, require  # noqa: E402


def read(path):
    return json.loads(path.read_bytes())


def csv_rows(name, dataset=None):
    with (RESULTS / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream) if dataset is None or row["dataset"] == dataset]


def artifact_path(root, dataset, phase):
    record, = (r for r in csv_rows("resources") if r["tag"] == f"{phase}-{dataset}")
    result = root / record["run_id"]
    artifacts = result / "artifacts.json"
    require(hashfile(artifacts) == record["manifest_sha256"], "unverified E005 evidence manifest")
    expected = {item["path"]: item["sha256"] for item in read(artifacts)["files"]}
    path = result / "result.json"
    require(hashfile(path) == expected["result.json"], "E005 published result hash mismatch")
    return result, expected


def load_frozen_scores(root, dataset, phase):
    folder, artifact_hashes = artifact_path(root, dataset, phase)
    result = read(folder / "result.json")
    _, samples = jobs(dataset, phase)
    index = {r["id"]: i for i, r in enumerate(samples)}
    scores = np.full((len(samples), len(E005_ARMS)), np.nan)
    columns = {arm: col for col, arm in enumerate(E005_ARMS)}
    for name, digest in result["shards"].items():
        require(Path(name).name == name, "historical shard basename drift")
        path = folder / "shards" / name
        receipt_path = path.with_name(path.name + ".done.json")
        source_key = path.resolve(strict=True).relative_to(folder).as_posix()
        receipt_key = receipt_path.resolve(strict=True).relative_to(folder).as_posix()
        require(hashfile(receipt_path) == artifact_hashes[receipt_key], "historical receipt mismatch")
        receipt = read(receipt_path)
        require(hashfile(path) == digest == artifact_hashes[source_key] == receipt["sha256"]
                and receipt["dataset"] == dataset and receipt["phase"] == phase,
                "historical shard hash or receipt mismatch")
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                arm = row["arm"]
                if arm not in columns:
                    continue
                i, col = index[row["id"]], columns[arm]
                sample = samples[i]
                value = row["yes"] - row["no"]
                require(row["method"] == arm and row["lam"] == LAM[arm]
                        and row["phase"] == sample["split"] == phase
                        and row["source"] == sample["source"] == dataset
                        and row["image"] == sample["sha256"]
                        and all(row[k] == sample[k] for k in ("category", "group_id", "gold"))
                        and row["s"] == value and math.isfinite(value)
                        and np.isnan(scores[i, col]), "historical row identity or score drift")
                scores[i, col] = value
    require(np.isfinite(scores).all(), "incomplete historical score table")
    return samples, scores, result


def compare(observed, expected, check, counts):
    if expected == "":
        require(observed is None, f"{check}: expected undefined, got {observed}")
    elif isinstance(observed, int):
        require(observed == int(expected), f"{check}: {observed} != {expected}")
    else:
        require(observed is not None and abs(observed - float(expected)) <= TOL,
                f"{check}: {observed} != {expected}")
    counts[check[0]] += 1


def check_fields(table, old_rows, new_rows, key, fields, counts):
    lookup = {tuple(row[col] for col in key): row for row in new_rows}
    for old in old_rows:
        who = tuple(old[k] for k in key)
        if not who[0] in E005_ARMS:
            continue
        new = lookup[who]
        for old_name in fields:
            compare(new[fields[old_name]], old[old_name], (table, who, old_name), counts)


def verify_interval_archive(root, dataset, cal, test, cut_hash):
    historical = read(RESULTS / "acceptance.json")
    run_id, = (key for key, row in historical.items() if row["tag"] == f"analysis-{dataset}")
    folder = root / run_id
    payload = folder / "intervals.json"
    accepted = historical[run_id]
    require(hashfile(payload) == accepted["sha256"] == read(folder / "verified.json")["sha256"],
            "historical interval archive mismatch")
    old = read(payload)
    require(old["dataset"] == dataset and old["cal_shards"] == cal["shards"]
            and old["test_shards"] == test["shards"] and old["calibration_sha256"] == cut_hash
            and old["seed"] == accepted["seed"] == 42
            and old["repetitions"] == accepted["repetitions"] == 2000,
            "historical interval archive points to a different protocol or score source")


def verify(dataset, root):
    cal, ca, old_cal = load_frozen_scores(root, dataset, "cal")
    test, te, old_test = load_frozen_scores(root, dataset, "test")
    c_folder, _ = artifact_path(root, dataset, "cal")
    cut_hash = hashfile(c_folder / "result.json")
    require(cut_hash == old_test["calibration_sha256"],
            "historical test used a different threshold artifact")
    require(old_cal["banks"] == old_test["banks"], "historical reference banks changed")
    verify_interval_archive(root, dataset, old_cal, old_test, cut_hash)
    calibration = calibrate(dataset, cal, ca, arm_ids=E005_ARMS)
    results = analyze(calibration, cal, ca, test, te)
    counts = Counter()

    fields = ("normal", "fp", "positive", "tp", "micro", "micro_tp", "auroc", "fpr",
              "high_texture_fp", "high_texture_n", "macro_fpr", "macro_recall",
              "micro_at_05", "micro_recall", "recall")
    quality = [row for row in results["quality"] if row["category"] == "ALL"]
    check_fields("quality", csv_rows("quality", dataset), quality, ("arm",),
                 dict(zip(fields, fields)), counts)
    fields = ("n", "cutoff", "ties", "ties_rate", "false_positives", "fpr")
    check_fields("calibration", csv_rows("calibration", dataset), results["thresholds"],
                 ("arm", "category"), dict(zip(fields, fields)), counts)
    fields = ("normal", "fp", "positive", "tp", "micro", "micro_tp", "auroc")
    check_fields("products", csv_rows("products", dataset), results["quality"],
                 ("arm", "category"), dict(zip(fields, fields)), counts)

    for row in quality:
        arm = row["arm"]
        csv_old, = (old for old in csv_rows("quality", dataset) if old["arm"] == arm)
        thresholds = [cut for cut in results["thresholds"] if cut["arm"] == arm]
        n = sum(cut["n"] for cut in thresholds)
        ties = sum(cut["ties"] for cut in thresholds)
        fp = sum(cut["false_positives"] for cut in thresholds)
        for key, new in (("cal_n", n), ("cal_ties", ties), ("cal_tie_rate", ties / n), ("cal_fp", fp)):
            compare(new, csv_old[key], ("quality", arm, key), counts)

    proximity = [dict(row, group=row["subset"]) for row in results["threshold_sensitivity"]
                 if row["category"] == "ALL" and row["phase"] == "test"]
    checks = dict(n="n", epsilon="epsilon", equal="ties", near_above="within_above",
                  near_below="within_below", at_or_beyond_epsilon="at_or_beyond_epsilon")
    check_fields("threshold_proximity", csv_rows("threshold_proximity", dataset), proximity,
                 ("arm", "group"), checks, counts)

    pairs = {(row["left"], row["right"]): row for row in results["paired_intervals"]}
    product_pairs = {(row["category"], row["left"], row["right"]): row
                     for row in results["product_paired_intervals"]}
    for table in ("intervals", "paired_checks"):
        for old in csv_rows(table, dataset):
            pair = old["left"], old["right"]
            if not set(pair) <= set(E005_ARMS):
                continue
            category = old.get("category", "ALL")
            row = pairs[pair] if category == "ALL" else product_pairs[(category, *pair)]
            fields = (("difference", "delta"), ("low", "low"), ("high", "high"), ("valid", "valid"))
            for name, suffix in fields:
                if old["metric"] == "auroc" and name != "difference":
                    continue   # E005 did not estimate AUROC intervals.
                compare(row[f"{old['metric']}_{suffix}"], old[name], (table, pair, name), counts)

    transition = {(r["left"], r["right"], r["subset"]): r for r in results["transitions"]}
    for old in csv_rows("transitions", dataset):
        who = old["left"], old["right"], old["group"]
        if old["category"] != "ALL" or who not in transition:
            continue
        observed = transition[who]
        fields = (("both", "both_alarm"), ("left_only", "left_only_alarm"),
                  ("right_only", "right_only_alarm"), ("neither", "neither_alarm"),
                  ("net", "alarm_delta"), ("n", "n"))
        for a, b in fields:
            compare(observed[b], old[a], ("transitions", who, a), counts)

    without = {(row["omitted"], row["arm"]): row for row in results["leave_one_product"]}
    for old in csv_rows("omit_product", dataset):
        category = old["omitted"]
        left, right = without[(category, "DY")], without[(category, "ST")]
        compare(left["micro"], old["micro"], ("omit_product", category, "micro"), counts)
        if not left["micro"]:
            compare(None, old["dy_minus_st_net"], ("omit_product", category, "net"), counts)
            compare(None, old["delta"], ("omit_product", category, "delta"), counts)
            continue
        net = int(left["micro_tp"] - right["micro_tp"])
        compare(net, old["dy_minus_st_net"], ("omit_product", category, "net"), counts)
        compare(net / left["micro"], old["delta"], ("omit_product", category, "delta"), counts)

    print(json.dumps(dict(dataset=dataset, verified_fields=dict(sorted(counts.items())),
                          n_cal=len(cal), n_test=len(test), arms=E005_ARMS,
                          calibration_sha256=calibration.digest), sort_keys=True), flush=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-e005-root", type=Path, required=True)
    parser.add_argument("--datasets", choices=DATASETS, nargs="+", default=DATASETS)
    args = parser.parse_args()
    root = args.historical_e005_root.resolve(strict=True)
    require(root.name == "e005" and root.parent.name == ".tmp", "expected historical E005 raw root")
    os.environ["R"] = str(root)   # E005 protocol.jobs input root in this verifier process.
    for dataset in args.datasets:
        verify(dataset, root)


if __name__ == "__main__":
    main()
