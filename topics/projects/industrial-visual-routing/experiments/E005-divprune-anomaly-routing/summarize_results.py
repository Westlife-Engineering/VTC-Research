"""Rebuild lightweight E005 result tables from verified private Run directories."""

import argparse
import csv
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean

from diagnostics import analyze
from protocol import GRID, TUNED, VISUAL, hashfile, jobs, require, version

ORDER = ("VisA", "MVTec", "KSDD2")
ARMS = ("D", "V", "AN", "ST", "ST_match", "DY", "SP", VISUAL)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        f.write(json.dumps(data, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def table(path, rows):
    require(rows and all(set(r) == set(rows[0]) for r in rows), f"inconsistent columns {path}")
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(root, tag):
    name = (root / (tag + "-id")).read_text().strip()
    require(Path(name).name == name and name != "..", "invalid Run ID")
    return root / name


def development(root, tables):
    dev = run(root, "dev")
    path = dev / "result.json"
    check = read(dev / "verified.json")
    cfg = read(path)
    require(check["sha256"] == hashfile(path) and check["chosen"] == cfg["chosen"], "unverified dev")
    for arm in ("D", "V", "AN"):
        tables["dev"].append(
            dict(
                arm=arm,
                weight=None,
                auroc=cfg["auroc"][arm],
                local_floor=None,
                eligible=None,
                chosen=None,
                source_arm=arm,
            )
        )
    for arm in TUNED:
        curve = cfg["curves"][arm]
        for j, w in enumerate(GRID):
            low = min(curve[max(0, j - 1) : j + 2])
            tables["dev"].append(
                dict(
                    arm=arm,
                    weight=w,
                    auroc=curve[j],
                    local_floor=low,
                    eligible=int(max(curve) - curve[j] <= 0.005 + 1e-12),
                    chosen=int(cfg["chosen"][arm] == w),
                    source_arm=f"{arm}@{w:g}" if w else "V",
                )
            )
    return hashfile(path), cfg


def gates(test, boot):
    """The only decision function. Inputs are VisA point estimates and recalibrated CIs."""
    comp = boot["comparisons"]
    metrics = test["metrics"]
    primary = comp["ST"]["micro_recall"]
    lower = primary["interval_95"][0]
    at_five = comp["ST"]["micro_at_05"]["difference"]
    delta_auc = metrics["DY"]["auroc"] - metrics["V"]["auroc"]
    gates = {
        "positive_lower_bound_vs_ST": lower > 0,
        "positive_equal_fpr_vs_ST": at_five > 0,
        "auroc_within_1pp_of_V": delta_auc >= -0.01,
    }
    same = boot["same_weight_reference"]
    for m in dict.fromkeys(("V", same, "SP")):
        gates["positive_point_vs_" + m] = comp[m]["micro_recall"]["difference"] > 0
    for m, item in test["fpr_gate"].items():
        gates["no_more_than_1pp_FPR_vs_" + m] = item["within_1pp"]
    require(set(test["fpr_gate"]) == {"V", "ST", same}, "wrong confirmatory FPR comparison")
    return dict(
        dataset="VisA",
        all_passed=all(gates.values()),
        gates=gates,
        primary=primary,
        same_weight_reference=same,
        delta_auroc_vs_V=delta_auc,
        delta_micro_at_05_vs_ST=at_five,
        fpr_gate=test["fpr_gate"],
        fpr_uncertainty={m: comp[m]["fpr"] for m in test["fpr_gate"]},
    )


def verified(folder, tables):
    receipt = read(folder / "validated.json")
    require(
        receipt["result_sha256"] == hashfile(folder / "result.json")
        and receipt["mismatched_rows"] == 0
        and receipt["history_checks"] == receipt["images"] * 2
        and receipt["table"]["max_abs"] <= 1e-10,
        "missing historical verification",
    )
    data = read(folder / "result.json")
    summary = dict(
        dataset=receipt["dataset"],
        phase=receipt["phase"],
        new_run=folder.name,
        historical_run=receipt["historical_run"],
        score_run=receipt["historical_score_run"],
        images=receipt["images"],
        exact_pairs=receipt["history_checks"],
        mismatches=receipt["mismatched_rows"],
        source_shards=receipt["source_files"],
        table_checks=receipt["table"]["n"],
        max_abs=receipt["table"]["max_abs"],
        result_sha256=receipt["result_sha256"],
        regression_sha256=hashfile(folder / "regression.json"),
    )
    tables["regression"].append(summary)
    return data


def calibration(ds, cal, tables):
    banks, samples = jobs(ds, "cal")
    for cat, settings in sorted(cal["cuts"].items()):
        count = sum(s["category"] == cat for s in samples)
        for arm in ARMS:
            if arm not in settings:
                continue
            cut = settings[arm]
            require(cut["n"] == count, "calibration denominator mismatch")
            tables["calibration"].append(
                dict(
                    dataset=ds,
                    category=cat,
                    arm=arm,
                    n=cut["n"],
                    cutoff=cut["value"],
                    ties=cut["ties"],
                    ties_rate=cut["ties"] / count,
                    false_positives=cut["fp"],
                    fpr=cut["fp"] / count,
                )
            )
        for step in (0, 32, 64, 191):
            for q in (50, 90, 99):
                scale = cal["normal_scale"][cat][f"after_{step}_q{q}"]
                tables["normal_scale"].append(
                    dict(
                        dataset=ds,
                        category=cat,
                        selected=step,
                        percentile=q,
                        n=scale["n"],
                        valid=scale["valid"],
                        median_D=scale["D"],
                        median_A=scale["A"],
                        median_ratio=scale["A_over_D"],
                    )
                )
        jaccard = cal["diagnostics"]["DY"]
        tables["banks"].append(
            dict(
                dataset=ds,
                category=cat,
                images=len(banks[cat]),
                features=len(banks[cat]) * 576,
                feature_sha256=cal["banks"][cat],
                n_cal=count,
                jaccard_DY_V=jaccard[f"{cat}_jaccard_vs_V"][0],
                jaccard_DY_AN=jaccard[f"{cat}_jaccard_vs_AN"][0],
            )
        )


def quality(ds, cal, report, boot, tables):
    for m in ARMS:
        if m not in report["metrics"]:
            continue
        item = report["metrics"][m]
        products = item["categories"]
        for key, value in boot["points"][m].items():
            require(abs(value - item[key]) <= 1e-10, f"point mismatch {ds} {key}")
        for cat, p in sorted(products.items()):
            tables["products"].append(
                dict(
                    dataset=ds,
                    category=cat,
                    arm=m,
                    auroc=p["auc"],
                    normal=p["normal"],
                    fp=p["fp"],
                    positive=p["positive"],
                    tp=p["tp"],
                    micro=p["micro"],
                    micro_tp=p["micro_tp"],
                )
            )
        totals = {
            k: sum(p[k] for p in products.values())
            for k in ("normal", "fp", "positive", "tp", "micro", "micro_tp")
        }
        for name, num, den in (
            ("fpr", "fp", "normal"),
            ("recall", "tp", "positive"),
            ("micro_recall", "micro_tp", "micro"),
        ):
            require(totals[num] / totals[den] == item[name], "aggregate mismatch")
        require(abs(mean(x["auc"] for x in products.values()) - item["auroc"]) < 1e-12, "macro AUROC")
        cuts = [settings[m] for settings in cal["cuts"].values()]
        tables["quality"].append(
            dict(
                dataset=ds,
                arm=m,
                **totals,
                **{k: v for k, v in item.items() if k != "categories"},
                cal_n=sum(t["n"] for t in cuts),
                cal_ties=sum(t["ties"] for t in cuts),
                cal_tie_rate=sum(t["ties"] for t in cuts) / sum(t["n"] for t in cuts),
                cal_fp=sum(t["fp"] for t in cuts),
            )
        )
        if m == "DY":
            continue
        for metric, ci in boot["comparisons"][m].items():
            delta = report["metrics"]["DY"][metric] - item[metric]
            require(abs(ci["difference"] - delta) < 1e-10, "paired estimate drift")
            lo, hi = ci["interval_95"] or (None, None)
            gate = report["fpr_gate"].get(m) if metric == "fpr" and ds == "VisA" else None
            tables["intervals"].append(
                dict(
                    dataset=ds,
                    left="DY",
                    right=m,
                    metric=metric,
                    difference=ci["difference"],
                    low=lo,
                    high=hi,
                    valid=ci["valid_repetitions"],
                    gate_passed=gate["within_1pp"] if gate else None,
                    crosses_1pp=lo <= 0.01 <= hi if gate else None,
                )
            )
    dy = report["metrics"]["DY"]["categories"]
    st = report["metrics"]["ST"]["categories"]
    for cat in sorted(dy):
        n = sum(x["micro"] for c, x in dy.items() if c != cat)
        net = sum(x["micro_tp"] - st[c]["micro_tp"] for c, x in dy.items() if c != cat)
        tables["omit_product"].append(
            dict(
                dataset=ds,
                omitted=cat,
                micro=n,
                dy_minus_st_net=net if n else None,
                delta=net / n if n else None,
            )
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new directory for lightweight tables")
    p.add_argument("--private", type=Path, required=True, help="private directory for case ID mappings")
    p.add_argument("--datasets", nargs="+", choices=ORDER, default=ORDER)
    a = p.parse_args()
    root = Path(os.environ["R"]).resolve()
    require(root in a.private.resolve().parents and len(a.datasets) == len(set(a.datasets)), "invalid targets")
    tables, cases = defaultdict(list), []
    freeze, dev = development(root, tables)
    decision, sources = {}, {}
    for ds in a.datasets:
        cd, td, ad = (run(root, phase + "-" + ds) for phase in ("cal", "test", "analysis"))
        cal, test = (verified(folder, tables) for folder in (cd, td))
        interval_sha = hashfile(ad / "intervals.json")
        require(read(ad / "verified.json")["sha256"] == interval_sha, "unverified intervals")
        boot = read(ad / "intervals.json")
        require(
            boot["freeze_sha256"] == freeze
            and boot["calibration_sha256"] == hashfile(cd / "result.json") == test["calibration_sha256"]
            and boot["cal_shards"] == cal["shards"]
            and boot["test_shards"] == test["shards"]
            and cal["banks"] == test["banks"]
            and boot["repetitions"] == 2000
            and boot["seed"] == 42,
            "inputs differ across analyses",
        )
        sources[ds] = dict(
            calibration=cd.name,
            test=td.name,
            intervals=ad.name,
            interval_sha256=interval_sha,
            cuts_sha256=boot["calibration_sha256"],
            test_sha256=hashfile(td / "result.json"),
        )
        calibration(ds, cal, tables)
        quality(ds, cal, test, boot, tables)
        analyze(ds, cal, test, td / "shards", tables, cases)
        if ds == "VisA":
            decision = gates(test, boot)
        print(ds, "verified and tabulated", flush=True)
    a.out.mkdir(parents=True)
    a.private.mkdir(parents=True, exist_ok=True)
    write(a.private / "case-index.json", cases)
    write(
        a.out / "study.json",
        dict(
            version=version(),
            dev=run(root, "dev").name,
            dev_sha256=freeze,
            chosen=dev["chosen"],
            decision=decision,
            sources=sources,
            case_index_sha256=hashfile(a.private / "case-index.json"),
        ),
    )
    for name, rows in tables.items():
        table(a.out / (name + ".csv"), rows)


if __name__ == "__main__":
    main()
