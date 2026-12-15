"""Independently validate each completed stage against the sealed SDPA archive.

Run after evaluate.py, before sealing the calibration or starting inference on
its test set. All ID-level receipts stay in the private stage directory.
"""
import argparse
import csv
import gzip
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

from protocol import DATASETS, HERE, VISUAL, check_cuts, hashfile, jobs, require

HISTORY = Path(os.environ["E005_HISTORY"])
ENGINE = "e23032709d8bfe96d19b90c5337d96b9a5578123aabd62bbd9de16df1388856b"
MODEL = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
E004 = HERE.parent / "E004-deployment-cost/results/sdpa/7B"
BASES = ("D", "V")


def load(p):
    return json.loads(p.read_bytes())


def archive(tag):
    with (HERE.parents[1] / "results/runs.csv").open() as f:
        row, = [x for x in csv.DictReader(f) if x["tag"] == tag]
    old = HISTORY / row["run"]
    require(row["status"] == "passed" and row["experiment"] == "E004", "unverified history")
    require(hashfile(old / "artifacts.json") == row["sha256"] and
            hashfile(old / "config.json") == row["config_hash"], "history hash mismatch")
    index = {x["path"]: x["sha256"] for x in load(old / "artifacts.json")["files"]}
    return old, load(old / "config.json"), index


def historical_raw(dataset, phase, first):
    old, config, index = archive(f"sd{phase}7")
    require(config["model"] == MODEL and config["engine_patch"]["after"] == ENGINE and
            config["backend"] == "sdpa" and config["dtype"] == "bfloat16" and
            (config["seed"], config["batch"]) == (42, 1), "incompatible historic model")
    for name in (f"inputs/{dataset}.json", "inputs/7B-texts.json", "inputs/backend-protocol.json",
                 "public/model.log", "s2.diff"):
        require(hashfile(HISTORY / name) == config["files"][name], f"historical drift {name}")
    for m in BASES:
        arm = config["arms"][m]
        require(arm["side"] == 672 and arm["geometry"] == "direct" and arm["depth"] == 0 and
                not arm["compact"] and arm["mode"] == m, "different historic setting")
    found, sources, hashes = {}, {}, {}
    for file in sorted((old / "outputs").glob(f"*-{dataset}-{phase}-*.jsonl.gz")):
        rel = str(file.relative_to(old))
        require(index[rel] == hashfile(file), f"historical shard changed {rel}")
        hashes[rel] = index[rel]
        with gzip.open(file) as f:
            for line in f:
                # Raw E004 rows include several methods on each image.
                if b'"arm":"D"' not in line and b'"arm":"V"' not in line and b'"arm": "' not in line:
                    continue
                r = json.loads(line)
                if r["arm"] not in BASES:
                    continue
                key = r["id"], r["arm"]
                require(key not in found, "duplicate historical ID")
                found[key] = r
                if r["id"] in first:
                    sources[key] = rel
    require(len(sources) == len(first) * 2, "historical first eight absent")
    return old.name, found, sources, hashes


def scored_rows(dataset, phase):
    d, config, index = archive("sdscore7")
    path = f"outputs/{dataset}-{phase}.jsonl.gz"
    require(hashfile(d / path) == index[path], "sdscore7 row drift")
    by_id = {}
    with gzip.open(d / path) as f:
        for r in map(json.loads, f):
            old = r["sdpa"]
            if old["arm"] in BASES:
                key = old["id"], old["arm"]
                require(key not in by_id, "duplicate sdscore7 output")
                by_id[key] = old
    return d.name, index[path], by_id


def compare_tables(ds, phase, result):
    diffs = []
    if phase == "cal":
        with (E004 / "cutoffs.csv").open() as f:
            for row in csv.DictReader(f):
                if row["source"] != ds or row["arm"] not in BASES:
                    continue
                t = result["cuts"][row["category"]][row["arm"]]
                require(t["n"] == int(row["n"]), "historical cal denominator")
                diffs.append(abs(t["value"] - float(row["sdpa"])))
        require(len(diffs) == len(result["cuts"]) * 2, "cutoff count")
    else:
        lookup = dict(auroc="auroc", recall="macro_recall", fpr="macro_fpr")
        with (E004 / "quality.csv").open() as f:
            for row in csv.DictReader(f):
                if row["source"] != ds or row["arm"] not in BASES or row["metric"] not in lookup:
                    continue
                require(row["denominator_unit"] == "macro_categories", "wrong E004 aggregate")
                v = result["metrics"][row["arm"]][lookup[row["metric"]]]
                diffs.append(abs(v - float(row["sdpa"])))
        require(len(diffs) == 6, "historical macro count")
    return dict(n=len(diffs), max_abs=max(diffs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--phase", choices=("cal", "test"), required=True)
    for flag in ("run", "freeze", "cuts"):
        parser.add_argument("--" + flag, type=Path, required=flag != "cuts")
    opts = parser.parse_args()
    run, ds, phase = opts.run, opts.dataset, opts.phase
    require(Path(os.environ["R"]).resolve() in run.resolve().parents, "use private evidence root")
    res = load(run / "result.json")
    cal = phase == "cal"
    require(cal == (opts.cuts is None), "wrong phase")
    cuts_path = run / "result.json" if cal else opts.cuts
    cuts_hash = check_cuts(ds, opts.freeze, cuts_path)
    cuts = load(cuts_path)["cuts"]
    if not cal:
        require(res["calibration_sha256"] == cuts_hash, "test calibration mismatch")
    banks, queries = jobs(ds, phase)
    sample = {r["id"]: r for r in queries}
    first = list(sample)[:8]
    raw_id, historic, locators, hashes = historical_raw(ds, phase, first)
    score_id, score_sha, previous = scored_rows(ds, phase)
    require(set(historic) == set(previous) == {(i, m) for i in sample for m in BASES},
            "historic key mismatch")
    by_class = Counter()
    differences = Counter()
    rows = defaultdict(dict)
    examples, mismatch = [], []
    refs = {}
    lengths = Counter()
    for blob in sorted((run / "shards").glob("*.jsonl.gz")):
        receipt = load(Path(str(blob) + ".done.json"))
        require(hashfile(blob) == receipt["sha256"] == res["shards"][blob.name] and
                receipt["engine"] == ENGINE and receipt["model_revision"] == MODEL and
                receipt["backend"] == "sdpa" and receipt["batch"] == 1 and
                receipt["dtype"] == "bfloat16" and receipt["seed"] == 42, "bad receipt")
        for c, rec in receipt["banks"].items():
            require(refs.setdefault(c, rec) == rec and rec["dtype"] == "torch.bfloat16" and
                    rec["shape"] == [len(banks[c]) * 576, 3584] and
                    rec["bank_hash"] == res["banks"][c], "bank fingerprint")
        with gzip.open(blob) as stream:
            for r in map(json.loads, stream):
                i, m, c = r["id"], r["arm"], r["category"]
                full = len(r["mapping"]["input_ids"])
                length = full - 576 + r["k"]
                require(r["layer_lengths"] == [length] * 28 and r["kv_shape"] == [1, 4, length, 128]
                        and r["mapping"]["grid"] == [[1, 48, 48]] and
                        r["model_revision"] == MODEL and r["s"] == r["yes"] - r["no"] and
                        1 <= len(r["generated_ids"]) <= 32 and r["first_id"] == r["generated_ids"][0],
                        f"trace or score error {i} {m}")
                lengths[length] += 1
                require(m not in rows[i], "duplicate prediction")
                rows[i][m] = r["s"]
                if m == "AN":
                    rows[i][VISUAL] = max(r["anomaly"])
                if m not in BASES:
                    continue
                key = i, m
                old, scored = historic.pop(key), previous.pop(key)
                by_class[c, m] += 1
                diff = [k for k, value in old.items() if r.get(k) != value]
                diff += ["score_" + k for k in ("s", "yes", "no", "category", "gold", "raw")
                         if r[k] != scored[k]]
                if not cal:
                    t = cuts[c][m]["value"]
                    if scored["threshold"] != t or scored["alarm"] != int(r["s"] > t):
                        diff.append("threshold_or_alarm")
                differences.update(diff)
                if i in first or diff:
                    audit = dict(id=i, arm=m, old=locators.get(key), new=blob.name, fields=diff,
                                 old_s=old["s"], new_s=r["s"], position=r["position_hash"],
                                 visual=r["mapping"]["visual_hash"])
                    if i in first:
                        examples.append(audit)
                    if diff:
                        mismatch.append(audit)
    require(not historic and not previous and len(examples) == 16, "unpaired historical rows")
    require(set(rows) == set(sample) and all(set(v) == set(cuts[sample[i]["category"]])
            for i, v in rows.items()), "missing arms")
    for cat, methods in cuts.items():
        ids = [i for i, r in sample.items() if r["category"] == cat]
        for method, c in methods.items():
            threshold = c["value"]
            if cal:
                x = sorted(rows[i][method] for i in ids)
                require(x[math.ceil(.95 * len(ids)) - 1] == threshold and len(ids) == c["n"] and
                        x.count(threshold) == c["ties"] and sum(v > threshold for v in x) == c["fp"],
                        "cutoff audit failed")
            else:
                hit = [sample[i] for i in ids if rows[i][method] > threshold]
                cat_record = res["metrics"][method]["categories"][cat]
                require(sum(r["gold"] for r in hit) == cat_record["tp"] and
                        sum(1 - r["gold"] for r in hit) == cat_record["fp"] and
                        sum(r["gold"] and r["micro"] for r in hit) == cat_record["micro_tp"],
                        "alarm audit failed")
        if cal:
            stats = res["normal_scale"][cat]
            require(len(stats) == 12 and all(x["n"] == len(ids) and x["valid"] <= len(ids)
                    and math.isfinite(x["A"]) and math.isfinite(x["D"]) for x in stats.values()),
                    "scale traces")
            for ref in ("V", "AN"):
                mean, n = res["diagnostics"]["DY"][f"{cat}_jaccard_vs_{ref}"]
                require(n == len(ids) and 0 <= mean <= 1, "overlap")
    table = compare_tables(ds, phase, res)
    summary = dict(dataset=ds, phase=phase, result_sha256=hashfile(run / "result.json"),
                   freeze_sha256=hashfile(opts.freeze), cuts_sha256=cuts_hash, new_run=run.name,
                   historical_run=raw_id, historical_score_run=score_id, score_sha256=score_sha,
                   history_checks=sum(by_class.values()), differing_fields=dict(differences),
                   mismatched_rows=len(mismatch), images=len(rows), layers=28, lengths=dict(lengths),
                   by_product={cat: {m: by_class[cat, m] for m in BASES} for cat in banks},
                   table=table, source_files=len(hashes))
    with (run / "regression.json").open("x") as f:
        json.dump(dict(summary=summary, first_eight=examples, discrepancies=mismatch,
                       historical_file_sha256=hashes), f, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2))
    require(not mismatch and table["max_abs"] <= 1e-10, "inspect historical differences before release")
    with (run / "validated.json").open("x") as f:
        json.dump(summary, f, sort_keys=True, indent=2)


if __name__ == "__main__":
    main()
