"""CPU export of the two fixed E002 eight-view residual checks, with cross-head replay audit."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from diagnostics import panel, receipts, residual as job, residual_summary as raw
from diagnostics.residual import require
from ivt.spec import sha

LOCK = {
    "local": "41bebccd1057d5fb88bc84d1a2fae056b8d63967c82e7a19e630dfc72c1c098d",
    "global": "9c582c4289d9b8aa9fe6f04c6bacfcdded1c2e77b4ea4e7c48c192eced18a396",
}
ROLES = {"baseline", "heads", "matched", "dose-endpoint"}


def cross_replay(left, right, first, second, threshold, band):
    """Single-head jobs did not know each other's flips. Check the union before publishing."""
    qs = left, right
    require(all(left[k] == right[k] for k in ("question_id", "labels", "kind", "truth")), "Question mismatch")
    keys = first, second
    answers = [q["answers"][k] for q, k in zip(qs, keys)]
    flags = panel.replay_flags(answers, tuple(left["labels"]), threshold, band)
    if flags:
        for q, k, item in zip(qs, keys, answers):
            repeats = q["replays"].get(k, ())
            require(len(repeats) == 3, "Cross-head change requires three replays on both sides")
            require(all(rep[f] == item[f] for rep in repeats for f in receipts.OUTPUT),
                    "Unstable cross-head original")
    return flags


def verify_originals(summary, kind):
    cohort, names, threshold, band = job.design()
    require(summary["names"] == names and summary["cohort_sha256"] == cohort.sha
            and summary["threshold"] == threshold and summary["band"] == band, "Different quick roster")
    formal, final = job.terminal()
    check = [job.checkpoint(formal, final, head) for head in ("pointwise", kind)]
    require(check == summary["heads"], "S0 weight selection differs")
    sources = summary["sources"]
    refs = [(sources[h]["job"], sources[h]["exit_sha256"]) for h in ("pointwise", kind)]
    common = cohort, names, threshold, band
    previous, a, graph = raw.load_pointwise(refs[0], *common, check[0])
    current, b = raw.load_residual(refs[1], *common, check[1], graph)
    require(a == sources["pointwise"] and b == sources[kind], "Job mismatch")
    counts = Counter()
    for before, after in zip(previous, current, strict=True):
        start, end = raw._shape(before)[0], raw._shape(after)[0]
        for x, y in zip(before["questions"], after["questions"], strict=True):
            for d in job.DIVISORS:
                flags = cross_replay(x, y, start[d], end[d], threshold, band)
                counts.update(comparisons=1, triggered=int(bool(flags)))
                counts.update(flags)
    require(counts["comparisons"] == 48, "Expected 24 questions at two budgets")
    return dict(counts)


def joined(items):
    """Pool already seed-averaged rows by view count. Never add views across heads or scopes."""
    ids = [i for r in items for i in r["view_ids"]]
    require(len(set(ids)) == len(ids) == sum(r["initial"]["n"] for r in items), "Overlapping views")
    n = len(ids)
    totals = [x["initial"] for x in items]
    swaps = [x["scope"]["swaps"] if x["scope"] else 0 for x in items]
    base = dict(views=n, min_swaps=min(swaps), max_swaps=max(swaps),
                margin_delta=sum(r["n"] * r["effects"]["margin"]["mean"] for r in totals) / n)
    for rule in totals[0]["transitions"]:
        ts = [r["transitions"][rule] for r in totals]
        before = sum(t["reference_correct"] for t in ts)
        fix = sum(t["wrong_to_right"] for t in ts)
        lose = sum(t["right_to_wrong"] for t in ts)
        require(abs(sum(t["net"] for t in ts) - fix + lose) < 1e-9, "Incorrect transitions")
        base.update({f"{rule}_{k}": v for k, v in (
            ("before", before), ("after", before + fix - lose), ("gain", fix), ("loss", lose))})
    return base


def extract(root, kind, rows):
    directory = root / (kind + "-quick")
    payload = (directory / "summary.json").read_bytes()
    require(hashlib.sha256(payload).hexdigest() == LOCK[kind], "Unpinned residual input")
    summary = json.loads(payload)
    require(summary["schema"] == raw.SUMMARY_SCHEMA and summary["scope"] == "quick"
            and summary["role"] == "design" and summary["seeds"] == [42, 43, 44], "Wrong scope")
    cross = verify_originals(summary, kind)

    def records(name):
        file = name + ".jsonl"
        buf = (directory / file).read_bytes()
        require(summary["files"][file] == dict(sha256=hashlib.sha256(buf).hexdigest(), bytes=len(buf)),
                "Residual summary digest mismatch")
        return [json.loads(line) for line in buf.splitlines()]

    selections = records("selection")
    for vis in ("visible", "normal"):
        for d in job.DIVISORS:
            part = [r for r in selections if (r["visibility"], r["divisor"]) == (vis, d)]
            require(len({r["view"] for r in part}) == len(part) == 4, "Incomplete selection")
            rec = dict(residual=kind, visibility=vis, k=576 // d, views=len(part),
                       jaccard=mean(r["jaccard"] for r in part), target_rows=sum(r["target_rows"] for r in part))
            for i, column in enumerate(("pointwise", "residual")):
                rec[column + "_kept"] = sum(r["readings"][i]["target_rows_retained"] for r in part)
                rec[column + "_area_mean"] = mean(r["readings"][i]["target_area_fraction"] for r in part)
            rows["selection"].append(rec)
    coverage = records("coverage")
    eligibility = records("eligibility")
    for r in coverage:
        common = [a for a in eligibility if all(a[q] == r[q] for q in ("visibility", "name", "divisor"))
                  and a["common_exact"]]
        require(len(common) == r["both_exact"], "Unverified eligibility")
        rows["coverage"].append(dict(residual=kind, **r))
    results = records("readouts")
    buckets = defaultdict(list)
    for r in results:
        require(not r["replay"]["missing_replay_n"] and not r["replay"]["unstable_n"]
                and r["sensitivity_n"] == len(r["view_ids"]), "Missing or unstable replay")
        if r["subset"] not in ("paired-heads", "exact-common") or r["contrast_role"] not in ROLES:
            continue
        key = (kind, r["visibility"], 576 // r["divisor"], r["name"], r["head"],
               r["contrast_role"], r["question_kind"])
        require([n for _, n in r["terms"]] == [-1, 1], "Not a directional pair")
        buckets[key].append(r)
    for key, group in sorted(buckets.items()):
        columns = ("residual", "visibility", "k", "name", "head", "contrast", "task")
        rec = dict(zip(columns, key, strict=True))
        target = "binary" if rec["task"] == "binary" else "choices"
        rows[target].append(rec | joined(group))
    return dict(summary_sha256=LOCK[kind], inputs=summary["files"], sources=summary["sources"],
                repeated_identical_inputs=summary["repeated_identical_inputs"], readout_rows=len(results),
                cross_replay=cross, heads={x["head"]: x["model_sha256"] for x in summary["heads"]})


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", required=True, type=Path)
    out = args.parse_args().out
    require(__debug__ and not out.exists(), "Use a new output directory and enable checks")
    rows = defaultdict(list)
    inputs = {kind: extract(job.ROOT / "analysis", kind, rows) for kind in LOCK}
    out.mkdir()
    files = {}
    for table, records in rows.items():
        f = out / (table + ".csv")
        with f.open("x", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        files[f.name] = dict(sha256=sha(f), rows=len(records), bytes=f.stat().st_size)
    evidence = dict(schema="e002-residual-quick-tables-v1", provenance="local-measurement",
                    scope="four design pairs, descriptive only", files=files, inputs=inputs,
                    code_sha256=sha(Path(__file__)), final_sha256=job.FINAL_SHA,
                    calibration_sha256=job.CAL_SHA, seeds=[42, 43, 44])
    dest = out / "evidence.json"
    dest.write_text(json.dumps(evidence, sort_keys=True, indent=2) + "\n")
    print(sha(dest), {h: v["cross_replay"] for h, v in inputs.items()})


if __name__ == "__main__":
    main()
