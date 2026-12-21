"""Compare the three original E002 selection policies at the same language-model input length."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

import binary_shift
import choice_release
import panel_release
from diagnostics import editplan, effects_reads, epoch_effects, epoch_rank, receipts, selection_audit
from diagnostics.effects_reads import require
from ivt import estimates
from ivt.spec import digest, put, sha

REFERENCES = ("visionselector", "uniform")
SIDES = binary_shift.SIDES
BUDGETS = binary_shift.BUDGETS
DISCRETE = ("type", "location", "both", "alarm")
GRID = ("hit", "recall", "area")
SCORES = ("auroc", "ap")
FAMILY = len(REFERENCES) * len(BUDGETS) * len(SIDES) * len(DISCRETE)
POLICY = "c25aaa6d5bb9327879e5f362d969b080c8bcc1f5"


def compact(item, cohort, tau, band):
    plan = item["plan"]
    image = cohort.images[plan["view_id"]]
    side = plan["case"]["visibility"]
    require(image["visibility"] == side and image["group_id"] == plan["case"]["piece"], "side/piece")
    if side == "visible":
        regions = editplan._visible_regions(cohort.root, image)
        require(sorted(regions.target) == plan["regions"]["target"]
                and np.array_equal(regions.coverage, plan["regions"]["coverage"]), "mask changed")
    values = {}
    for arm in plan["starts"]:
        name, k = arm["selector"], 576 // arm["divisor"]
        path = arm["path_id"]
        selected = plan["unique"][path]
        require((name, k) not in values and len(set(selected)) == len(selected) == k, "budget")
        data = {}
        if side == "visible":
            spatial = selection_audit.geometry(regions, selected)
            data.update({key: spatial[key] for key in GRID})
        for q in item["questions"]:
            metric = q["kind"]
            result = effects_reads.read_result(q["answers"][path], tuple(q["labels"]), q["truth"],
                                               selected, (24, 24), tau, band)
            if metric == "binary":
                require("alarm" not in data, "duplicate binary")
                data.update(alarm=int(result.answers[2] == "Yes"), s=result.scores[1])
            else:
                require(metric not in data and metric in {"type", "location"}, "unexpected or duplicate question")
                data[metric] = int(result.answers[0] == q["truth"])
        require("type" in data and "s" in data, "missing type or alarm")
        if "location" in data:
            data["both"] = data["location"] * data["type"]
        values[name, k] = data
    require(values.keys() == set(binary_shift.ARMS[1:]), "method set")
    return dict(plan={"pair_id": plan["pair_id"]}, category=item["category"], view=plan["view_id"],
                side=side, values=values)


def verify_qa(root, table, rows):
    panel_release.check_files(root, {name: f for name, f in table["files"].items()
                                     if name.startswith("baseline-qa-")})
    expected = {(arm, side, task) for arm in binary_shift.ARMS[1:]
                for side in SIDES for task in ("type", "location")}
    for base in panel_release.rows(root, table, "baseline-qa"):
        arm, side, task = (base["selector"], int(base["k"])), base["visibility"], base["kind"]
        require((arm, side, task) in expected, "unexpected QA summary")
        expected.remove((arm, side, task))
        values = [r["values"][arm][task] for r in rows if r["side"] == side and task in r["values"][arm]]
        require(len(values) == int(base["n"]) and base["phase"] == "first"
                and json.loads(base["terms"]) == [["full", -1], ["original", 1]]
                and abs(np.mean(values) - json.loads(base["arms_strict_correct"])[1]) < 1e-9,
                "strict original answers diverged from audited totals")
    require(not expected, "missing baseline QA rows")


def paired(a, b, strata, draws, seed, binary):
    """Return S0 (b) minus a reference (a). Inputs are aligned before filtering for missing tasks."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    require(x.shape == y.shape == (len(strata),) and len(x) > 0
            and np.isfinite([x, y]).all() and np.all((0 <= np.r_[x, y]) & (np.r_[x, y] <= 1)),
            "non-finite, out-of-range or unpaired inputs")
    d = y - x
    weights = estimates.cluster_counts(strata, repeats=draws, seed=seed)
    lo, hi = np.quantile(weights @ d / len(x), [.025, .975])
    out = dict(n=len(x), categories=len(set(strata)), reference_mean=x.mean(), s0_mean=y.mean(),
               delta=d.mean(), lo=lo, hi=hi, increased=int((d > 0).sum()), decreased=int((d < 0).sum()),
               unchanged=int((d == 0).sum()))
    if binary:
        require(np.isin([x, y], [0, 1]).all(), "nonbinary event")
        out.update(reference_events=int(x.sum()), s0_events=int(y.sum()),
                   both_1=int((x*y).sum()), both_0=int(((1-x)*(1-y)).sum()))
    return out


def compare(rows, subset, draws=2000, seed=42):
    ordered = sorted(rows, key=lambda r: (r["plan"]["pair_id"], SIDES.index(r["side"])))
    sides = {side: [r for r in ordered if r["side"] == side] for side in SIDES}
    n = len(sides["visible"])
    ids = [[(r["plan"]["pair_id"], r["category"]) for r in sides[side]] for side in SIDES]
    require(n > 0 and len({i for i, _ in ids[0]}) == n and ids[0] == ids[1] and
            len({r["view"] for r in rows}) == 2*n, "broken matching")
    strata = [category for _, category in ids[0]]
    weights = np.vstack((np.ones(n), estimates.cluster_counts(strata, repeats=draws, seed=seed)))
    out, family = [], []
    for k in BUDGETS:
        rank = {name: epoch_rank.ranking([[r["values"][name, k]["s"] for r in pair]
                                        for pair in zip(*(sides[s] for s in SIDES), strict=True)], weights)
                for name in (*REFERENCES, "s0")}
        for ref in REFERENCES:
            key = dict(subset=subset, k=k, reference=ref, pairs=n)
            for side in SIDES:
                for metric in (*DISCRETE, *(GRID if side == "visible" else ())):
                    cats, a, b = [], [], []
                    for r in sides[side]:
                        x, y = r["values"][ref, k], r["values"]["s0", k]
                        require((metric in x) == (metric in y), "asymmetric eligibility")
                        if metric not in x:
                            require(metric in {"location", "both"}, "unexpected missing field")
                            continue
                        a.append(x[metric])
                        b.append(y[metric])
                        cats.append(r["category"])
                    summary = paired(a, b, cats, draws, seed, metric in (*DISCRETE, "hit"))
                    row = dict(**key, side=side, metric=metric, **summary)
                    if subset == "all" and metric in DISCRETE:
                        row["p"] = epoch_effects.exact_sign(row["increased"], row["decreased"])
                        family.append(row)
                    out.append(row)
            for metric in SCORES:
                a, b = rank[ref][metric], rank["s0"][metric]
                lo, hi = np.quantile((b-a)[1:], [.025, .975])
                out.append(dict(**key, side="paired", metric=metric, n=n, categories=len(set(strata)),
                                reference_mean=a[0], s0_mean=b[0], delta=b[0]-a[0], lo=lo, hi=hi))
    require(len(family) == (FAMILY if subset == "all" else 0), "unexpected test family")
    epoch_effects.holm(family)
    return out


def execute(args):
    require(__debug__ and not args.output.exists() and not args.output.is_symlink(), "use a new output")
    proof, table, jobs, endpoint, baseline = binary_shift.locked_inputs(args)
    methods = tuple(table["selectors"])
    panel, tau, band = receipts.reviewed_panel(args.panel, args.panel_sha256, methods, endpoint,
                                               proof["calibration"], args.prelock_sha256)
    require((tau, band) == (table["threshold"], table["band"]) and panel.n == table["pairs"] == 96
            and panel.sealed == bool(args.prelock_sha256), "panel mismatch")
    originals, source = choice_release.load_originals(args.e001_runs, proof, panel)
    ledger, evidence, rows = {}, [], []
    items = receipts.collect(jobs, panel, methods, tau, band, proof["calibration"], endpoint,
                             originals, ledger, evidence, panel.selected("all", 0, 1))

    def checked():
        for item in items:
            rows.append(compact(item, panel, tau, band))
            yield item

    with redirect_stdout(StringIO()):
        scores, _ = binary_shift.paired_scores(checked(), panel.n)
    require(digest(evidence) == digest(proof["jobs"]) and digest(ledger) == digest(proof["comparisons"]),
            "run verification changed")
    binary_shift.audit_baseline(scores, baseline, panel.n, tau)
    verify_qa(Path(args.tables[0]), table, rows)
    draws, seed = table["bootstrap_draws"], table["bootstrap_seed"]
    require((draws, seed) == (2000, 42), "resampling mismatch")
    results = compare(rows, "all", draws, seed)
    if not panel.sealed:
        clean = list(receipts.independent_pairs(rows, panel))
        require(len(clean) == 190, "unexpected overlap")
        results.extend(compare(clean, "disjoint", draws, seed))
    with TemporaryDirectory(dir=args.output.parent) as temp:
        folder = Path(temp) / "tables"
        folder.mkdir()
        estimates.csv_write(folder / "contrasts.csv", results)
        code = [__file__, binary_shift.__file__, choice_release.__file__, panel_release.__file__,
                effects_reads.__file__, receipts.__file__, epoch_effects.__file__, epoch_rank.__file__,
                selection_audit.__file__, editplan.__file__, estimates.__file__]
        proof = dict(schema="e002-equal-k-v1", provenance="local-measurement", exploratory_policy=POLICY,
                     definition="pointwise S0 at validation BCE minimum minus same-budget reference",
                     **panel_release.subset(table, ("split", "pairs", "views", "threshold", "band", "cohort_sha256",
                                                    "prelock_sha256", "calibration_sha256", "runs_sha256",
                                                    "bootstrap_draws", "bootstrap_seed")),
                     family=FAMILY, rows=len(results), panel_summary_sha256=args.tables[1],
                     effects_evidence_sha256=args.effects[1], e001_runs_sha256=source, s0_final_sha256=endpoint,
                     python=sys.version.split()[0], numpy=np.__version__,
                     code_sha256={Path(p).name: sha(Path(p)) for p in code},
                     files={name.name: dict(sha256=sha(name), bytes=name.stat().st_size) for name in folder.iterdir()})
        put(folder / "evidence.json", proof)
        require(not args.output.exists() and not args.output.is_symlink(), "output already exists")
        folder.rename(args.output)
    return sha(args.output / "evidence.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--e001-runs", type=Path)
    p.add_argument("--effects", nargs=2, required=True)
    p.add_argument("--tables", nargs=2, required=True)
    p.add_argument("--panel", type=Path, default=receipts.DESIGN)
    p.add_argument("--panel-sha256", default=receipts.DESIGN_SHA)
    p.add_argument("--prelock-sha256")
    p.add_argument("--output", type=Path, required=True)
    print("evidence", execute(p.parse_args()), flush=True)


if __name__ == "__main__":
    main()
