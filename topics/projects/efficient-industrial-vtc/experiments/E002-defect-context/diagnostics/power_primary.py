"""Joint planning for all four learned-selector deletion contrasts on the design set."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ivt.spec import digest, put, read, sha
from . import power, power_stats
from .effects_reads import require

COLUMNS = (("visionselector", 3), ("visionselector", 8), ("s0", 3), ("s0", 8))
METRIC = "location/strict-correct"
PANEL = "D-remove-location"
STUDY = "defect-remove", "target-vs-ordinary", "matched", "visible"


def design_matrix(views, studies):
    """Every draw preserves missingness patterns across budgets and selectors."""
    views = sorted(views, key=lambda v: (v.category, v.piece))
    require(views and len(views) == len({v.piece for v in views}) == len({v.view for v in views})
            and all(v.visibility == "visible" for v in views), "Expected one visible view per object")
    matrix = np.zeros((len(views), len(COLUMNS)))
    counts = np.zeros_like(matrix)
    seen, coverage = set(), []
    for study, items in studies.items():
        column = study.selector, study.divisor
        if (study.name, study.contrast.name, study.contrast.role, study.visibility) != STUDY or column not in COLUMNS:
            continue
        require(study.scope is None and study.direction == -1 and column not in seen
                and set(items) <= {v.view for v in views}, "Duplicate or out-of-scope deletion comparison")
        seen.add(column)
        i = COLUMNS.index(column)
        for j, v in enumerate(views):
            score = items.get(v.view, {}).get(METRIC)
            if score is not None:
                effect = float(score.delta)
                require(-1 <= effect <= 1 and abs(round(3*effect)-3*effect) < 1e-8, "Invalid three-seed effect")
                matrix[j, i], counts[j, i] = effect, 1
    classes = [v.category for v in views]
    for i, (selector, divisor) in enumerate(COLUMNS):
        coverage.append(dict(selector=selector, k=576//divisor, comparable=int(counts[:, i].sum()),
                             by_class={c: int(counts[np.array(classes) == c, i].sum()) for c in sorted(set(classes))}))
    patterns = Counter("".join(str(int(t)) for t in row) for row in counts)
    return classes, matrix, counts, coverage, dict(sorted(patterns.items()))


def support(report, effect=-.05):
    row, = [x for x in report["centered_direction_sensitivity"] if x["effect"] == effect]
    return row["support"]


def report_joint(classes, matrix, counts, *, outer=power_stats.OUTER_DRAWS, inner=power_stats.BOOTSTRAPS):
    require(matrix.shape == counts.shape == (len(classes), len(COLUMNS)) and
            np.isin(counts, (0, 1)).all() and np.isfinite(matrix).all() and
            ((counts == 1) | (matrix == 0)).all(), "Invalid shared samples")
    arms, group = power_stats.simulate(classes, matrix, counts, [-1]*4, [False]*4,
                                       {PANEL: list(range(4))}, outer=outer, inner=inner)
    joint = []
    for j, result in enumerate(group[PANEL]):
        marginal = [support(column[j]) for column in arms]
        combined = result["centered_all_auto_expected_directions_at_five_pp"]
        require(all(result["allocation"] == x[j]["allocation"] for x in arms)
                and all(combined["probability"] <= m["probability"] for m in marginal),
                "Joint estimate exceeds a marginal estimate")
        joint.append(dict(allocation=result["allocation"], objects=result["objects"],
                          primary_5pp_by_column=marginal, primary_5pp_joint=combined,
                          available_intervals=[a[j]["interval_available"] for a in arms],
                          all_classes_min_two=[a[j]["all_classes_at_least_two"] for a in arms],
                          pilot_variation=[a[j]["pilot_outcome_variation_identified"] for a in arms],
                          empirical_joint=result["empirical_all_auto_expected_directions"],
                          reaches_planning_reference=combined["probability"] >= power_stats.POWER_TARGET))
    return arms, joint


def check_margins(source, arms, coverage):
    """Check against the separately produced all-intervention design planning report."""
    seen = set()
    for data in source:
        spec = tuple(data[key] for key in ("comparison", "contrast", "contrast_role", "visibility"))
        column = data["selector"], data["divisor"]
        if spec != STUDY or column not in COLUMNS:
            continue
        require(data["scope"] is None and column not in seen, "Unexpected source subgroups")
        seen.add(column)
        i = COLUMNS.index(column)
        metric = data["metrics"][METRIC]
        require(metric["direction"] == -1 and metric["pilot"]["observed_objects"] == coverage[i]["comparable"],
                "Source denominator mismatch")
        for a, b in zip(arms[i], metric["projections"], strict=True):
            require(a["allocation"] == b["allocation"] and a["interval_available"] == b["interval_available"]
                    and a["empirical_direction"] == b["empirical_direction"] and support(a) == support(b),
                    "Single-arm projections disagree")
    require(all(c in seen or coverage[i]["comparable"] == 0 for i, c in enumerate(COLUMNS)),
            "Missing available marginal projection")
    return len(seen)


def run(args):
    from . import receipts as r
    require(__debug__ and not args.output.exists(), "Require assertions and a new directory")
    require(sha(args.power) == args.sha256, "Unexpected power evidence")
    proof = read(args.power)
    methods = ("uniform", "visionselector", "s0")
    require(proof["analysis"] == "power" and proof["scope"] == args.scope
            and proof["cohort"] == r.DESIGN_SHA and tuple(proof["selectors"]) == methods
            and proof["wrapper"] == sha(Path(r.__file__)) and proof["runs_sha256"] == sha(args.runs),
            "Unexpected design planning run")
    summary = args.power.with_name("summary.json")
    require(sha(summary) == proof["summary_sha256"], "Unverified power summary")
    meta = read(summary)
    scenarios = args.power.with_name("scenarios.json")
    require(meta["scope"] == "development-design" and meta["complete_design"] == (args.scope == "all")
            and sha(scenarios) == meta["files"]["scenarios.json"]["sha256"], "Wrong raw planning report")
    panel, tau, band = r.reviewed_panel(r.DESIGN, r.DESIGN_SHA, methods, args.final_sha256,
                                        proof["calibration"], None)
    require(not panel.sealed and (tau, band) == (meta["threshold"], meta["band"]), "Not the design protocol")
    reference, e001 = r.originals(args.e001_runs)
    require(digest(e001) == digest(proof["e001"]), "Changed Full or reference evidence")
    jobs = [j.strip() for j in args.runs.read_text().splitlines() if j.strip()]
    names = panel.selected(args.scope, 0, 1)
    require(len(names) == proof["images"] and jobs == [row["run_id"] for row in proof["jobs"]], "Changed roster")
    ledger, evidence = {}, []
    readings = r.collect(jobs, panel, methods, tau, band, proof["calibration"], args.final_sha256,
                         reference, ledger, evidence, names)
    tab = power.PowerPanel(tau, band)
    for item in readings:
        tab.add(item)
    require(digest(evidence) == digest(proof["jobs"]) and digest(ledger) == digest(proof["comparisons"]),
            "Changed receipt bindings")
    sides, pairs = tab.population()
    require(pairs == len(sides["visible"]) == len(sides["normal"]) == len(names)//2,
            "Incomplete physical pairs")
    classes, matrix, counts, coverage, patterns = design_matrix(sides["visible"], tab.studies)
    arms, joint = report_joint(classes, matrix, counts)
    compared = check_margins(read(scenarios)["studies"], arms, coverage)
    output = dict(schema="e002-primary-planning-v1", provenance="estimate", role="design", metric=METRIC,
                  primary=PANEL, scope=args.scope, objects=pairs, classes=dict(Counter(classes)),
                  observed_coeligibility=patterns, columns=coverage, projections=joint,
                  direction=-1, assumed_true_effect=-.05, reference=power_stats.POWER_TARGET,
                  outer=power_stats.OUTER_DRAWS, inner=power_stats.BOOTSTRAPS, seed=power_stats.SEED,
                  checked_margins=compared, formal_acceptance_size="insufficient-evidence",
                  power_sha256=args.sha256, cohort=r.DESIGN_SHA, effects_runs=proof["runs_sha256"],
                  code={Path(m).name: sha(Path(m)) for m in
                        (__file__, power.__file__, power_stats.__file__, r.__file__)})
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        target = Path(tmp) / "primary.json"
        put(target, output)
        target.rename(args.output)
    print(sha(args.output))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("--runs", "--e001-runs", "--power", "--output"):
        cli.add_argument(flag, required=True, type=Path)
    cli.add_argument("--final-sha256", required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--scope", choices=("all", "quick"), default="all")
    run(cli.parse_args())
