"""Export aggregate E002 sample-size diagnostics from a pinned design receipt."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .editplan import DESIGN_SHA256, DIVISORS, SELECTORS
from .effects import BASELINE, COMPARISONS, EXACT_ONLY, Scope, _json
from .effects_reads import require
from .power import (AUTO_KINDS, BOOTSTRAPS, METRICS, NORMAL_METRICS, SCHEMA, Study,
                    UNIDENTIFIABLE, ZERO_SIZES, _specs)
from .power_stats import (ALARM_INCREASES, DIRECTION_EFFECTS, MIN_CLASS_SUPPORT, OUTER_DRAWS,
                          PER_CLASS, POWER_TARGET, SEED, TOLERANCE, ZERO_EVENT_N, zero_event_upper)
from .operators import SEEDS


MAX_BYTES = 900_000
ANALYSIS_FILES = ("POWER.md", "scenarios.json")
ROLES = ("normal", "visible")
ARM = re.compile(r"(?:full|original|ordinary|target|high-similarity|neither|both|d|c|dose-[0-9]+)")
SLUG = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
PLAN = dict(outer_draws=OUTER_DRAWS, interval_draws=BOOTSTRAPS, seed=SEED, intervention_seeds=list(SEEDS),
            candidate_objects_per_class=list(PER_CLASS), direction_effects=list(DIRECTION_EFFECTS),
            alarm_increase_scenarios=list(ALARM_INCREASES), normal_alarm_tolerance=TOLERANCE,
            planning_probability_target=POWER_TARGET, minimum_class_support=MIN_CLASS_SUPPORT,
            independent_zero_event_n_for_two_pp=ZERO_EVENT_N)
COUNTS = ("candidate_objects", "candidate_views", "eligible_objects", "eligible_views", "question_views",
          "observed_objects", "observed_views", "stable_objects", "stable_views")
TRANSITIONS = ("zero_to_one_views", "one_to_zero_views", "reference_one_views", "reference_zero_views",
               "zero_to_one_rate", "one_to_zero_rate", "unconditional_zero_to_one_rate",
               "unconditional_one_to_zero_rate")


def _count(value):
    require(type(value) is int and value >= 0, "Expected a nonnegative integer count")
    return value


def _number(value, *, optional=False):
    if optional and value is None:
        return value
    require(type(value) in (int, float) and math.isfinite(value), "Expected a finite numeric aggregate")
    return value


def _label(value, pattern=SLUG):
    require(isinstance(value, str) and pattern.fullmatch(value), "Unknown aggregate label")
    return value


def _digest(value, length=64):
    require(isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value), "Expected a pinned digest")
    return value


def _artifact(path, expected, length=None):
    raw = path.read_bytes()
    require((length is None or len(raw) == _count(length)) and sha256(raw).hexdigest() == _digest(expected),
            f"E002 artifact hash or byte count disagrees for {path.name}")
    return raw


def _load(source, evidence_sha):
    evidence = json.loads(_artifact(source / "evidence.json", evidence_sha))
    require(evidence["analysis"] == "power" and evidence["scope"] in ("quick", "all")
            and evidence["cohort"] == DESIGN_SHA256 and evidence["effects"] is None,
            "Expected verified E002 development-design power evidence")
    summary_sha = evidence["summary_sha256"]
    summary = json.loads(_artifact(source / "summary.json", summary_sha))
    require(summary["schema"] == SCHEMA and summary["scope"] == "development-design"
            and summary["cohort_sha256"] == DESIGN_SHA256 and summary["annotation"] == "automatic-proxy"
            and summary["formal_acceptance_size"] == "insufficient-evidence"
            and summary["unidentifiable"] == UNIDENTIFIABLE,
            "Unexpected E002 power analysis scope or formal status")
    require(all(summary[key] == value for key, value in PLAN.items()), "Unexpected planning scenario parameters")
    coverage = {role: {} for role in ROLES}
    for category, counts in summary["objects_by_class"].items():
        _label(category)
        require(counts.keys() <= set(ROLES), "Unknown cohort visibility")
        for role, count in counts.items():
            require(_count(count) > 0, "Empty class in cohort")
            coverage[role][category] = count
    totals = {key: _count(summary[key]) for key in ("views", "objects", "pairs", "frozen_pairs", "questions", "studies")}
    require(_count(evidence["images"]) == totals["views"] == totals["objects"]
            == 2 * totals["pairs"] == sum(sum(alloc.values()) for alloc in coverage.values()) > 0
            and 0 < totals["pairs"] <= totals["frozen_pairs"]
            and summary["complete_design"] is (totals["pairs"] == totals["frozen_pairs"])
            and (totals["views"] == 8 if evidence["scope"] == "quick" else summary["complete_design"]),
            "Evidence and summary disagree about the design cohort denominator")
    selectors = evidence["selectors"]
    require(selectors and set(selectors) <= set(SELECTORS) and len(set(selectors)) == len(selectors),
            "Unexpected selector roster")
    jobs = evidence["jobs"]
    require(jobs and len({job["run_id"] for job in jobs}) == len(jobs), "No unique successful E002 jobs")
    for job in jobs:
        for key in ("protocol", "launcher_sha256", "summary", "source"):
            _digest(job[key])
        _digest(job["git"], 40)
    generations = {key: sum(_count(job["counts"][key]) for job in jobs) for key in ("initial", "repeats", "uncached")}
    require(sum(_count(job["images"]) for job in jobs) == totals["views"]
            and sum(_count(job["counts"]["questions"]) for job in jobs) == totals["questions"],
            "Verified job totals disagree with the analysis")
    references = {"full"}
    references.update(f"{arm}-{d}" for method, arm in (("uniform", "uniform"), ("visionselector", "vs"))
                      if method in selectors for d in DIVISORS)
    require(evidence["comparisons"].keys() == references, "Incomplete E001 reference comparisons")
    comparison_fields = ("n", "first_hash_changed", "first_id_changed", "generated_ids_changed",
                         "option_logits_changed", "raw_response_changed")
    comparisons = {arm: {key: _count(row[key]) for key in comparison_fields}
                   for arm, row in evidence["comparisons"].items()}
    require(all(row["n"] == totals["questions"] and max(row.values()) == row["n"] for row in comparisons.values()),
            "E001 comparison totals disagree with the analysis")
    require(set(summary["files"]) == set(ANALYSIS_FILES), "Unexpected power analysis artifacts")
    files = {name: {key: summary["files"][name][key] for key in ("bytes", "sha256")} for name in ANALYSIS_FILES}
    for name, record in files.items():
        raw = _artifact(source / name, record["sha256"], record["bytes"])
        if name == "scenarios.json":
            data = json.loads(raw)
    require(_number(summary["band"]) >= 0, "Invalid replay band")
    analysis_code = {name: _digest(summary["analysis_code_sha256"][name])
                     for name in ("power.py", "power_stats.py", "effects.py", "effects_stats.py", "effects_reads.py")}
    plan_code = {name: _digest(summary["plan_code_sha256"][name])
                 for name in ("editplan.py", "geometry.py", "operators.py")}
    metadata = dict(
        schema="e002-power-export-v1", design_scope=evidence["scope"], cohort_sha256=DESIGN_SHA256,
        revision=_digest(summary["revision"], 40), annotation="automatic-proxy", **totals,
        complete_design=summary["complete_design"], selectors=selectors, budget_divisors=DIVISORS,
        threshold=_number(summary["threshold"]), band=summary["band"], objects_by_class=summary["objects_by_class"],
        automatic_design_target_visible_objects_min=64, automatic_design_target_visible_objects_max=100,
        automatic_design_target_normal="matched-normal-objects", planned_automatic_question_kinds=AUTO_KINDS,
        generation_counts=generations, e001_reference_comparisons=comparisons,
        planning=PLAN, unidentifiable=UNIDENTIFIABLE, formal_acceptance_size="insufficient-evidence",
        source=dict(evidence_sha256=evidence_sha, summary_sha256=summary_sha, files=files,
                    calibration_sha256=_digest(evidence["calibration"]), wrapper_sha256=_digest(evidence["wrapper"]),
                    runs_sha256=_digest(evidence["runs_sha256"]), analysis_code_sha256=analysis_code,
                    plan_code_sha256=plan_code))
    return metadata, coverage, data


def _arm(value):
    return _label(value, ARM)


def _read_scope(raw):
    details = raw["by_seed"] if "by_seed" in raw else dict.fromkeys(map(str, SEEDS), raw)
    require(set(details) == set(map(str, SEEDS)), "Unexpected scope seed schedule")
    return tuple(Scope(_count(row["original_rows"]), _count(row["treated_rows"]), _count(row["swaps"]),
                       *(_count(row[key]) if row[key] is not None else None for key in ("factor_d", "factor_c")),
                       tuple((_arm(arm), _count(dose)) for arm, dose in row["doses"]))
                 for row in (details[str(seed)] for seed in SEEDS))


def _operation(row, selectors):
    selector, divisor, visibility, comparison = (row[field] for field in
                                                  ("selector", "divisor", "visibility", "comparison"))
    require(selector in selectors and divisor in DIVISORS and visibility in ROLES and comparison in COMPARISONS,
            "Unplanned operation in E002 power table")
    return selector, divisor, visibility, comparison


def _study(row, selectors):
    selector, divisor, visibility, comparison = _operation(row, selectors)
    raw = row["scope"]
    require((raw is not None) == (comparison in EXACT_ONLY), "Exact intervention scope is missing or pooled")
    scope = None if raw is None else _read_scope(raw)
    specs = [spec for spec in _specs(comparison, scope, visibility)
             if (spec.name, spec.role, [list(term) for term in spec.terms])
             == (row["contrast"], row["contrast_role"], row["terms"])]
    require(len(specs) == 1, "Unexpected contrast or arm direction")
    study = Study(selector, divisor, visibility, comparison, specs[0], scope)
    require(_json(study.label["scope"]) == _json(raw), "Intervention scope does not match the normalized dose")
    return study


def _sizes(coverage):
    grid = {"observed-allocation": coverage}
    grid.update((f"{size}-per-class", dict.fromkeys(coverage, size)) for size in PER_CLASS
                if set(coverage.values()) != {size})
    return grid


def _allocated(projections, coverage):
    grid = _sizes(coverage)
    require([scenario["allocation"] for scenario in projections] == list(grid), "Unexpected planning allocation grid")
    for scenario in projections:
        alloc = grid[scenario["allocation"]]
        require(scenario["per_class"] == alloc and scenario["objects"] == sum(alloc.values()),
                "Scenario denominators disagree with their allocation")
        yield scenario["allocation"], scenario


def _trials(stats):
    rate = _number(stats["probability"])
    count = round(rate * OUTER_DRAWS)
    require(0 <= count <= OUTER_DRAWS and rate == count / OUTER_DRAWS,
            "Simulation probability does not correspond to an integer trial count")
    return count


def _diagnostic_reason(pilot, projection, available):
    if not pilot["question_views"]:
        return "no-eligible-question"
    if not pilot["observed_objects"]:
        return "missing-paired-readout"
    if not projection["pilot_classes_with_two"]:
        return "no-class-with-two-observed-objects"
    if not projection["pilot_outcome_variation_identified"]:
        return "no-within-class-outcome-variation"
    return "empty-or-degenerate-bootstrap" if not available else None


def _projections(result, coverage, key, decisions):
    first = result["first_grid_at_80pct"]
    for allocation, row in _allocated(result["projections"], coverage):
        slot = (*key, allocation)
        available = _trials(row["interval_available"])
        quantiles = tuple(value for name in ("eligible_objects", "minimum_objects_across_classes", "width")
                          for value in (_quantiles(row[name + "_q05_q50_q95"])))
        for decision, effect, counts in _decisions(row, result):
            passed, opposed, undetermined = (_trials(counts[name]) for name in ("support", "oppose", "inconclusive"))
            require(passed + opposed + undetermined == OUTER_DRAWS and passed + opposed <= available,
                    "Scenario decision counts disagree with interval availability")
            decisions.append((*slot, decision, effect, passed, opposed, undetermined))
        diagnostic = _trials(row["width_at_most_four_pp"])
        if result["direction"]:
            diagnostic = _trials(next(entry["support"] for entry in row["centered_direction_sensitivity"]
                                      if abs(entry["effect"]) == .05))
        if result["normal_gate"]:
            diagnostic = _trials(row["centered_alarm_sensitivity"][0]["support"])
        require(not first or first["allocation"] != allocation or first["objects"] == row["objects"],
                "The first planning target disagrees with its allocation")
        yield (*slot, _number(row["empirical_center"], optional=True), *quantiles,
               _trials(row["all_classes_at_least_two"]),
               available, _trials(row["coverage_all_trials"]), _trials(row["width_at_most_four_pp"]),
               _trials(row["eligible_count_reaches_zero_event_benchmark"]) if result["normal_gate"] else None,
               diagnostic, int(bool(first and first["allocation"] == allocation)))


def _decisions(row, result):
    if result["direction"]:
        yield "empirical-direction", None, row["empirical_direction"]
        for shift, values in zip(DIRECTION_EFFECTS, row["centered_direction_sensitivity"], strict=True):
            effect = result["direction"] * shift
            require(values["effect"] == effect, "Unexpected direction sensitivity shift")
            yield "centered-direction", effect, values
    if result["normal_gate"]:
        yield "empirical-normal-alarm-gate", None, row["empirical_alarm_bound"]
        for effect, values in zip(ALARM_INCREASES, row["centered_alarm_sensitivity"], strict=True):
            require(values["delta"] == effect, "Unexpected normal alarm sensitivity shift")
            yield "centered-normal-alarm-gate", effect, values


def _quantiles(values):
    if values is None:
        return (None,) * 3
    require(len(values) == 3, "Unexpected planning quantile count")
    return tuple(_number(value) for value in values)


def _metric(result, pairs):
    pilot = result["pilot"]
    counts = {key: _count(pilot[key]) for key in COUNTS}
    require(counts["candidate_objects"] == pairs == counts["candidate_views"]
            and 0 <= counts["stable_views"] <= counts["observed_views"] <= counts["question_views"]
            <= counts["eligible_views"] <= counts["candidate_views"]
            and all(counts[f"{prefix}_objects"] == counts[f"{prefix}_views"]
                    for prefix in ("eligible", "observed", "stable")),
            "Observed counts disagree with the one-view-per-object design")
    transitions = pilot["transitions"]
    measures = tuple(_number(transitions[key], optional=True) for key in TRANSITIONS) if transitions else (None,) * 8
    empirical = result["projections"][0]
    available = _trials(empirical["interval_available"])
    return (*counts.values(), _number(pilot["mean_delta"], optional=True), *measures,
            _number(pilot["objects_with_any_adverse_flip"], optional=True),
            _number(pilot["zero_adverse_event_upper"], optional=True),
            _count(empirical["pilot_classes_with_two"]), int(empirical["pilot_outcome_variation_identified"]),
            _diagnostic_reason(pilot, empirical, available))


def _tables(data, coverage, metadata):
    selectors = metadata["selectors"]
    tables = {key: [] for key in ("comparisons", "observed", "operations", "scenarios", "decisions", "joint",
                                  "question_quotas")}
    study_labels = set()
    studied = Counter()
    quotas = {}
    for index, row in enumerate(data["studies"], 1):
        study = _study(row, selectors)
        require(study not in study_labels, "Duplicate comparison in power scenarios")
        study_labels.add(study)
        operation = _operation(row, selectors)
        studied[operation] += 1
        label = study.label
        alloc = coverage[study.visibility]
        metrics = NORMAL_METRICS if study.visibility == "normal" else METRICS
        require(row["metrics"].keys() == {metric for _, metric, _, _ in metrics}, "Unexpected power metric")
        for kind, metric, _, _ in metrics:
            result = row["metrics"][metric]
            gate = study.applies_alarm_gate(metric)
            require(result["direction"] == study.direction and result["normal_gate"] is gate
                    and result["by_class"].keys() == alloc.keys(), "Metric scope disagrees with the contrast")
            key = (index, metric)
            tables["observed"].append((*key, *_metric(result, sum(alloc.values()))))
            tables["scenarios"].extend(_projections(result, alloc, key, tables["decisions"]))
            if study.name == BASELINE and metric == kind + "/strict-correct":
                for category, single in result["by_class"].items():
                    quota = _count(single["question_views"])
                    slot = (study.visibility, category, kind)
                    require(quota <= alloc[category] and quotas.setdefault(slot, quota) == quota,
                            "Automatic question quotas disagree across the original paths")
        common = row["auto_question_correlations"]
        kinds = tuple(kind + "/strict-correct" for kind in AUTO_KINDS)
        require([entry["metrics"] for entry in common] == [[kinds[j], kinds[i]] for i in range(3) for j in range(i)],
                "Unexpected auto-question correlation pairs")
        correlations = tuple(value for entry in common
                             for value in (_count(entry["common_objects"]), _number(entry["pearson"], optional=True)))
        tables["comparisons"].append((index, *operation, study.contrast.name, study.contrast.role,
                                      _json(study.contrast.terms), _json(label["scope"]) if label["scope"] else None,
                                      study.direction, *correlations))
        for allocation, joint in _allocated(row["simultaneous_auto_diagnostics"], alloc):
            directions = tuple(_trials(joint[key]) if study.direction else None for key in
                               ("empirical_all_auto_expected_directions", "centered_all_auto_expected_directions_at_five_pp"))
            tables["joint"].append((index, allocation, _trials(joint["all_auto_ci_width_at_most_four_pp"]),
                                    *directions))
    require(len(study_labels) == metadata["studies"], "Study count disagrees with the receipt")
    operations = set()
    for row in data["operation_coverage"]:
        operation = _operation(row, selectors)
        require(operation not in operations, "Duplicate operation coverage")
        operations.add(operation)
        alloc = coverage[row["visibility"]]
        require(row["classes"].keys() == alloc.keys(), "Operation coverage class roster disagrees with the receipt")
        for category, group in row["classes"].items():
            reasons = {_label(reason): _count(count) for reason, count in group["excluded_reasons"].items()}
            arms = {_arm(arm): {key: _count(counts[key]) for key in ("planned_all_seeds", "observed")}
                    for arm, counts in group["each_arm"].items()}
            counts = tuple(_count(group[key]) for key in ("candidate_views", "candidate_objects", "eligible_views",
                           "eligible_objects", "observed_all_questions", "varying_seed_scope"))
            require(counts[0] == counts[1] == alloc[category] and counts[2] == counts[3] <= counts[0]
                    and max(counts[4:]) <= counts[2], "Inconsistent operation coverage counts")
            tables["operations"].append((*operation, category, *counts, studied[operation], _json(reasons), _json(arms)))
    require(operations == set(product(selectors, DIVISORS, ROLES, COMPARISONS)), "Missing planned operation coverage")
    for role, alloc in sorted(coverage.items()):
        for category, objects in sorted(alloc.items()):
            for kind in AUTO_KINDS:
                issued = quotas[role, category, kind]
                tables["question_quotas"].append((role, category, kind, objects, issued, objects - issued))
    require(sum(quotas.values()) == metadata["questions"], "Automatic question quota totals disagree with the receipt")
    bounds = {str(size): zero_event_upper(size) for size in ZERO_SIZES}
    require(data["hypothetical_zero_event_bounds"] == bounds, "Unexpected independent zero-event bounds")
    metadata["hypothetical_zero_event_bounds"] = bounds
    return tables


OPERATION = ("selector", "budget_divisor", "visibility", "comparison")
METRIC_KEY = ("comparison_id", "metric")
SCENARIO_KEY = (*METRIC_KEY, "allocation")
FIELDS = {
    "comparisons": ("comparison_id", *OPERATION, "contrast", "contrast_role", "weighted_arms",
                    "exact_scope", "expected_direction",
                    *(f"{left}_{right}_{field}" for i, right in enumerate(AUTO_KINDS) for left in AUTO_KINDS[:i]
                      for field in ("common_objects", "pearson"))),
    "observed": (*METRIC_KEY, *COUNTS, "mean_delta", *TRANSITIONS, "objects_with_any_adverse_flip",
                 "zero_adverse_event_upper_iid_97_5", "pilot_classes_with_two",
                 "pilot_outcome_variation_identified", "observed_allocation_no_interval_reason"),
    "operations": (*OPERATION, "category", "candidate_views", "candidate_objects", "eligible_views",
                   "eligible_objects", "observed_all_questions", "varying_seed_scope", "comparison_count",
                   "excluded_reasons", "arm_availability"),
    "scenarios": (*SCENARIO_KEY, "empirical_center",
                  *(f"{name}_{q}" for name in ("eligible_objects", "minimum_objects_across_classes", "width")
                    for q in ("q05", "q50", "q95")),
                  "all_classes_at_least_two_trials", "interval_available_trials", "coverage_all_trials",
                  "width_at_most_four_pp_trials", "reaches_zero_event_object_count_trials", "reference_support_trials",
                  "first_80pct_grid"),
    "decisions": (*SCENARIO_KEY, "decision", "effect", "support_trials", "oppose_trials", "inconclusive_trials"),
    "joint": ("comparison_id", "allocation", "all_auto_ci_width_at_most_four_pp_trials",
              "empirical_all_auto_expected_directions_trials", "centered_all_auto_expected_directions_at_five_pp_trials"),
    "question_quotas": ("visibility", "category", "kind", "candidate_objects", "issued_questions", "unissued_questions"),
}


def _csv(output, name, rows):
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")

    def encode(row):
        buffer.seek(0)
        buffer.truncate()
        writer.writerow(format(value, ".10g") if isinstance(value, float) else value for value in row)
        return buffer.getvalue().encode()

    header = encode(FIELDS[name])
    block, count, files = bytearray(header), 0, []

    def flush():
        filename = f"{name}.csv" if not files else f"{name}-{len(files) + 1}.csv"
        (output / filename).write_bytes(block)
        files.append(dict(file=filename, rows=count, bytes=len(block), sha256=sha256(block).hexdigest()))

    for row in rows:
        require(len(row) == len(FIELDS[name]), "Unexpected table schema")
        raw = encode(row)
        require(len(header) + len(raw) < MAX_BYTES, "One table row exceeds the export size limit")
        if len(block) + len(raw) >= MAX_BYTES:
            flush()
            block, count = bytearray(header), 0
        block.extend(raw)
        count += 1
    flush()
    return files


def export(source: Path, evidence_sha: str, output: Path):
    require(not output.exists() and not output.is_symlink(), "Use a new power export directory")
    metadata, coverage, data = _load(source, evidence_sha)
    tables = _tables(data, coverage, metadata)
    metadata["unidentified_comparison_metrics"] = dict(sorted(Counter(
        row[-1] for row in tables["observed"] if row[-1]).items()))
    metadata["effects_provenance"] = "local-measurement"
    metadata["scenario_provenance"] = "estimate"
    metadata["iid_bound_provenance"] = "estimate"
    metadata["exporter_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".power-export-", dir=output.parent) as temporary:
        staged = Path(temporary) / "power"
        staged.mkdir()
        metadata["tables"] = {name: _csv(staged, name, rows) for name, rows in tables.items()}
        payload = (json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
        require(len(payload) < MAX_BYTES, "Power export manifest exceeds the file size limit")
        (staged / "summary.json").write_bytes(payload)
        require(not output.exists() and not output.is_symlink(), "Use a new power export directory")
        staged.rename(output)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="completed diagnostics.receipts --analysis power directory")
    parser.add_argument("--evidence-sha256", required=True, help="SHA-256 of the successful receipt")
    parser.add_argument("--output", type=Path, required=True, help="new directory for the aggregate tables")
    args = parser.parse_args(argv)
    try:
        export(args.source, args.evidence_sha256, args.output)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
