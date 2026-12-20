"""Publish aggregate-only E001 timed quality from SHA-256-pinned receipts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from real_eval.time_export import (
    ARMS, DIRECTIONS, KINDS, PREFIXES, PROJECTIONS, RESIZES, ROLES, TARGETS,
    fingerprint, flatten, numbers, quantiles, schedules, shape_label, slots,
)

SCHEMA = "E001.Real-IAD.timed-tables.v1"
TIMED_SCHEMA = "E001.Real-IAD.timed-quality.v1"
PUBLIC_TIMING_SCHEMA = "realiad-e001-time-export-v1"
MAX_BYTES = 900_000
STATUSES = ("missing-timing", "timing-diagnostic", "partial-timing", "partial-quality",
            "partial-quality-source", "paired-coverage-complete")
VISIBILITY = ("all", "normal", "visible")
QUALITY_SETS = (*DIRECTIONS, "independent")
QUALITY_FIELDS = ("correct", "accuracy", "invalid")
BINARY_FIELDS = ("positives", "negatives", "tp", "tn", "fp", "fn", "invalid_positive",
                 "invalid_negative", "tpr", "tnr", "fpr", "balanced_accuracy")
PAIRED_FIELDS = ("n", "pieces", "clusters", "categories", "before", "after", "both_right", "both_wrong",
                 "wrong_to_right", "right_to_wrong", "net", "delta_pp", "retained", "lo_pp", "hi_pp", "bootstrap_draws")
GEOMETRY_FIELDS = ("n", "k", "text_n", "grid", "input_hash", "visual_hash", "selected_sha",
                   "position_hash", "pre_position_hash", "option_ids", "reference_n", "length", "selected",
                   "bank_sha", "bank_manifest_sha256")
MISMATCH_FIELDS = ("geometry", "raw_response", "generated_ids", "stop", "first_hash", "option_logits", "s",
                   "generated_label", "generated_correctness", "common_label", "common_correctness")
CHECK_FIELDS = ("p50_at_least_10pct", "speedup_ci_above_one", "p50_ci_at_least_10pct", "p95_ci_within_5pct")
RETEST_STATES = ("equal-time", "different-time", "missing-main-retest", "cross-card-retest",
                 "different-timing-schedule", "unverified-calibration-receipt", "missing-timescore-retest")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(path, expected):
    raw = Path(path).read_bytes()
    require(sha256(raw).hexdigest() == fingerprint(expected), "Input SHA-256 mismatch")
    return raw


def key(row):
    return row["candidate"], row["projection"]


def load_timed(path, expected):
    record = json.loads(pinned(path, expected))
    scope, edge = record["scope"], record["edge"]
    require(record["schema"] == TIMED_SCHEMA and record["source_type"] == "local-measurement"
            and record["formal_efficiency"] == "undetermined", "Expected an E001 timed-quality measurement")
    require((scope, edge) in (("quick", 672), ("quick", 1024), ("main", 672)), "Unknown timed cohort")
    timing = {}
    for source in record["timing_sources"]:
        fingerprint(source["summary_sha256"])
        lock = source.get("resize_calibration_sha256")
        timing[source["summary_sha256"]] = fingerprint(lock) if lock is not None else None
    require(len(timing) == len(record["timing_sources"]), "Duplicate timescore receipts")
    quality = record["quality_source"]
    rows = {}
    for row in record["rows"]:
        arm, projection = key(row)
        status = row["status"]
        coverage = row["coverage"]
        missing = {tuple(slot) for slot in coverage["missing_slots"]}
        complete = coverage["timing_complete"]
        require(arm in ARMS and projection in PROJECTIONS and status in STATUSES and key(row) not in rows,
                "Duplicate or unknown timed comparison")
        require(missing <= slots(scope) and len(missing) == len(coverage["missing_slots"])
                and complete == (not missing and len(coverage.get("timing_schedules", ())) == 1),
                "Invalid timing coverage")
        require((status == "missing-timing" and missing == slots(scope) and "timescore_sha256" not in row)
                or (status != "missing-timing" and row["timescore_sha256"] in timing),
                "Comparison lacks a verified timing source reference")
        require((status == "timing-diagnostic") == (arm in PREFIXES and status != "missing-timing")
                and (arm not in PREFIXES or not any(field in row for field in
                     ("timed_quality", "quality_run_same_questions", "provisional_latency_checks"))),
                "Prefix can only have timing diagnostics")
        rows[key(row)] = row
    expected_arms = (*PREFIXES, "vs-3", "vs-8") if scope == "quick" else TARGETS
    require(set(product(expected_arms, PROJECTIONS)) <= rows.keys(), "Timed summary omitted expected configurations")
    summary = dict(timed_quality_sha256=expected, scope=scope, edge=edge,
                   analysis_sha256=fingerprint(record["analysis_sha256"]),
                   cohort_sha256=fingerprint(record["cohort_sha256"]),
                   timing_sources=[dict(summary_sha256=digest, resize_calibration_sha256=lock)
                                   for digest, lock in sorted(timing.items())],
                   timing_receipts=len(record["timing_run_receipts"]),
                   quality_provenance_sha256=fingerprint(quality["provenance_sha256"]),
                   quality_calibration_sha256=fingerprint(quality["calibration_sha256"]),
                   quality_run_list_sha256=[fingerprint(s) for s in quality["run_lists_sha256"]],
                   quality_receipts=len(quality["source_runs"]),
                   **numbers(quality, ("threshold", "noise_band")))
    return summary, rows, timing


def public_table(source, expected, *, scope, name, cohort):
    source = Path(source)
    summary = json.loads(pinned(source, expected))
    require(summary["schema"] == PUBLIC_TIMING_SCHEMA and summary["scope"] == scope
            and summary["provenance"] == "local-measurement" and summary["design_sha256"] == cohort,
            "Unexpected timing publication, scope, or cohort")
    rows, receipts = [], []
    published = summary["tables"].get(name, [])
    for index, item in enumerate(published, start=1):
        label = name if index == 1 else f"{name}-{index}"
        require(item["file"] == f"{label}.csv", "Unexpected publication filename")
        raw = pinned(source.with_name(item["file"]), item["sha256"])
        parsed = list(csv.DictReader(StringIO(raw.decode())))
        require((len(raw), len(parsed)) == (item["bytes"], item["rows"]), "Timing table receipt disagrees")
        rows.extend(parsed)
        receipts.append(fingerprint(item["sha256"]))
    receipt = dict(summary_sha256=expected, table=name, table_sha256=receipts)
    return summary, rows, receipt


def calibration(source, expected, cohort):
    summary, rows, receipt = public_table(source, expected, scope="cal", name="calibration", cohort=cohort)
    locks = {fingerprint(r["calibration_sha256"]) for r in summary["sources"] if r["calibration_file_verified"] is True}
    choices = {}
    for row in rows:
        identity = key(row)
        require(row["scope"] == "cal" and row["edge"] == "672" and row["suite"] == "wall" and row["fixed"] == "8"
                and identity[0] in TARGETS and identity[1] in PROJECTIONS and identity not in choices,
                "Unexpected calibration key")
        lock, resize = row["lock_sha256"], row["resize"]
        require(row["status"] == "frozen" and lock in locks and resize in RESIZES, "Calibration choice must be frozen")
        target_ms, resize_ms = (float(row[k]) for k in ("target_ms", "resize_ms"))
        require(min(target_ms, resize_ms) > 0, "Calibration medians must be positive")
        choices[identity] = dict(resize=resize, lock_sha256=lock, calibration_fixed_ids=8,
                                 calibration_target_p50_ms=target_ms, calibration_resize_p50_ms=resize_ms,
                                 calibration_resize_over_target=resize_ms / target_ms)
    require(choices.keys() == set(product(TARGETS, PROJECTIONS)), "Frozen calibration choices are incomplete")
    return choices, receipt


def retests(source, expected, cohort, timing):
    summary, rows, receipt = public_table(source, expected, scope="main", name="equal-time", cohort=cohort)
    matches = {fingerprint(row["summary_sha256"]) for row in summary["sources"]} & timing.keys()
    require(matches, "Main publication does not cite a timed-quality timescore source")
    by_key = {}
    for row in rows:
        if row["fixed"] != "0":
            continue
        identity = key(row)
        require(row["scope"] == "main" and row["edge"] == "672" and row["suite"] == "wall"
                and identity[0] in TARGETS and identity[1] in PROJECTIONS and identity not in by_key
                and row["status"] in RETEST_STATES, "Unexpected natural retest key or status")
        by_key[identity] = row
    return by_key, matches, receipt


def quality_slices(rows):
    for task, visibility in product(KINDS, VISIBILITY):
        name = task if visibility == "all" else f"{task}-{visibility}"
        for rule in ("generated", "common") if task == "binary" else ("generated",):
            if rule in rows.get(name, {}):
                yield (task, visibility, rule), rows[name][rule]


def quality_set(row, sample):
    if sample == "independent":
        return row.get("quality_run_same_questions", {})
    return row.get("timed_quality", {}).get(sample, {})


def quality_rows(base, row):
    for sample in QUALITY_SETS:
        for (task, visibility, rule), stat in quality_slices(quality_set(row, sample)):
            fields = QUALITY_FIELDS + (BINARY_FIELDS if task == "binary" else ())
            yield dict(base, sample=sample, task=task, visibility=visibility, rule=rule,
                       **numbers(stat["paired"], PAIRED_FIELDS),
                       **flatten(stat["full"], fields, prefix="full_"),
                       **flatten(stat["candidate"], fields, prefix="candidate_"))


def agreement_row(base, comparison, direction, role, audit):
    fields = tuple(f"{field}_mismatch" for field in MISMATCH_FIELDS if f"{field}_mismatch" in audit)
    geometry = audit["geometry_fields"]
    return dict(base, comparison=comparison, direction=direction, role=role,
                **numbers(audit, ("questions", "left_only", "right_only", *fields)),
                binary_questions=numbers(audit, ("binary_questions",))["binary_questions"] if audit["questions"] else 0,
                **{"geometry_" + field: numbers(geometry, (field,))[field] if field in geometry
                   else (0 if audit["questions"] else None) for field in GEOMETRY_FIELDS})


def agreement_rows(base, row):
    for role in ROLES:
        if role in row.get("forward_reverse", {}):
            yield agreement_row(base, "forward-vs-reverse", "both", role, row["forward_reverse"][role])
    for direction in DIRECTIONS:
        for role in ROLES:
            audit = row.get("timing_vs_quality", {}).get(direction, {}).get(role)
            if audit is not None:
                yield agreement_row(base, "timed-vs-independent", direction, role, audit)
        audit = row.get("resize_one_vs_paired_full", {}).get(direction)
        if audit is not None:
            yield agreement_row(base, "full-vs-resize-one", direction, "both", audit)


def timing_rows(base, row):
    coverage = row["coverage"]
    for direction, task in product(("both", *DIRECTIONS), KINDS):
        timing = row.get("latency", {}).get(direction, {}).get(task)
        if timing is None:
            continue
        counts = numbers(timing, ("requests", "unique_questions", "objects", "categories"))
        for metric in ("e2e", "ttft"):
            stats = timing[metric]
            out = dict(base, direction=direction, task=task, metric=metric,
                       timing_complete=coverage["timing_complete"], **counts,
                       **numbers(stats, ("p50_speedup", "p50_ratio", "p95_ratio", "p50_diff_ms", "p95_diff_ms")))
            for name in ("p50_speedup_ci", "p50_ratio_ci", "p95_ratio_ci", "p50_diff_ci_ms", "p95_diff_ci_ms"):
                values = stats[name]
                require(len(values) == 2 and all(type(x) in (float, int) for x in values), "Invalid latency interval")
                out[name + "_lo"], out[name + "_hi"] = values
            for role in ROLES:
                role_stats = timing[role]
                fields = ("min_ids", "max_ids", "peak_allocated", "peak_reserved")
                out.update(quantiles(role_stats[metric], role, "_ms"),
                           **quantiles(role_stats["output_ids"], role + "_ids"),
                           **flatten(role_stats, fields, prefix=role + "_"),
                           **{role + "_shape": shape_label(timing, role),
                              role + "_e2e_p95_tail_objects": numbers(role_stats, ("p95_tail_objects",))["p95_tail_objects"]})
            yield out


def coverage_row(base, row):
    coverage = row["coverage"]
    scope = base["scope"]
    arm = base["candidate"]
    missing = {tuple(slot) for slot in coverage["missing_slots"]}
    source_arm = row.get("quality_run_arm")
    require(source_arm is None or source_arm in (*ARMS, "full"), "Unknown independent quality arm")
    status = row["status"]
    quality_state = ("not-applicable-prefix" if arm in PREFIXES else
                     "missing-timed-quality" if status == "missing-timing" else
                     "manual-quality-pending")
    out = dict(base, status=status, quality_gate=quality_state, quality_run_arm=source_arm,
               timescore_sha256=row.get("timescore_sha256"), expected_slots=len(slots(scope)),
               accepted_slots=len(slots(scope) - missing),
               missing_slots=json.dumps(sorted(missing), separators=(",", ":")),
               timing_schedules=schedules(coverage) if "timing_schedules" in coverage else None,
               **numbers(coverage, [field for field in
                  ("timing_complete", "expected_questions", "expected_objects", "quality_source_expected",
                   "quality_source_expected_objects", "quality_matched_questions") if field in coverage]))
    for field, keys in (("observed_questions", DIRECTIONS), ("quality_source_questions", ROLES),
                        ("quality_source_objects", ROLES)):
        if field in coverage:
            out.update(flatten(coverage[field], keys, prefix=field + "_"))
    return out


def latency_check_row(base, row):
    checks = row.get("provisional_latency_checks")
    state = "outside-main-protocol"
    if base["scope"] == "main" and base["projection"] == "last" and base["candidate"] not in PREFIXES:
        state = "missing-or-incomplete" if checks is None else "provisional"
    out = dict(base, check_status=state)
    if state == "provisional":
        tail = checks["p95_ci_state"]
        require(tail in ("within-tolerance", "above-tolerance", "undetermined"), "Unknown P95 check state")
        out.update(numbers(checks, CHECK_FIELDS), p95_ci_state=tail)
    return out


def same_questions(target, resize, sample):
    """Coverage proves set identity only when both span the whole frozen cohort."""
    a, b = target["coverage"], resize["coverage"]
    expected = a["expected_questions"]
    if expected != b["expected_questions"]:
        return False
    if sample == "independent":
        return (a.get("quality_matched_questions") == b.get("quality_matched_questions") == expected
                and all(cov.get("observed_questions", {}).get(d) == expected
                        for cov, d in product((a, b), DIRECTIONS)))
    return all(cov.get("observed_questions", {}).get(sample) == expected for cov in (a, b))


def resize_quality(base, target, resize):
    for sample in QUALITY_SETS:
        left, right = (dict(quality_slices(quality_set(r, sample))) for r in (target, resize))
        if not left or not right:
            yield dict(base, sample=sample, quality_status="missing-same-question-quality")
            continue
        if not same_questions(target, resize, sample):
            yield dict(base, sample=sample, quality_status="partial-common-roster-unverified")
            continue
        require(left.keys() == right.keys(), "Full frozen quality slices must align")
        for (task, visibility, rule), a in left.items():
            b = right[task, visibility, rule]
            n = a["paired"]["n"]
            require(n == b["paired"]["n"], "Full frozen quality denominators disagree")
            yield dict(base, sample=sample, task=task, visibility=visibility, rule=rule, n=n,
                       quality_status="same-frozen-questions", paired_transitions_status="unavailable-in-aggregate",
                       target_correct=a["candidate"]["correct"], resize_correct=b["candidate"]["correct"],
                       target_invalid=a["candidate"]["invalid"], resize_invalid=b["candidate"]["invalid"],
                       target_accuracy=a["candidate"]["accuracy"], resize_accuracy=b["candidate"]["accuracy"],
                       target_minus_resize_pp=100 * (a["candidate"]["correct"] - b["candidate"]["correct"]) / n)


def resize_timing(base, target, resize, timing, public, matches):
    out = dict(base, timing_status="missing-main-input")
    if target is None:
        return out
    if resize is None:
        return dict(out, timing_status="missing-frozen-resize-comparison")
    out["timing_status"] = "missing-or-incomplete-main-retest"
    if not all(row["coverage"]["timing_complete"] for row in (target, resize)):
        return out
    ta, rz = (r["latency"]["both"]["all"]["candidate"]["e2e"]["p50"] for r in (target, resize))
    require(min(ta, rz) > 0, "Main retest medians must be positive")
    ratio = rz / ta
    out.update(target_p50_ms=ta, resize_p50_ms=rz, resize_over_target=ratio, resize_minus_target_ms=rz - ta,
               same_timing_schedule=target["coverage"]["timing_schedules"] == resize["coverage"]["timing_schedules"])
    source_shas = {r["timescore_sha256"] for r in (target, resize)}
    if any(timing[digest] != base["lock_sha256"] for digest in source_shas):
        return dict(out, timing_status="unverified-calibration-receipt")
    if public is None or not source_shas <= matches:
        return dict(out, timing_status="same-card-receipt-unavailable")
    require(public["resize"] == base["resize"] and public["lock_sha256"] == base["lock_sha256"],
            "Main retest did not use the frozen calibration choice")
    status = public["status"]
    if status in ("missing-main-retest", "missing-timescore-retest"):
        return dict(out, timing_status=status)
    require(all(math.isclose(actual, float(public[name]), rel_tol=1e-9) for actual, name in
                ((ta, "target_ms"), (rz, "resize_ms"))), "Published retest medians disagree with timed quality")
    require(public["same_shard_cards"] in ("True", "False")
            and public["same_timing_schedule"] == str(out["same_timing_schedule"]), "Retest pair plans disagree")
    same_cards = public["same_shard_cards"] == "True"
    if status != "unverified-calibration-receipt":
        expected = ("cross-card-retest" if not same_cards else
                    "different-timing-schedule" if not out["same_timing_schedule"] else
                    "equal-time" if .95 <= ratio <= 1.05 else "different-time")
        require(status == expected and (status != "equal-time" or public["calibration_receipt_verified"] == "True"),
                "Retest classification disagrees with timing evidence")
    return dict(out, timing_status=status, same_shard_cards=same_cards)


def render(tables, folder, name):
    rows = tables[name]
    columns = list(dict.fromkeys(k for row in rows for k in row))
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, columns, lineterminator="\n")
    writer.writeheader()
    header = buffer.getvalue().encode()
    files = []
    block = bytearray(header)
    count = 0

    def flush():
        filename = name + (f"-{len(files) + 1}" if files else "") + ".csv"
        (folder / filename).write_bytes(block)
        files.append(dict(file=filename, rows=count, bytes=len(block), sha256=sha256(block).hexdigest()))

    for row in rows:
        require(all(not isinstance(value, float) or math.isfinite(value) for value in row.values()),
                "Nonfinite aggregate statistic")
        buffer.truncate(0)
        buffer.seek(0)
        writer.writerow(row)
        raw = buffer.getvalue().encode()
        require(len(header) + len(raw) < MAX_BYTES, "Aggregate CSV row exceeds the size limit")
        if len(block) + len(raw) >= MAX_BYTES:
            flush()
            block, count = bytearray(header), 0
        block.extend(raw)
        count += 1
    flush()
    return files


def export(sources, calibration_source, output, main_publication=None):
    require(not output.exists(), "Use a new output directory")
    loaded = [load_timed(*source) for source in sources]
    loaded.sort(key=lambda source: (source[0]["scope"], source[0]["edge"]))
    inputs = [source[0] for source in loaded]
    cohorts = {source["cohort_sha256"] for source in inputs}
    require(len(cohorts) == 1 and len({(s["scope"], s["edge"]) for s in inputs}) == len(inputs),
            "Use one frozen cohort and only one timed summary per scope and edge")
    cohort, = cohorts
    choices, cal_receipt = calibration(*calibration_source, cohort)
    tables = defaultdict(list)
    main, main_timing, published, matches = {}, {}, {}, set()
    publication_receipt = None
    for source, rows, timing in loaded:
        scope, edge = source["scope"], source["edge"]
        if scope == "main":
            main, main_timing = rows, timing
        for (candidate, projection), row in sorted(rows.items()):
            base = dict(scope=scope, edge=edge, candidate=candidate, projection=projection)
            tables["coverage"].append(coverage_row(base, row))
            tables["quality"].extend(quality_rows(base, row))
            tables["latency"].extend(timing_rows(base, row))
            tables["agreement"].extend(agreement_rows(base, row))
            tables["latency-checks"].append(latency_check_row(base, row))
    if main_publication is not None:
        require(main, "A main timing publication requires a pinned main timed-quality source")
        published, matches, publication_receipt = retests(*main_publication, cohort, main_timing)
    for (candidate, projection), choice in sorted(choices.items()):
        target = main.get((candidate, projection))
        resize = main.get((choice["resize"], projection))
        base = dict(scope="main", edge=672, candidate=candidate, projection=projection, **choice)
        tables["resize"].append(resize_timing(base, target, resize, main_timing, published.get((candidate, projection)), matches))
        quality_base = dict(scope="main", edge=672, candidate=candidate, projection=projection, resize=choice["resize"])
        if target is not None and resize is not None:
            tables["resize-quality"].extend(resize_quality(quality_base, target, resize))
        else:
            state = "missing-main-input" if target is None else "missing-frozen-resize-comparison"
            tables["resize-quality"].append(dict(quality_base, quality_status=state))
    with TemporaryDirectory(dir=output.parent, prefix=".timed-tables-") as scratch:
        stage = Path(scratch, "publication")
        stage.mkdir()
        manifests = {name: render(tables, stage, name) if tables[name] else [] for name in sorted(tables)}
        summary = dict(schema=SCHEMA, evidence="local-measurement", cohort_sha256=cohort, inputs=inputs,
                       calibration=cal_receipt, main_publication=publication_receipt,
                       exporter_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                       formal_quality="pending", formal_efficiency="undetermined",
                       coverage=dict(sorted(Counter(r["status"] for r in tables["coverage"]).items())),
                       tables=manifests)
        raw = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode()
        require(len(raw) < MAX_BYTES, "Evidence summary exceeds the size limit")
        (stage / "summary.json").write_bytes(raw)
        require(not output.exists(), "Use a new output directory")
        stage.rename(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timed", action="append", nargs=2, metavar=("TIMED_QUALITY", "SHA256"), required=True)
    parser.add_argument("--calibration", nargs=2, metavar=("CAL_PUBLIC_SUMMARY", "SHA256"), required=True)
    parser.add_argument("--main-publication", nargs=2, metavar=("MAIN_PUBLIC_SUMMARY", "SHA256"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        export(args.timed, args.calibration, args.output, args.main_publication)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"Timed table export failed: {exc}\n")


if __name__ == "__main__":
    main()
