"""Export aggregate-only E001 tables from fresh real_eval.timescore summaries."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from itertools import product
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory


SCHEMA = "realiad-e001-timing-v1"
SCOPES = ("main", "cal", "quick")
PROJECTIONS = ("last", "all")
DIRECTIONS = ("forward", "reverse")
LENGTHS = (1, 8, 0)
SUITES = ("wall", "segments")
KINDS = ("all", "binary", "type", "location")
ROLES = ("full", "candidate")
TARGETS = tuple(f"{method}-{divisor}" for method in (
    "uniform", "norm", "div", "vs", "balanced", "AP192", "P61-160510", "merger-only"
) for divisor in (3, 8))
RESIZES = ("resize-0.5", "resize-0.67", "resize-0.8", "resize-0.9", "resize-1")
PREFIXES = ("prefix-3", "prefix-8")
ARMS = (*TARGETS, *RESIZES, *PREFIXES)
PARTS = ("preprocess", "vision", "embed", "features", "bank_transfer", "patch_search", "merger_search",
         "risk", "neighbors", "residual_gram", "window_transfer", "window", "select", "compact",
         "prefill", "projection", "decode", "residual")
FIELDS = ("scope", "edge", "candidate", "projection", "suite", "fixed")
MAX_BYTES = 950_000


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(data).hexdigest()


def fingerprint(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Invalid SHA-256 receipt")
    return value


@dataclass(frozen=True)
class Source:
    sha: str
    data: dict
    calibration_sha: str | None
    calibration_verified: bool


def load(source):
    path = source / "summary.json" if source.is_dir() else source
    raw = path.read_bytes()
    data = json.loads(raw)
    if data["schema"] != SCHEMA or data["provenance"] != "local-measurement":
        raise ValueError("Expected a real_eval.timescore local-measurement summary")
    fingerprint(data["design_sha256"])
    receipt = data["frozen_calibration"]
    lock_sha = fingerprint(receipt["sha256"]) if receipt else None
    lock_file = path.with_name("resize-calibration.json")
    verified = False
    if lock_sha and lock_file.is_file():
        lock_bytes = lock_file.read_bytes()
        lock = json.loads(lock_bytes)
        if (sha256(lock_bytes).hexdigest() != lock_sha or lock["schema"] != SCHEMA
                or lock["design_sha256"] != data["design_sha256"]
                or lock["matches"] != data["resize_calibration"]):
            raise ValueError("Calibration file disagrees with its timescore receipt")
        verified = True
    return Source(sha256(raw).hexdigest(), data, lock_sha, verified)


def label(row):
    key = {field: row[field] for field in FIELDS}
    scope, edge, candidate, projection, suite, fixed = key.values()
    if (scope not in SCOPES or edge not in (672, 1024) or candidate not in ARMS
            or projection not in PROJECTIONS or suite not in SUITES or fixed not in LENGTHS):
        raise ValueError("Unknown timing comparison key")
    return key


def key_for(row):
    return tuple(label(row).values())


def slots(scope):
    return set(product(range(4 if scope == "main" else 1), DIRECTIONS))


def cohort_keys(scope, calibration_controls):
    cohorts = {
        "main": ((672,), TARGETS, LENGTHS),
        "cal": ((672,), (*TARGETS, *RESIZES), (8,)),
        "quick": ((672, 1024), (*PREFIXES, "vs-3", "vs-8"), LENGTHS),
    }
    edges, candidates, lengths = cohorts[scope]
    expected = set(product((scope,), edges, candidates, PROJECTIONS, ("wall",), lengths))
    if scope == "main":
        expected.update((scope, edge, arm, projection, "wall", fixed)
                        for edge, projection, arm in calibration_controls for fixed in (8, 0))
    return expected


def numbers(row, fields):
    values = {field: row[field] for field in fields}
    if any(v is not None and type(v) not in (bool, int, float) for v in values.values()):
        raise ValueError("Expected scalar aggregate statistics")
    return values


def flatten(row, fields, *, prefix=""):
    return {f"{prefix}{key}": val for key, val in numbers(row, fields).items()}


def quantiles(row, prefix, unit=""):
    return {f"{prefix}_{q}{unit}": v for q, v in numbers(row, ("p50", "p95")).items()}


def observed(stats, metric, role):
    row = stats[role]
    fields = ("min_ids", "max_ids", "peak_allocated", "peak_reserved",
              "peak_transient", "decode_ids_per_sec", "decode_ms_per_id")
    return dict(**quantiles(row[metric], role, "_ms"), **quantiles(row["output_ids"], role + "_ids"),
                **{role + "_e2e_p95_tail_objects": int(row["p95_tail_objects"])},
                **flatten(row, fields, prefix=role + "_"))


def metric_rows(base, stats):
    counts = numbers(stats, ("requests", "unique_questions", "objects", "categories", "repeats"))
    for metric in ("e2e", "ttft"):
        values = stats[metric]
        row = dict(base, metric=metric, **counts)
        for role in ROLES:
            row.update(observed(stats, metric, role))
        columns = ("p50_speedup", "p50_ratio", "p95_ratio", "p50_diff_ms", "p95_diff_ms")
        row.update(numbers(values, columns))
        for name in (*columns[:3], "p50_diff", "p95_diff"):
            ci = name + "_ci" + ("_ms" if name.endswith("diff") else "")
            row[ci + "_lo"], row[ci + "_hi"] = map(float, values[ci])
        yield row


def shape_label(stats, role):
    return ";".join(f"{h}x{w}:N={n}:K={k}" for h, w, n, k in (
        (*map(int, shape["processor_px"]), int(shape["n"]), int(shape["k"]))
        for shape in stats[role]["shapes"]))


def pair_coverage(key, row, source, tables):
    base = dict(zip(FIELDS, key, strict=True))
    expected = slots(base["scope"])
    pairs = {(p["shard"], p["direction"]): p for p in row["pairs"]} if row else {}
    if row and (pairs.keys() - expected or len(pairs) != len(row["pairs"])):
        raise ValueError("Duplicate or unexpected pair slot in timescore summary")
    missing = expected - pairs.keys()
    status = "missing-comparison"
    if row:
        complete = not missing and len(row["timing_schedules"]) == 1
        if row["complete"] != complete or {tuple(slot) for slot in row["missing"]} != missing:
            raise ValueError("Coverage disagrees with timescore comparison status")
        status = "complete" if complete else "partial" if missing else "mixed-schedules"
        for (shard, direction), pair in sorted(pairs.items()):
            tables["pairs"].append(dict(base, shard=shard, direction=direction, summary_sha256=source.sha,
                                        pair_record_sha256=digest(pair), gap_seconds=float(pair["gap_seconds"])))
    for shard, direction in sorted(missing):
        tables["defects"].append(dict(base, shard=shard, direction=direction,
                                      affected_roles="full,candidate", defect="missing-accepted-pair"))
    if status == "mixed-schedules":
        tables["defects"].append(dict(base, defect="mixed-timing-schedules"))
    tables["coverage"].append(dict(base, status=status, expected_pairs=len(expected), accepted_pairs=len(pairs),
                                    summary_sha256=source.sha if source else None,
                                    timing_schedules=schedules(row) if row else None))
    return status


def schedules(row):
    return json.dumps([[[int(fixed), float(pause), int(setup)] for fixed, pause, setup in schedule]
                       for schedule in row["timing_schedules"]], separators=(",", ":"))


def timing(base, group, status, tables):
    for direction in ("both", *DIRECTIONS):
        for task in KINDS:
            stats = group["subsets"].get(direction, {}).get(task)
            if stats is None:
                continue
            if status != "complete" and direction == "both":
                continue
            subset = dict(base, direction=direction, task=task, comparison_status=status,
                          full_shape=shape_label(stats, "full"), candidate_shape=shape_label(stats, "candidate"))
            tables["timing-" + direction].extend(metric_rows(subset, stats))
            if group["suite"] == "segments":
                full, candidate = (stats[role]["segments"] for role in ROLES)
                for part in PARTS:
                    if part not in full and part not in candidate:
                        continue
                    values = {}
                    for role, costs in (("full", full), ("candidate", candidate)):
                        if part in costs:
                            values.update(quantiles(costs[part], role, "_ms"))
                    if part in full and part in candidate:
                        for q in ("p50", "p95"):
                            values[q + "_diff_ms"] = candidate[part][q] - full[part][q]
                    tables["segments"].append(dict(subset, segment=part, **values))
    checks = group.get("provisional_latency_checks")
    if checks and status == "complete" and group["candidate"] in TARGETS:
        tail = checks["p95_ci_state"]
        if tail not in ("within-tolerance", "above-tolerance", "undetermined"):
            raise ValueError("Unknown provisional P95 check")
        tables["latency-checks"].append(dict(base, p95_ci_state=tail, quality_gate="pending",
            **numbers(checks, ("p50_at_least_10pct", "speedup_ci_above_one", "p95_ci_within_5pct",
                               "p50_ci_at_least_10pct"))))


def card_map(group):
    return {p["shard"]: tuple(p["gpu"]) for p in group["pairs"]}


def projection_latency(groups, tables):
    columns = defaultdict(dict)
    for (scope, edge, arm, projection, suite, fixed), (_, row) in groups.items():
        columns[scope, edge, arm, suite, fixed][projection] = row
    for (scope, edge, arm, suite, fixed), rows in sorted(columns.items()):
        base = dict(scope=scope, edge=edge, candidate=arm, suite=suite, fixed=fixed)
        complete = {p: row for p, row in rows.items() if row["complete"]}
        saving = {p + "_saving": 1 - row["subsets"]["both"]["all"]["e2e"]["p50_ratio"]
                  for p, row in complete.items()}
        status = "missing-complete-column"
        if complete.keys() == set(PROJECTIONS):
            last, all_ = (complete[p] for p in PROJECTIONS)
            cards = card_map(last) == card_map(all_)
            schedule = schedules(last) == schedules(all_)
            status = "matched" if cards and schedule else "different-card-or-schedule"
            saving.update(same_cards=cards, same_timing_schedule=schedule)
            if status == "matched":
                saving["all_minus_last_saving"] = saving["all_saving"] - saving["last_saving"]
        else:
            for projection in (p for p in PROJECTIONS if p not in complete):
                tables["defects"].append(dict(base, projection=projection, defect="missing-projection-column"))
        tables["projection-latency"].append(dict(base, status=status, **saving))


def projection_consistency(scope, groups, sources, tables):
    checked = set()
    fields = ("requests", "logits_equal", "option_argmax_equal", "first_id_equal", "generated_ids_equal",
              "response_equal", "option_diff_max_abs", "option_pairwise_margin_diff_max_abs", "vocab_max_abs")
    for source in sources:
        for row in source.data["projection_consistency"]:
            observed_scope, edge, arm, suite, shard, fixed, direction, role = row["key"]
            if observed_scope != scope:
                continue
            key = scope, edge, arm, suite, shard, fixed, direction, role
            left = groups.get((scope, edge, arm, "last", suite, fixed))
            right = groups.get((scope, edge, arm, "all", suite, fixed))
            if (shard, direction) not in slots(scope) or role not in ROLES or not left or not right:
                raise ValueError("Projection audit has an unexpected comparison key")
            if key in checked or left[0] != source or right[0] != source:
                raise ValueError("Projection audit disagrees with selected source summary")
            checked.add(key)
            base = dict(scope=scope, edge=edge, candidate=arm, suite=suite, shard=shard,
                        fixed=fixed, direction=direction, role=role)
            tables["projection-consistency"].append(dict(base, summary_sha256=source.sha,
                **numbers(row, ("same_card", *[field for field in fields if field in row]))))
    for (scope, edge, arm, projection, suite, fixed), (_, left) in groups.items():
        if projection != "last" or suite != "wall":
            continue
        right = groups.get((scope, edge, arm, "all", suite, fixed))
        if not right:
            continue
        common = ({(p["shard"], p["direction"]) for p in left["pairs"]}
                  & {(p["shard"], p["direction"]) for p in right[1]["pairs"]})
        for (shard, direction), role in product(sorted(common), ROLES):
            if (scope, edge, arm, suite, shard, fixed, direction, role) not in checked:
                tables["defects"].append(dict(scope=scope, edge=edge, candidate=arm, suite=suite,
                    fixed=fixed, shard=shard, direction=direction, affected_roles=role,
                    defect="missing-projection-consistency-audit"))


def report_calibration(scope, sources, relevant, tables):
    verified_locks = {s.calibration_sha: {(r["edge"], r["projection"], r["candidate"], r["chosen"])
                      for r in s.data["resize_calibration"] if r["status"] == "frozen"}
                      for s in sources if s.calibration_verified}
    retests = set()
    for source in relevant:
        if scope == "cal":
            for row in source.data["resize_calibration"]:
                base = label(dict(row, scope=scope, suite="wall", fixed=8))
                frozen = row["status"] == "frozen"
                status = "incomplete-calibration"
                if frozen:
                    status = "frozen" if source.calibration_verified else "nearest-unlocked"
                chosen = row.get("chosen")
                available = row["available"]
                if (chosen and chosen not in RESIZES) or any(arm not in RESIZES for arm in available):
                    raise ValueError("Invalid resize choice in calibration")
                values = numbers(row, ("target_ms",))
                if frozen:
                    values.update(numbers(row, ("resize_ms", "delta_ratio")))
                    values["delta_ms"] = values["resize_ms"] - values["target_ms"]
                tables["calibration"].append(dict(base, status=status, resize=chosen,
                    available_scales=";".join(available), lock_sha256=source.calibration_sha, **values))
                for point in row.get("curve", ()):
                    if point["arm"] not in RESIZES:
                        raise ValueError("Invalid resize scale in calibration curve")
                    tables["calibration-curve"].append(dict(base, resize=point["arm"],
                        **numbers(point, ("ms",)), shape=shape_label({"resize": {"shapes": point["grid"]}}, "resize")))
        elif scope == "main":
            for row in source.data["equal_time_retest"]:
                base = label(dict(row, scope=scope, suite="wall"))
                status, resize = row["status"], row["resize"]
                if resize not in RESIZES or status not in ("equal-time", "different-time", "missing-main-retest",
                                                          "cross-card-retest", "different-timing-schedule"):
                    raise ValueError("Invalid equal-time retest record")
                lock_match = base["edge"], base["projection"], base["candidate"], resize
                verified = lock_match in verified_locks.get(source.calibration_sha, ())
                if source.calibration_sha in verified_locks and not verified:
                    raise ValueError("Equal-time retest used an unmatched calibration choice")
                fields = ("target_ms", "resize_ms", "delta_ratio", "same_shard_cards", "same_timing_schedule")
                values = numbers(row, [key for key in fields if key in row])
                if "target_ms" in values:
                    values["delta_ms"] = values["resize_ms"] - values["target_ms"]
                if status in ("equal-time", "different-time"):
                    if (values["same_shard_cards"] is not True or values["same_timing_schedule"] is not True
                            or min(values["resize_ms"], values["target_ms"]) <= 0):
                        raise ValueError("Equal-time retest has no valid same-card measurements")
                    ratio = values["resize_ms"] / values["target_ms"]
                    if (not math.isclose(values["delta_ratio"], ratio - 1, rel_tol=0, abs_tol=1e-14)
                            or (.95 <= ratio <= 1.05) != (status == "equal-time")):
                        raise ValueError("Equal-time retest disagrees with its timing checks")
                shown = "unverified-calibration-receipt" if status == "equal-time" and not verified else status
                tables["equal-time"].append(dict(base, status=shown, resize=resize,
                    lock_sha256=source.calibration_sha, calibration_receipt_verified=verified, **values))
                retests.add((tuple(base.values()), source.calibration_sha))
    if scope == "main":
        for source in sources:
            if not source.calibration_verified:
                continue
            for row in source.data["resize_calibration"]:
                if row["status"] != "frozen":
                    continue
                for fixed in (8, 0):
                    base = label(dict(row, scope=scope, suite="wall", fixed=fixed))
                    if (tuple(base.values()), source.calibration_sha) not in retests:
                        tables["equal-time"].append(dict(base, status="missing-timescore-retest", resize=row["chosen"],
                            lock_sha256=source.calibration_sha, calibration_receipt_verified=True))


def headroom(scope, sources, tables):
    for source in sources:
        for row in source.data["prefix_headroom"]:
            if row["scope"] != scope:
                continue
            base = label(row)
            fields = ("optimistic_fraction", "full_ms", "prefix_ms", "e2e_target_ms", "route_headroom_ms")
            compact = quantiles(row["compact_ms"], "compact", "_ms") if row["compact_ms"] is not None else {}
            tables["headroom"].append(dict(base, provenance="estimate", **numbers(row, fields), **compact))


def issue_rows(scope, sources, tables):
    for source in sources:
        for issue in source.data["issues"]:
            key = issue.get("key", ())
            if key and key[0] != scope:
                continue
            detail = {}
            if len(key) >= 7 and key[3] in PROJECTIONS:
                _, edge, arm, projection, suite, shard, fixed = key[:7]
                detail = label(dict(scope=scope, edge=edge, candidate=arm, projection=projection,
                                    suite=suite, fixed=fixed))
                detail["shard"] = int(shard)
                if len(key) > 7 and key[7] in DIRECTIONS:
                    detail["direction"] = key[7]
                if len(key) > 8 and key[8] in ROLES:
                    detail["affected_roles"] = key[8]
            elif len(key) == 8 and key[3] in SUITES:
                _, edge, arm, suite, shard, fixed, direction, role = key
                detail = label(dict(scope=scope, edge=edge, candidate=arm, projection="last",
                                    suite=suite, fixed=fixed))
                detail.pop("projection")
                if (shard, direction) not in slots(scope) or role not in ROLES:
                    raise ValueError("Unknown timescore projection issue key")
                detail.update(shard=shard, direction=direction, affected_roles=role)
            elif key:
                raise ValueError("Unknown timescore issue key")
            message = issue["error"]
            defect = "timescore-rejected"
            if "exactly one selected Full and candidate" in message:
                defect = "missing-or-duplicate-role"
            tables["defects"].append(dict(detail, scope=scope, scope_attributed=bool(key), defect=defect,
                summary_sha256=source.sha, issue_record_sha256=digest(issue)))


def encode_cell(value):
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Nonfinite publication statistic")
        return format(value, ".10g")
    return value


def csv_files(folder, name, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, columns, lineterminator="\n")
    writer.writeheader()
    header = buffer.getvalue().encode()
    block = bytearray(header)
    count = 0
    files = []

    def flush():
        filename = f"{name}.csv" if not files else f"{name}-{len(files) + 1}.csv"
        (folder / filename).write_bytes(block)
        files.append(dict(file=filename, rows=count, bytes=len(block), sha256=sha256(block).hexdigest()))

    for row in rows:
        buffer.seek(0)
        buffer.truncate(0)
        writer.writerow({key: encode_cell(value) for key, value in row.items()})
        raw = buffer.getvalue().encode()
        if len(raw) + len(header) >= MAX_BYTES:
            raise ValueError("A publication row exceeds the file size limit")
        if len(raw) + len(block) >= MAX_BYTES:
            flush()
            block, count = bytearray(header), 0
        block.extend(raw)
        count += 1
    flush()
    return files


def scope_report(scope, sources, groups, folder, design):
    folder.mkdir()
    tables = defaultdict(list)
    controls = {(r["edge"], r["projection"], r["chosen"]) for s in sources if s.calibration_verified
                for r in s.data["resize_calibration"] if r["status"] == "frozen"}
    expected = cohort_keys(scope, controls)
    groups = {key: value for key, value in groups.items() if key[0] == scope}
    relevant = []
    for source in sources:
        scoped = {r["scope"] for r in source.data["pair_groups"]}
        issue_scopes = {r["key"][0] for r in source.data["issues"] if r.get("key")}
        if scope in scoped | issue_scopes or not scoped:
            relevant.append(source)
    coverage = Counter()
    for key in sorted(expected | groups.keys()):
        source, row = groups.get(key, (None, None))
        status = pair_coverage(key, row, source, tables)
        coverage[status] += 1
        if row:
            timing(label(row), row, status, tables)
    if scope != "cal" and not any(key[4] == "segments" for key in groups):
        tables["defects"].append(dict(scope=scope, suite="segments", defect="no-accepted-segmented-comparison"))
    projection_latency(groups, tables)
    projection_consistency(scope, groups, relevant, tables)
    report_calibration(scope, sources, relevant, tables)
    headroom(scope, relevant, tables)
    issue_rows(scope, relevant, tables)
    files = {name: csv_files(folder, name, rows) for name, rows in sorted(tables.items()) if rows}
    receipts = [dict(summary_sha256=s.sha, calibration_sha256=s.calibration_sha,
                     calibration_file_verified=s.calibration_verified, projection_audited=s.data["projection_audited"],
                     source_issues=len(s.data["issues"])) for s in relevant]
    calibration_sources = [dict(summary_sha256=s.sha, calibration_sha256=s.calibration_sha)
                           for s in sources if scope == "main" and s.calibration_verified]
    payload = dict(schema="realiad-e001-time-export-v1", scope=scope, design_sha256=design,
                   exporter_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), provenance="local-measurement",
                   status="aggregate-results" if groups else "no-accepted-comparisons", quality_gate="pending",
                   formal_efficiency_claim="undetermined", coverage=dict(coverage), sources=receipts,
                   calibration_sources=calibration_sources, tables=files)
    summary = (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    if len(summary) >= MAX_BYTES:
        raise ValueError("Publication receipts exceed the summary file size limit")
    (folder / "summary.json").write_bytes(summary)


def export(paths, output, scopes=SCOPES):
    unique = {}
    for source in map(load, paths):
        if source.sha not in unique or source.calibration_verified:
            unique[source.sha] = source
    sources = [unique[sha] for sha in sorted(unique)]
    designs = {s.data["design_sha256"] for s in sources}
    if len(designs) != 1:
        raise ValueError("All timescore summaries must use one Real-IAD design lock")
    groups = {}
    for source in sources:
        for row in source.data["pair_groups"]:
            key = key_for(row)
            if key in groups:
                raise ValueError("Overlapping timescore comparison keys. Rescore selected attempts together.")
            groups[key] = source, row
    if output.exists():
        raise ValueError("Use a new export directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".time-export-", dir=output.parent) as temporary:
        staged = Path(temporary) / "result"
        staged.mkdir()
        for scope in scopes:
            scope_report(scope, sources, groups, staged / scope, next(iter(designs)))
        if output.exists():
            raise ValueError("Use a new export directory")
        staged.rename(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path, nargs="+", help="timescore result directories or summary.json files")
    parser.add_argument("--scope", choices=SCOPES, action="append", help="limit cohorts exported (default: all)")
    parser.add_argument("--output", type=Path, required=True, help="new directory for per-cohort tables")
    args = parser.parse_args(argv)
    try:
        export(args.summaries, args.output, tuple(dict.fromkeys(args.scope)) if args.scope else SCOPES)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
