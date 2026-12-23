"""Join accepted Real-IAD wall measurements to independent quality on the same questions."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from ivt.spec import digest, put, read, sha

from . import scoring, timescore
from .paired import Reading, binary_counts, paired_transition, rate, roster
from .stimuli import Cohort
from .time_export import FIELDS, PREFIXES, TARGETS, label
from .timing import DIRECTIONS, PROJECTIONS, SHARDS, requests

SCHEMA = "E001.Real-IAD.timed-quality.v1"
ROLES = ("full", "candidate")
GEOMETRY = (*timescore.FROZEN_PROJECTION_FIELDS, "length", "selected")
OUTPUTS = ("raw_response", "generated_ids", "stop", "first_hash", "option_logits", "s")
QUALITY_SCHEMA = "E001.Real-IAD.auto-score.v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_quality(lists, provenance, calibration, cohort):
    lock_sha = sha(calibration)
    threshold, band = scoring.read_calibration(calibration, cohort)
    evidence = read(provenance)
    require(evidence["schema"] == QUALITY_SCHEMA and evidence["cohort_sha256"] == cohort.sha
            and (evidence["calibration_sha256"], evidence["threshold"], evidence["noise_band"])
            == (lock_sha, threshold, band), "Quality score and frozen calibration disagree")
    answers, receipts = scoring.collect(scoring.resolve_runs([], lists), cohort, {"original", "control"})
    require(receipts == evidence["source_runs"], "Quality run lists disagree with the scored run receipts")
    source = dict(provenance_sha256=sha(provenance), calibration_sha256=lock_sha,
                  threshold=threshold, noise_band=band, run_lists_sha256=[sha(p) for p in lists],
                  source_runs=receipts)
    return answers, source


def timing_receipt(directory, summary):
    job = directory.parent
    request, exit_file = job / "request.json", job / "exit.json"
    manifest = read(exit_file)
    require(directory == job / "output" and manifest["rc"] == 0 and manifest["conflict"] is False
            and manifest["run_id"] == job.name, "Require a successful timing launcher receipt")
    names = set(summary["files"]) | {"protocol.json", "summary.json", "health-0.json"}
    files = {}
    for file in [request, *(directory / name for name in sorted(names))]:
        fp = sha(file)
        field = str(file.relative_to(job))
        require(manifest["files"][field] == [file.stat().st_size, fp],
                f"Timing artifact differs from launcher receipt: {job.name}/{field}")
        files[field] = fp
    return dict(run_id=job.name, exit_sha256=sha(exit_file), files=files)


def load_timing(sources, cohort, scope, edge):
    groups, runs, receipts, sources_out = {}, {}, {}, []
    expected = ({(arm, proj) for arm, proj in product(TARGETS, PROJECTIONS)} if scope == "main"
                else set(product((*PREFIXES, "vs-3", "vs-8"), PROJECTIONS)))
    for path, fingerprint in sources:
        require(scoring.fingerprint(fingerprint) and sha(path) == fingerprint,
                "Timescore summary SHA-256 differs from the pinned source")
        source = read(path)
        require(source["schema"] == timescore.SCHEMA and source["design_sha256"] == cohort.sha
                and source["provenance"] == "local-measurement", "Expected a matching timescore summary")
        receipt = dict(summary_sha256=fingerprint)
        frozen = source["frozen_calibration"]
        if scope == "main" and frozen:
            lock = Path(frozen["path"])
            require(scoring.fingerprint(frozen["sha256"]) and sha(lock) == frozen["sha256"],
                    "Frozen resize timing calibration differs from timescore receipt")
            options = read(lock)
            require(options["design_sha256"] == cohort.sha and options["schema"] == timescore.SCHEMA,
                    "Frozen resize timing calibration uses a different cohort")
            expected.update((point["chosen"], point["projection"]) for point in options["matches"]
                            if point["edge"] == edge and point["status"] == "frozen")
            receipt["resize_calibration_sha256"] = frozen["sha256"]
        sources_out.append(receipt)
        for group in source["pair_groups"]:
            key = tuple(label(group).values())
            if (key[0], key[1], key[4], key[5]) != (scope, edge, "wall", 0):
                continue
            config = key[2:4]
            require(config not in groups, "Timescore sources contain overlapping wall configurations")
            groups[config] = group, fingerprint
            for pair in group["pairs"]:
                for role in ROLES:
                    directory = Path(pair[role]).resolve()
                    if directory not in runs:
                        loaded = timescore.read_run(directory, cohort)
                        run, = (item for item in loaded if item.fixed == 0)
                        receipts[directory] = timing_receipt(directory, run.summary)
                        runs[directory] = run
                    require(receipts[directory]["exit_sha256"] == pair.get(role + "_exit_sha256"),
                            "Natural timing launcher receipt differs from the frozen summary")
                    require(runs[directory].key == (*key[:5], pair["shard"], 0, pair["direction"], role),
                            "Timescore selected an output with a different timing configuration")
    require(groups, "No accepted natural wall timing pairs for the requested cohort and resolution")
    pairs, issues = timescore.paired_runs(runs.values())
    require(not issues, f"Selected timing runs do not reproduce the timescore pairing: {issues}")
    return groups, pairs, tuple(receipts.values()), sources_out, expected


def group_pairs(group, accepted, expected_slots):
    key = tuple(group[field] for field in FIELDS)
    found = {}
    for pair in group["pairs"]:
        slot = pair["shard"], pair["direction"]
        require(slot in expected_slots and slot not in found, "Invalid or duplicate timescore slot")
        shard, direction = slot
        selected = accepted[(*key[:5], shard, 0, direction)]
        require(selected.full.gpu == tuple(pair["gpu"]) and selected.gap_seconds == pair["gap_seconds"]
                and all(getattr(selected, role).directory == Path(pair[role]).resolve() for role in ROLES),
                "Accepted raw pair disagrees with the timescore receipt")
        found[slot] = selected
    schedules = sorted({timescore.timing_schedule(p.full.protocol) for p in found.values()})
    require(sorted(expected_slots - found.keys()) == [tuple(slot) for slot in group["missing"]]
            and digest(schedules) == digest(group["timing_schedules"])
            and group["complete"] == (found.keys() == expected_slots and len(schedules) == 1),
            "Timescore slot coverage or schedule disagrees with selected runs")
    return found


def reading_maps(pairs, threshold, cohort):
    result = {}
    for direction in DIRECTIONS:
        roles = {role: {} for role in ROLES}
        for (_, paired_direction), pair in pairs.items():
            if paired_direction != direction:
                continue
            for role, readings in roles.items():
                run = getattr(pair, role)
                for row in run.rows:
                    qid = row["id"]
                    require(qid not in readings, "Duplicate question in one timing direction")
                    stimulus = cohort.base_q[qid]
                    normalized = dict(row, source=row["image_id"], native_image=row["image_id"],
                                      question_id=qid, variant=stimulus.variant, repeat=stimulus.repeat,
                                      prompt_hash=row["prompt_sha256"], edge=run.protocol["edge"])
                    scoring.check_result(normalized, stimulus, stimulus.native_image,
                                         row["arm"], run.protocol["projection"], run.protocol["edge"])
                    readings[qid] = Reading.from_row(row, threshold)
        result[direction] = roles
    return result


def geometry(left, right):
    differences = {field for field in GEOMETRY if left[field] != right[field]}
    # Timing and quality use different names for the same selector trace.
    a, b = (row.get("route", row.get("trace", {})) for row in (left, right))
    differences.update(field for field in timescore.BANK_FIELDS if a.get(field) != b.get(field))
    return differences


def agreement(left, right, questions):
    ids = left.keys() & right.keys()
    counts, differences = Counter(), Counter()
    for qid in ids:
        a, b = left[qid], right[qid]
        q = questions[qid]
        fields = geometry(a.row, b.row)
        counts["geometry_mismatch"] += bool(fields)
        differences.update(fields)
        for field in OUTPUTS:
            counts[field + "_mismatch"] += a.row.get(field) != b.row.get(field)
        for rule in ("generated", "common") if q.kind == "binary" else ("generated",):
            x, y = getattr(a, rule), getattr(b, rule)
            counts[rule + "_label_mismatch"] += x != y
            counts[rule + "_correctness_mismatch"] += (x == q.truth) != (y == q.truth)
        counts["binary_questions"] += q.kind == "binary"
    return dict(questions=len(ids), left_only=len(left.keys() - ids), right_only=len(right.keys() - ids),
                geometry_fields=dict(differences), **counts)


def equivalent_resize(reports, edge, observed):
    if edge % 28 or not observed or not reports:
        return False
    return all(audit["questions"] and not any(count for key, count in audit.items()
                       if key in ("left_only", "right_only") or key.endswith("_mismatch"))
               for audit in reports)


def quality_slice(ids, questions, full, candidate, *, binary):
    result = {}
    for rule in ("generated", "common") if binary else ("generated",):
        delta = paired_transition(ids, questions,
                                  lambda q: getattr(full[q], rule) == questions[q].truth,
                                  lambda q: getattr(candidate[q], rule) == questions[q].truth)
        role_stats = {}
        for role, readings in zip(ROLES, (full, candidate), strict=True):
            correct = sum(getattr(readings[q], rule) == questions[q].truth for q in ids)
            stat = dict(correct=correct, accuracy=rate(correct, len(ids)),
                        invalid=sum(getattr(readings[q], rule) is None for q in ids))
            if binary:
                stat.update(binary_counts(ids, questions, readings, rule))
            role_stats[role] = stat
        result[rule] = dict(**role_stats, paired=delta)
    return result


def quality_summary(full, candidate, questions):
    by_kind_slice = {}
    both = sorted(full.keys() & candidate.keys())
    for kind, visibility in product(("all", "binary", "type", "location"), ("all", "normal", "visible")):
        ids = [q for q in both if (kind == "all" or questions[q].kind == kind)
               and (visibility == "all" or questions[q].visibility == visibility)]
        if ids:
            name = kind if visibility == "all" else f"{kind}-{visibility}"
            by_kind_slice[name] = quality_slice(ids, questions, full, candidate, binary=kind == "binary")
    return by_kind_slice


def latency_subset(group, pairs):
    """Use the timescore intervals after verifying every reported latency denominator and percentile."""
    out = {}
    balanced = ({s for s, d in pairs if d == "forward"} == {s for s, d in pairs if d == "reverse"}
                and len(group["timing_schedules"]) == 1)
    for direction, subsets in group["subsets"].items():
        if direction == "both" and not balanced:
            continue
        observations = [item for (_, lane), p in pairs.items() if direction in ("both", lane)
                        for item in p.observations]
        out[direction] = {}
        for kind, stats in subsets.items():
            sample = [(f, c) for f, c in observations if kind in ("all", f["kind"])]
            left = [f for f, _ in sample]
            require((stats["requests"], stats["unique_questions"], stats["objects"], stats["categories"])
                    == (len(left), len({r["id"] for r in left}), len({r["group"] for r in left}),
                        len({r["category"] for r in left})), "Timescore latency denominator differs")
            row = {field: stats[field] for field in ("requests", "unique_questions", "objects", "categories",
                                                      "e2e", "ttft")}
            for role, values in zip(ROLES, zip(*sample, strict=True), strict=True):
                observed = timescore.observed(values)
                visible = ("e2e", "ttft", "output_ids", "min_ids", "max_ids", "shapes",
                           "p95_tail_objects", "peak_allocated", "peak_reserved")
                require(all(observed[field] == stats[role][field] for field in visible),
                        "Timescore latency percentile or measured shape differs")
                row[role] = {field: observed[field] for field in visible}
            out[direction][kind] = row
    return out


def group_summary(config, group, fingerprint, accepted, edge, cohort, questions,
                  design_ids, slot_ids, answers, threshold):
    arm, projection = config
    selected = group_pairs(group, accepted, set(product(slot_ids, DIRECTIONS)))
    expected_ids = set().union(*slot_ids.values())
    seen = {lane: set().union(*(slot_ids[s] for s, d in selected if d == lane)) for lane in DIRECTIONS}
    coverage = dict(timing_complete=group["complete"], expected_questions=len(expected_ids),
                    expected_objects=len({questions[q].piece for q in expected_ids}),
                    observed_questions={lane: len(ids) for lane, ids in seen.items()},
                    missing_slots=group["missing"], timing_schedules=group["timing_schedules"])
    result = dict(candidate=arm, projection=projection, timescore_sha256=fingerprint, coverage=coverage)
    if arm in PREFIXES:
        return dict(result, status="timing-diagnostic")
    result["latency"] = latency_subset(group, selected)
    if "provisional_latency_checks" in group:
        require(group["complete"] and "both" in result["latency"], "Latency checks require complete timing")
        result["provisional_latency_checks"] = group["provisional_latency_checks"]
    observed = reading_maps(selected, threshold, cohort)
    directions = {lane: roles for lane, roles in observed.items() if seen[lane]}
    forward_reverse = {role: agreement(observed["forward"][role], observed["reverse"][role], questions)
                       for role in ROLES}
    resize = {}
    quality_arm = arm
    if arm == "resize-1":
        resize = {lane: agreement(roles["full"], roles["candidate"], questions)
                  for lane, roles in directions.items()}
        quality_arm = "full" if equivalent_resize(resize.values(), edge, seen["forward"] & seen["reverse"]) else None
    source = {
        role: {qid: Reading.from_row(answers[key], threshold) for qid in design_ids
               if (key := (qid, "original", edge, "full" if role == "full" else quality_arm, projection)) in answers}
        for role in ROLES
    }
    audit, matched_sources, timed_quality = {}, {}, {}
    for lane, roles in directions.items():
        for role, readings in roles.items():
            require(readings.keys() == seen[lane], "Timed reading set differs from its frozen shard")
            available = {q: source[role][q] for q in readings.keys() & source[role].keys()}
            audit.setdefault(lane, {})[role] = agreement(readings, available, questions)
            matched_sources.setdefault(lane, {})[role] = {
                q for q, reading in available.items() if not geometry(reading.row, readings[q].row)}
        timed_quality[lane] = quality_summary(roles["full"], roles["candidate"], questions)

    comparable = set.intersection(*(ids for roles in matched_sources.values() for ids in roles.values()))
    independently_scored = quality_summary(
        {q: source["full"][q] for q in comparable}, {q: source["candidate"][q] for q in comparable}, questions)
    coverage.update(quality_source_questions={role: len(rows) for role, rows in source.items()},
                    quality_source_objects={role: len({questions[q].piece for q in rows})
                                            for role, rows in source.items()},
                    quality_source_expected=len(design_ids),
                    quality_source_expected_objects=len({questions[q].piece for q in design_ids}),
                    quality_matched_questions=len(comparable))
    if not group["complete"]:
        status = "partial-timing"
    elif comparable != expected_ids:
        status = "partial-quality"
    elif any(rows.keys() != design_ids for rows in source.values()):
        status = "partial-quality-source"
    else:
        status = "paired-coverage-complete"
    return dict(result, status=status, quality_run_arm=quality_arm, forward_reverse=forward_reverse,
                timing_vs_quality=audit, resize_one_vs_paired_full=resize,
                timed_quality=timed_quality, quality_run_same_questions=independently_scored)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timescore", action="append", nargs=2, metavar=("SUMMARY", "SHA256"), required=True)
    parser.add_argument("--run-list", type=Path, action="append", required=True)
    parser.add_argument("--quality-provenance", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--scope", choices=("main", "quick"), default="main")
    parser.add_argument("--edge", type=int, choices=(672, 1024), default=672)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        require(__debug__, "Frozen cohort validation requires Python assertions")
        require(not args.output.exists(), "Use a new output path")
        require(args.scope == "quick" or args.edge == 672, "Main timings use a 672 pixel edge")
        cohort = Cohort()
        questions, _, scopes = roster(cohort)
        answers, quality = load_quality(args.run_list, args.quality_provenance, args.calibration, cohort)
        sources = [(Path(path), fp) for path, fp in args.timescore]
        groups, pairs, receipts, timing, expected = load_timing(sources, cohort, args.scope, args.edge)
        shards = range(SHARDS) if args.scope == "main" else range(1)
        expected_slots = set(product(shards, DIRECTIONS))
        slot_ids = {shard: {q.question_id for q in requests(cohort, args.scope, shard, "forward")[0]}
                    for shard in shards}
        design_ids = scopes["design" if args.scope == "main" else "quick"]
        locked = set().union(*slot_ids.values())
        require(locked <= design_ids and sum(map(len, slot_ids.values())) == len(locked),
                "Timed questions must be a disjoint shard partition nested in the quality cohort")
        rows = []
        for config in sorted(expected | groups.keys()):
            if config not in groups:
                rows.append(dict(candidate=config[0], projection=config[1], status="missing-timing",
                                 coverage=dict(timing_complete=False, expected_questions=len(locked),
                                               missing_slots=sorted(expected_slots))))
                continue
            group, fingerprint = groups[config]
            rows.append(group_summary(config, group, fingerprint, pairs, args.edge, cohort,
                                      questions, design_ids, slot_ids, answers, quality["threshold"]))
        put(args.output, dict(schema=SCHEMA, source_type="local-measurement", scope=args.scope,
                              edge=args.edge, analysis_sha256=sha(Path(__file__)), cohort_sha256=cohort.sha,
                              formal_efficiency="undetermined", timing_sources=timing,
                              timing_run_receipts=sorted(receipts, key=lambda row: row["run_id"]),
                              quality_source=quality, rows=rows))
    except (AssertionError, EOFError, KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"Timed quality failed: {exc or type(exc).__name__}\n")


if __name__ == "__main__":
    main()
