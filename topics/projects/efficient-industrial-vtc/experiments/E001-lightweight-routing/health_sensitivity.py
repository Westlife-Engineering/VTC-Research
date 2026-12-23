"""Compare retained timing with the first complete same-device attempt for diagnosis."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import chain, product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from ivt.spec import sha
from ivt.timing import REJECT
from real_eval.registry import WAVE_FIELDS, load_wave, timing_arm
from real_eval.stimuli import Cohort
from real_eval.time_export import LENGTHS, PROJECTIONS, SCHEMA
from real_eval.time_inputs import expected, replaced
from real_eval.timescore import (
    check_directions, latency_checks, make_pair, percentiles, read_run, same_inputs, timing_schedule,
)
from real_eval.timewave import DATA_ERRORS, DIRECTIONS, read_plan

KEYS = WAVE_FIELDS[:-1]
METRICS = ("e2e", "ttft")
PARTITIONS = ("both", *DIRECTIONS)
POINT = .90


def source_summary(path, pin, cohort):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("timescore summary SHA-256 differs from the supplied receipt")
    data = json.loads(raw)
    if (data["schema"], data["design_sha256"], data["provenance"]) != (SCHEMA, cohort.sha, "local-measurement"):
        raise ValueError("timescore summary schema, cohort or provenance differs")
    groups = {}
    for group in data["pair_groups"]:
        key = tuple(group[k] for k in ("scope", "edge", "candidate", "projection", "suite", "fixed"))
        if key in groups:
            raise ValueError(f"duplicate timescore group {key}")
        groups[key] = group
    return groups, data["issues"]


def closed_wave(path, quick, projections):
    scope = "quick" if quick else "main"
    initial = read_plan(path)
    root = Path(initial["run_root"])
    if (path / "continued.json").exists():
        raise ValueError("supply the final continuation leaf")
    if any((u["scope"], u["suite"]) != (scope, "wall") for u in initial["units"]):
        raise ValueError("a single wall timing leaf is required")
    wave = load_wave(path, root, {})
    if wave.plan != initial:
        raise ValueError("timing plan changed during readback")
    keys = [tuple(u[k] for k in KEYS) for u in wave.plan["units"]]
    needed = expected("quick" if quick else "wall")
    if len(set(keys)) != len(keys) or not keys or (not quick and set(keys) != needed) or not set(keys) <= needed:
        raise ValueError("timing leaf coverage disagrees with the frozen wall panel")
    states = []
    for state in wave.states.values():
        unit = state["unit"]
        if (unit["lengths"] != list(LENGTHS) or
                unit.get("setup_full_requests", 0) != (0 if quick and unit["edge"] == 672 else 8)):
            raise ValueError(f"changed timing setup for {unit['id']}")
        if state["status"] != "complete" and not (quick and replaced(unit, state)):
            raise ValueError(f"incomplete timing leaf at {unit['id']}")
        if unit["projection"] in projections:
            states.append(state)
    if not states:
        raise ValueError("the leaf has no selected projection units")
    return root, wave, states


def history(wave, state):
    """Assign each inherited attempt to the wave that launched it."""
    unit = state["unit"]["id"]
    spans = []
    while wave:
        attempts = wave.states[unit]["attempts"]
        start = len(wave.parent.states[unit]["attempts"]) if wave.parent else 0
        spans.append((wave, attempts[start:]))
        wave = wave.parent
    for owner, attempts in reversed(spans):
        for attempt in attempts:
            yield owner, attempt


def health(run, job):
    name = f"health-{run.fixed}.json"
    raw = (run.directory / name).read_bytes()
    if job.files["output/" + name] != [len(raw), sha256(raw).hexdigest()]:
        raise ValueError("health file differs from the launcher receipt")
    record = json.loads(raw)
    warm = len(run.protocol["warm"])
    span = warm + len(run.rows)
    offset = run.protocol["lengths"].index(run.fixed) * span
    flags = {stage: Counter() for stage in ("warm", "timed")}
    counts = Counter()
    for row, mask in record["warnings"]:
        stage = "warm" if row - offset < warm else "timed"
        counts[stage] += 1
        for bit in (1 << i for i in range(REJECT.bit_length())):
            if mask & bit:
                flags[stage][str(bit)] += 1
    return dict(clean=run.clean, warning_rows={stage: counts[stage] for stage in flags},
                flag_rows_by_bit={stage: dict(bits) for stage, bits in flags.items()},
                counter_delta=record["delta"])


def read_attempts(root, wave, states, cohort):
    records, jobs, run_ids = {}, [], set()
    for state in states:
        unit_id = state["unit"]["id"]
        records[unit_id] = entries = []
        for owner, attempt in history(wave, state):
            record = dict(number=attempt["number"], direction=attempt["direction"], status=attempt["status"],
                          wave=str(owner.path), unit_state_sha256=owner.proofs[unit_id],
                          ledger_error=attempt.get("error"), arms=[])
            runs = {}
            for arm in attempt["arms"]:
                item = dict(role=arm["role"], tag=arm["tag"], run_id=arm.get("run_id"), log=arm["log"])
                record["arms"].append(item)
                try:
                    receipt, job = timing_arm(root, owner, state, attempt, arm, None, None)
                    status = receipt["runner_status"]
                    item.update(run_id=receipt["run_id"], launcher_status="complete" if status == "passed" else status,
                                receipt_reason=receipt["reason"], log_sha256=receipt["launcher_log_sha256"])
                    if job:
                        item.update(path=str(job.folder / "output"), exit_sha256=receipt["exit_sha256"],
                                    device=receipt["gpu_uuid"])
                    if not job or status != "passed":
                        continue
                    if arm.get("returncode") not in (None, 0):
                        raise ValueError("launcher wrapper returned nonzero")
                    arm_runs = read_run(job.folder / "output", cohort)
                    if arm_runs[0].exit_sha256 != receipt["exit_sha256"]:
                        raise ValueError("launcher exit changed during raw timing readback")
                    item["health"] = {run.fixed: health(run, job) for run in arm_runs}
                    runs[arm["role"]] = {run.fixed: run for run in arm_runs}
                    jobs.append(arm_runs[0])
                except DATA_ERRORS as exc:
                    if attempt["status"] == "accepted":
                        raise
                    item["readback_error"] = f"{type(exc).__name__}: {exc}"
            for item in record["arms"]:
                run_id = item["run_id"]
                if run_id and run_id in run_ids:
                    raise ValueError(f"reused launcher Run ID {run_id}")
                if run_id:
                    run_ids.add(run_id)
            entries.append((record, runs))
    return records, jobs


def attempt_pairs(record, runs, jobs, accepted):
    bad = sorted({fixed for arm in record["arms"] for fixed, item in arm.get("health", {}).items()
                  if not item["clean"]})
    record["observed_unhealthy_lengths"] = bad
    if runs.keys() != {"full", "candidate"}:
        record["classification"] = "failed-or-incomplete"
        return {}
    try:
        pairs = {fixed: make_pair(runs["full"][fixed], runs["candidate"][fixed], jobs) for fixed in LENGTHS}
    except DATA_ERRORS as exc:
        record.update(classification="non-health-pair-defect", pair_error=f"{type(exc).__name__}: {exc}")
        return {}
    natural = [arm["health"][0] for arm in record["arms"]]
    record["natural_health"] = (
        "timed-request-flagged" if any(h["warning_rows"]["timed"] for h in natural)
        else "warmup-flag-or-counter" if 0 in bad
        else "rejected-by-other-length" if bad
        else "clean"
    )
    if record["status"] == "accepted":
        paths = [arm["path"] for arm in record["arms"]]
        device = list(pairs[0].full.gpu)
        if bad or not accepted or (record["number"], paths, device) != (
                accepted["attempt"], accepted["paths"], accepted["device"]):
            raise ValueError("accepted attempt disagrees with the verified launcher paths, device or health")
        record["classification"] = "accepted"
    elif (record["status"] == "failed" and bad and
          "a pair contains an unhealthy arm" in (record["ledger_error"] or "")):
        record["classification"] = "health-rejected"
    else:
        record["classification"] = "non-health-pair-defect"
        return {}
    return pairs


def select_attempts(entries, jobs, state):
    first, accepted = {}, {}
    counts = Counter()
    affected = Counter()
    natural = Counter()
    records = []
    for record, runs in entries:
        direction = record["direction"]
        pairs = attempt_pairs(record, runs, jobs, state["accepted"].get(direction))
        category = record["classification"]
        counts[category] += 1
        if category == "health-rejected":
            affected.update(record["observed_unhealthy_lengths"])
            natural[record["natural_health"]] += 1
        if pairs:
            first.setdefault(direction, (record, pairs))
        if record["status"] == "accepted":
            if category != "accepted":
                raise ValueError(f"accepted attempt fails current readback at {state['unit']['id']}")
            accepted[direction] = (record, pairs)
        records.append(record)
    return first, accepted, dict(attempt_counts=dict(counts), health_rejected_by_length=dict(affected),
                                 natural_health_of_rejected=dict(natural), attempts=records)


def point_stats(pairs):
    observations = list(chain.from_iterable(pair.observations for pair in pairs))
    full, candidate = zip(*observations, strict=True)
    fields = ("id", "group", "category", "direction")
    if any(any(f[k] != c[k] for k in fields) for f, c in observations):
        raise ValueError("timing observations disagree on request identity")
    return stats_for(full, candidate)


def stats_for(full, candidate):
    result = dict(requests=len(full), unique_questions=len({r["id"] for r in full}),
                  objects=len({(r["category"], r["group"]) for r in full}),
                  categories=len({r["category"] for r in full}))
    for metric in METRICS:
        a, b = (percentiles([r[metric] for r in rows]) for rows in (full, candidate))
        result[metric] = dict(full=a, candidate=b, p50_ratio=b["p50"] / a["p50"], p95_ratio=b["p95"] / a["p95"])
    result["output_ids"] = {role: percentiles([r["nt"] for r in rows])
                            for role, rows in (("full", full), ("candidate", candidate))}
    return result


def verify_accepted(group, pairs):
    schedules = {timing_schedule(pair.full.protocol) for pair in pairs.values()}
    serialized = [[list(workload) for workload in schedule] for schedule in sorted(schedules)]
    if len(schedules) != 1 or (group["complete"], group["missing"], group["timing_schedules"]) != (
            True, [], serialized):
        raise ValueError("accepted timing coverage or schedule differs from timescore")
    receipts = []
    for (shard, direction), pair in sorted(pairs.items()):
        receipts.append(dict(shard=shard, direction=direction, gpu=list(pair.full.gpu),
                             full=str(pair.full.directory), candidate=str(pair.candidate.directory),
                             gap_seconds=pair.gap_seconds, full_exit_sha256=pair.full.exit_sha256,
                             candidate_exit_sha256=pair.candidate.exit_sha256))
    if group["pairs"] != receipts or set(group["subsets"]) != set(PARTITIONS):
        raise ValueError("accepted paths, devices, exit receipts or directions differ from timescore")
    aggregate = {}
    for part in PARTITIONS:
        observations = list(chain.from_iterable(
            p.observations for (_, d), p in pairs.items() if part in ("both", d)))
        by_task = defaultdict(list)
        for f, c in observations:
            by_task[f["kind"]].append((f, c))
        by_task["all"] = observations
        if by_task.keys() != group["subsets"][part].keys():
            raise ValueError("accepted task coverage differs from timescore")
        for task, rows in by_task.items():
            source = group["subsets"][part][task]
            full, candidate = zip(*rows, strict=True)
            point = stats_for(full, candidate)
            expected_point = {k: source[k] for k in ("requests", "unique_questions", "objects", "categories")}
            expected_point["output_ids"] = {role: source[role]["output_ids"] for role in ("full", "candidate")}
            for metric in METRICS:
                expected_point[metric] = dict(full=source["full"][metric], candidate=source["candidate"][metric],
                                              **{n: source[metric][n] for n in ("p50_ratio", "p95_ratio")})
            if point != expected_point:
                raise ValueError(f"accepted point statistics differ from timescore at {part}/{task}")
            if task == "all":
                aggregate[part] = point
    if (group["scope"], group["suite"], group["projection"], group["fixed"]) == ("main", "wall", "last", 0):
        if group["provisional_latency_checks"] != latency_checks(group["subsets"]["both"]["all"]["e2e"]):
            raise ValueError("accepted provisional threshold differs from timescore")
    return aggregate


def compatible_diagnostic(first, accepted):
    for left, right in ((first.full, accepted.full), (first.candidate, accepted.candidate)):
        runtime = ("affinity", "torch", "device_name", "driver", "driver_version")
        if (left.gpu != right.gpu or any(left.summary.get(k) != right.summary.get(k) for k in runtime)
                or timing_schedule(left.protocol) != timing_schedule(right.protocol)
                or len(left.rows) != len(right.rows)
                or not all(same_inputs(a, b) for a, b in zip(left.rows, right.rows, strict=True))):
            return False
    return True


def point_comparison(first, accepted):
    if not first or not accepted:
        return None
    a, b = (row["e2e"]["p50_ratio"] for row in (first, accepted))
    return dict(diagnostic_side_of_0_90="at-or-below" if a <= POINT else "above",
                accepted_p50_at_least_10pct=b <= POINT, crossed_10pct_point=(a <= POINT) != (b <= POINT))


def analyze(path, summary, pin, *, quick=False, projections=("last",)):
    path, summary = path.resolve(), summary.resolve()
    if summary.is_dir():
        summary = summary / "summary.json"
    root, wave, states = closed_wave(path, quick, projections)
    chain_anchors, waves = {}, []
    current = wave
    while current:
        plan_file = current.path / "plan.json"
        chain_anchors[plan_file] = sha(plan_file)
        waves.append(dict(path=str(current.path), sha256=chain_anchors[plan_file]))
        chain_anchors.update({current.path / "units" / f"{key}.json": current.proofs.get(key)
                              for key in current.states})
        current = current.parent
    cohort = Cohort()
    groups, issues = source_summary(summary, pin, cohort)
    entries, jobs = read_attempts(root, wave, states, cohort)
    units, by_group = [], defaultdict(dict)
    for state in states:
        unit = state["unit"]
        group = tuple(unit[k] for k in ("scope", "edge", "candidate", "projection", "suite"))
        first, accepted, audit = select_attempts(entries[unit["id"]], jobs, state)
        by_group[group][unit["shard"]] = (first, accepted)
        selections = {}
        for direction in DIRECTIONS:
            early, kept = first.get(direction), accepted.get(direction)
            selections[direction] = dict(
                first_complete_attempt=early[0]["number"] if early else None,
                first_complete_diagnostic_only=True,
                accepted_attempt=kept[0]["number"] if kept else None,
                lengths=[])
            for fixed in LENGTHS:
                first_pair, accepted_pair = (choice[1][fixed] if choice else None for choice in (early, kept))
                a, b = (point_stats([p]) if p else None for p in (first_pair, accepted_pair))
                comparable = bool(first_pair and accepted_pair and compatible_diagnostic(first_pair, accepted_pair))
                selections[direction]["lengths"].append(dict(
                    fixed=fixed, first_complete_diagnostic=a, accepted=b, comparable=comparable,
                    point_comparison=point_comparison(a, b) if comparable else None))
        units.append(dict(unit=unit, state=state["status"], state_sha256=wave.proofs[unit["id"]],
                          directions=selections, **audit))

    aggregates = []
    for group, shards in sorted(by_group.items()):
        identity = dict(zip(("scope", "edge", "candidate", "projection", "suite"), group, strict=True))
        slots = set(product(shards, DIRECTIONS))
        for fixed in LENGTHS:
            first, accepted = ({(shard, direction): entry[fixed]
                                for shard, options in shards.items()
                                for direction, (_, entry) in options[version].items()}
                               for version in (0, 1))
            for shard in shards:
                if all((shard, d) in accepted for d in DIRECTIONS):
                    check_directions(*(accepted[shard, d] for d in DIRECTIONS))
            source_key = (*group, fixed)
            a, b, defects = {}, {}, []
            if accepted:
                if accepted.keys() != slots:
                    raise ValueError(f"incomplete accepted directions at {source_key}")
                b = verify_accepted(groups[source_key], accepted)
            elif not quick:
                raise ValueError(f"missing accepted pair at {source_key}")
            if not accepted:
                defects.append("no accepted same-leaf directions")
            if first.keys() != slots:
                defects.append("missing first complete directions")
            elif accepted and any(not compatible_diagnostic(first[key], accepted[key]) for key in slots):
                defects.append("first diagnostic differs in runtime, device, schedule or input")
            else:
                try:
                    for shard in shards:
                        check_directions(*(first[shard, d] for d in DIRECTIONS))
                except DATA_ERRORS as exc:
                    defects.append(f"first diagnostic directions differ: {exc}")
                else:
                    a = {part: point_stats([p for (_, d), p in first.items() if part in ("both", d)])
                         for part in PARTITIONS}
            aggregates.append(dict(**identity, fixed=fixed, first_complete_diagnostic=a, accepted=b,
                                   point_comparison={part: point_comparison(a.get(part), b.get(part))
                                                     for part in PARTITIONS}, defects=defects))
    for file, digest in chain_anchors.items():
        if (sha(file) if file.exists() else None) != digest:
            raise ValueError(f"timing leaf or ancestry changed during analysis: {file}")
    if sha(summary) != pin:
        raise ValueError("timescore summary changed during analysis")
    counts = Counter()
    affected = Counter()
    natural = Counter()
    for unit in units:
        counts.update(unit["attempt_counts"])
        affected.update(unit["health_rejected_by_length"])
        natural.update(unit["natural_health_of_rejected"])
    return dict(schema="realiad-e001-health-sensitivity-v1", diagnostic_only=True, leaf=str(path),
                leaf_sha256=chain_anchors[path / "plan.json"], design_sha256=cohort.sha,
                analyzer_sha256=sha(Path(__file__)), waves=waves,
                source=dict(path=str(summary), sha256=pin, issues=issues),
                attempt_counts=dict(counts), health_rejected_by_length=dict(affected),
                natural_health_of_rejected=dict(natural), units=units, aggregates=aggregates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("leaf", type=Path)
    parser.add_argument("summary", type=Path, help="timescore summary.json or its directory")
    parser.add_argument("summary_sha256")
    parser.add_argument("--output", type=Path, required=True, help="new JSON file")
    parser.add_argument("--projections", choices=PROJECTIONS, nargs="+", default=["last"])
    parser.add_argument("--quick", action="store_true", help="validate a closed Quick leaf instead of main")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.leaf.resolve()) or args.output.exists():
        parser.error("use a new output file outside the timing leaf")
    report = analyze(args.leaf, args.summary, args.summary_sha256, quick=args.quick, projections=args.projections)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as stream:
        scratch = Path(stream.name)
        try:
            json.dump(report, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
            stream.close()
            args.output.hardlink_to(scratch)
        finally:
            scratch.unlink()


if __name__ == "__main__":
    main()
