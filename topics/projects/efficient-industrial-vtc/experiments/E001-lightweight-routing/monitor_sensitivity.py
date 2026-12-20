"""Describe object-level sensitivity to launcher NVML readings in accepted E001 request windows."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ivt.spec import RUNS, put, sha, stable
from ivt.timing import REJECT
from real_eval.stimuli import Cohort, DESIGN_SHA
from real_eval.time_export import PREFIXES, RESIZES, SCHEMA, TARGETS, fingerprint
from real_eval.timescore import (
    BOOTSTRAPS, DIRECTIONS, SHARDS, latency_checks, paired_runs, paired_stats, read_run, summarize,
)

ROLES = ("full", "candidate")
PARTITIONS = ("both", *DIRECTIONS)
ENDPOINT = ("main", 672, "last", "wall", 0)
ENDPOINT_FIELDS = ("scope", "edge", "projection", "suite", "fixed")
CSV_FIELDS = ("unix", "temp", "sm", "bytes", "power_mw", "reasons", "other")
BITS = tuple(bit for bit in (1 << n for n in range(REJECT.bit_length())) if bit & REJECT)
CHECKS = ("p50_at_least_10pct", "speedup_ci_above_one", "p95_ci_within_5pct")
COUNTS = ("requests", "unique_questions", "objects", "categories")


def selected_groups(path, pin, include_controls):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != fingerprint(pin):
        raise ValueError("timescore summary SHA-256 differs from the supplied receipt")
    source = json.loads(raw)
    if (source["schema"], source["design_sha256"], source["provenance"]) != (
            SCHEMA, DESIGN_SHA, "local-measurement"):
        raise ValueError("wrong timescore schema, development design or provenance")
    if source["issues"]:
        raise ValueError("expected an issue-free accepted timing summary")
    groups = {}
    for group in source["pair_groups"]:
        if tuple(group[field] for field in ENDPOINT_FIELDS) != ENDPOINT:
            continue
        arm = group["candidate"]
        if arm not in TARGETS and not (include_controls and arm in (*RESIZES, *PREFIXES)):
            continue
        if arm in groups or group["complete"] is not True or group["missing"]:
            raise ValueError(f"duplicate or incomplete accepted comparison: {arm}")
        groups[arm] = group
    if not set(TARGETS) <= groups.keys():
        raise ValueError("missing accepted target comparison")
    return groups


def scheduled_jobs(groups, root):
    seen = set()
    slots = set(product(range(SHARDS), DIRECTIONS))
    for arm, group in sorted(groups.items()):
        actual = [(pair["shard"], pair["direction"]) for pair in group["pairs"]]
        if len(actual) != len(slots) or set(actual) != slots:
            raise ValueError(f"wrong accepted shard/direction coverage: {arm}")
        for pair in group["pairs"]:
            for role in ROLES:
                path = Path(pair[role])
                if path.name != "output" or path.parent.parent != root or path.resolve() != path:
                    raise ValueError(f"noncanonical E001 launcher output: {path}")
                if path in seen:
                    raise ValueError(f"reused accepted launcher: {path}")
                seen.add(path)
                yield arm, pair, role, path


def parse_monitor(raw):
    reader = csv.reader(raw.decode("ascii").splitlines())
    if tuple(next(reader, ())) != CSV_FIELDS:
        raise ValueError("unexpected launcher monitor columns")
    samples = []
    for line in reader:
        if len(line) != len(CSV_FIELDS):
            raise ValueError("unexpected launcher monitor row width")
        stamp, *values = line
        stamp = float(stamp)
        values = tuple(map(int, values))
        if (min(values) < 0 or values[-1] != 0
                or not math.isfinite(stamp) or stamp <= (samples[-1]["unix"] if samples else 0)):
            raise ValueError("invalid, conflicting or nonmonotonic launcher monitor row")
        samples.append(dict(zip(CSV_FIELDS, (stamp, *values), strict=True)))
    if not samples:
        raise ValueError("empty launcher monitor")
    return samples


def read_monitor(job, exit_pin):
    exit_file, monitor_file = (job / name for name in ("exit.json", "monitor.csv"))
    if exit_file.is_symlink() or monitor_file.is_symlink():
        raise ValueError(f"launcher exit or monitor is a symlink: {job}")
    raw_exit = exit_file.read_bytes()
    if sha256(raw_exit).hexdigest() != fingerprint(exit_pin):
        raise ValueError(f"launcher exit differs from frozen accepted summary: {job}")
    closed = json.loads(raw_exit)
    if closed["run_id"] != job.name or closed["rc"] != 0 or closed["conflict"] is not False:
        raise ValueError(f"not a successful exclusive launcher exit: {job}")
    raw = monitor_file.read_bytes()
    digest = sha256(raw).hexdigest()
    if closed["files"].get("monitor.csv") != [len(raw), digest]:
        raise ValueError(f"monitor.csv bytes differ from the launcher exit: {job}")
    samples = parse_monitor(raw)
    start, end = closed["end"] - closed["seconds"], closed["end"]
    if not start <= samples[0]["unix"] <= samples[-1]["unix"] <= end:
        raise ValueError(f"monitor timestamps outside the launcher lifetime: {job}")
    receipt = dict(run=job.name, exit_sha256=exit_pin, monitor_sha256=digest,
                   monitor_bytes=len(raw), monitor_rows=len(samples))
    return samples, receipt


def mask_counts(masks):
    exact = Counter(masks)
    return dict(exact=dict(exact), by_bit={bit: sum(n for mask, n in exact.items() if mask & bit) for bit in BITS})


def scan(run, samples):
    stamps = [sample["unix"] for sample in samples]
    masks = [sample["reasons"] & REJECT for sample in samples]
    events = []
    in_window, covered = 0, 0
    last = run.summary["started"]
    for row in run.rows:
        before, after = (row[stage]["utc"] for stage in ("before", "after"))
        if not last < before < after <= run.summary["finished"]:
            raise ValueError(f"invalid or overlapping request UTC windows: {run.directory}/{row['id']}")
        last = after
        lo, hi = bisect_left(stamps, before), bisect_right(stamps, after)
        in_window += hi - lo
        covered += lo < hi
        hits = [dict(samples[i], masked=masks[i]) for i in range(lo, hi) if masks[i]]
        if hits:
            events.append(dict(category=row["category"], object=row["group"], question=row["id"],
                               kind=row["kind"], before_utc=before, after_utc=after, readings=hits))
    hits = [reading["masked"] for event in events for reading in event["readings"]]
    return dict(requests=len(run.rows), covered_requests=covered, uncovered_requests=len(run.rows) - covered,
                monitor_rows_in_windows=in_window, hit_requests=len(events), hit_readings=len(hits),
                all_process_masks=mask_counts(masks), hit_masks=mask_counts(hits), events=events)


def by_task(rows):
    tasks = defaultdict(list)
    for pair in rows:
        tasks[pair[0]["kind"]].append(pair)
    return dict(tasks, all=rows)


def endpoint_stats(stats):
    if stats is None:
        return None
    e2e = stats["e2e"]
    checks = latency_checks(e2e)
    states = [checks[key] for key in CHECKS]
    return dict(**{key: stats[key] for key in COUNTS}, full_ms=stats["full"]["e2e"],
                candidate_ms=stats["candidate"]["e2e"], e2e=e2e, checks=checks,
                all_three=None if None in states else all(states))


def retained_subset(original, before, masked):
    kept = [pair for pair in original if (pair[0]["category"], pair[0]["group"]) not in masked]
    removed = {r["category"] for r, _ in original} - {r["category"] for r, _ in kept}
    after = None
    if kept:
        after = before if len(kept) == len(original) else endpoint_stats(paired_stats(kept))
    status = "no-retained-objects"
    delta = changes = None
    if after:
        status = "bootstrap-interval-undetermined" if after["all_three"] is None else "estimable"
        delta = {key: after["e2e"][key] - before["e2e"][key]
                 for key in ("p50_ratio", "p95_ratio", "p50_diff_ms", "p95_diff_ms")}
        changes = {key: [before["checks"][key], after["checks"][key]]
                   for key in CHECKS if before["checks"][key] != after["checks"][key]}
    return dict(status=status, lost_categories=sorted(removed), accepted=before, retained=after,
                removed={key: before[key] - (after[key] if after else 0) for key in COUNTS},
                delta=delta, changed_checks=changes)


def compare(group, paired, audits):
    masked = {(event["category"], event["object"]) for audit in audits for event in audit["events"]}
    rows = {part: [row for pair in paired if part in ("both", pair.full.protocol["direction"])
                   for row in pair.observations] for part in PARTITIONS}
    cells = {part: {task: retained_subset(cases, endpoint_stats(group["subsets"][part][task]), masked)
                    for task, cases in by_task(rows[part]).items()} for part in PARTITIONS}
    retained_by_category = defaultdict(set)
    for left, _ in rows["both"]:
        key = left["category"], left["group"]
        category = retained_by_category[key[0]]
        if key not in masked:
            category.add(key[1])
    hits = {direction: {role: dict(requests=0, readings=0) for role in ROLES} for direction in DIRECTIONS}
    for audit in audits:
        count = hits[audit["direction"]][audit["role"]]
        count["requests"] += audit["hit_requests"]
        count["readings"] += audit["hit_readings"]
    return dict(candidate=group["candidate"], primary_target=group["candidate"] in TARGETS,
                masked_objects=sorted(masked), retained_objects_by_category={
                    key: len(objects) for key, objects in retained_by_category.items()},
                hit_counts=hits, subsets=cells, launchers=audits)


def analyze(path, pin, *, include_controls=False):
    groups = selected_groups(path, pin, include_controls)
    jobs = list(scheduled_jobs(groups, (RUNS / "E001" / "real-jobs").resolve()))
    cohort, accepted, audits = Cohort(), [], defaultdict(list)
    for arm, pair, role, output in jobs:
        exit_pin = pair[f"{role}_exit_sha256"]
        samples, receipt = read_monitor(output.parent, exit_pin)
        stages = read_run(output, cohort)
        natural, = (run for run in stages if run.fixed == 0)
        if (natural.key != ("main", 672, arm, "last", "wall", pair["shard"], 0, pair["direction"], role)
                or list(natural.gpu) != pair["gpu"]
                or any(stage.exit_sha256 != exit_pin or not stage.clean for stage in stages)):
            raise ValueError(f"raw timing is not the frozen accepted natural launcher: {output}")
        accepted.append(natural)
        audits[arm].append(dict(receipt, shard=pair["shard"], direction=pair["direction"], role=role,
                                **scan(natural, samples)))
    pairs, issues = paired_runs(accepted)
    if issues or json.loads(stable(summarize(pairs))) != [groups[key] for key in sorted(groups)]:
        raise ValueError(f"accepted timing reaggregation differs from the frozen summary: {issues}")
    if sha(path) != pin:
        raise ValueError("timescore summary changed during analysis")
    results = [compare(groups[key], [pair for pair in pairs.values() if pair.full.key[2] == key], audits[key])
               for key in sorted(groups)]
    masks = [reading["masked"] for audits_by_arm in audits.values() for audit in audits_by_arm
             for event in audit["events"] for reading in event["readings"]]
    return dict(schema="realiad-e001-monitor-sensitivity-v1", provenance="local-measurement",
                descriptive_only=True, summary=str(path), summary_sha256=pin, design_sha256=cohort.sha,
                algorithm_sha256=sha(Path(__file__)), endpoint=dict(zip(ENDPOINT_FIELDS, ENDPOINT, strict=True)),
                bootstraps=BOOTSTRAPS, reject_mask=REJECT, launcher_count=len(jobs),
                window="inclusive before.utc to after.utc, using logged monitor.csv unix",
                timed_execution_utc_alignment="unavailable", hit_masks=mask_counts(masks), comparisons=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True, help="new JSON file for analysis and receipts")
    parser.add_argument("--include-controls", action="store_true", help="also analyze frozen resize/prefix controls")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new file")
    report = analyze(args.summary.resolve(), args.sha256, include_controls=args.include_controls)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        file = Path(staging) / "report.json"
        put(file, report)
        os.link(file, args.output)


if __name__ == "__main__":
    main()
