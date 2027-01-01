"""Render the offline GPU41 timeline from sealed E003 cost report tables."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
from hashlib import sha256
from io import StringIO
import json
from math import fsum, isclose, isfinite
import os
from pathlib import Path
import re
from statistics import median
from tempfile import NamedTemporaryFile
from urllib.parse import quote


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUTPUTS = {
    "fits.csv", "forecast.csv", "handoffs.csv", "mask-training.csv",
    "steps.csv", "summary.json", "tasks.csv",
}
PHASES = (
    "occupied_before_handoff_s", "release_to_worker_s", "worker_process_s",
    "exit_to_verified_s", "verified_to_return_s",
)
CLOCKS = (
    "features_route_s", "adapter_pack_s", "forward_ce_s", "backward_s",
    "evidence_s", "optimizer_and_step_overhead_s", "checkpoint_and_loop_overhead_s",
)
MEASUREMENTS = (
    "worker_s", "model_load_s", "reported_peak_gib", "reported_reserved_gib",
    "cache_s", "cache_images", "bank_s", "bank_images", "request_s",
    "feature_reads_s", "eval_s", "questions", "warmup_requests", "timed_requests",
    "timed_loop_s", "eval_arms",
)
RUN_ID = r"[0-9]{8}T[0-9]{6}Z-gpu41-[a-f0-9]{32}"
SHA256 = r"[a-f0-9]{64}"


def csv_rows(data, name):
    reader = csv.DictReader(StringIO(data[name].decode("utf-8"), newline=""))
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)):
        raise ValueError(f"{name}: duplicate columns")
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"{name}: malformed CSV at line {reader.line_num}")
        yield row


def number(value):
    result = float(value)
    if not isfinite(result) or result < 0:
        raise ValueError(f"invalid nonnegative measurement: {value!r}")
    return result


def close(actual, expected, label):
    if not isclose(actual, number(expected), rel_tol=0, abs_tol=1e-4):
        raise ValueError(f"{label}: {actual} != {expected}")


def instant(value):
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError(f"missing time zone: {value}")
    return parsed.timestamp()


def identity(row):
    return row["run"], int(row["attempt"]), int(row["worker"])


def sealed_tables(folder):
    source_bytes = (folder / "source.json").read_bytes()
    source = json.loads(source_bytes)
    if set(source["outputs"]) != OUTPUTS:
        raise ValueError("source.json: unexpected layout for cost_report.py outputs")
    if not source["records"] or any(
        not re.fullmatch(RUN_ID, key) or not re.fullmatch(SHA256, value)
        for key, value in source["records"].items()
    ):
        raise ValueError("source.json: invalid run registry")
    data = {}
    for name, expected in sorted(source["outputs"].items()):
        data[name] = (folder / name).read_bytes()
        if sha256(data[name]).hexdigest() != expected:
            raise ValueError(f"source.json: checksum mismatch for {name}")
    return source, sha256(source_bytes).hexdigest(), data


def load_handoffs(data, registry):
    leases = {}
    for row in csv_rows(data, "handoffs.csv"):
        key = identity(row)
        run, attempt, worker = key
        gpu = int(row["gpu"])
        if (key in leases or run not in registry or attempt < 1 or worker < 0 or
                gpu not in range(8) or row["accepted"] not in ("0", "1")):
            raise ValueError(f"handoffs.csv: invalid or repeated identity {key}")
        if (not row["label"] or not row["action"] or
                not re.fullmatch(r"[\w.-]+\.log", row["log"]) or
                not re.fullmatch(SHA256, row["log_sha256"])):
            raise ValueError(f"{key}: missing task or log provenance")
        start = instant(row["started"])
        end = instant(row["restored_or_returned"])
        phases = [number(row[k]) for k in PHASES]
        close(fsum(phases), row["lease_s"], f"{key} full lease")
        close(end - start, row["lease_s"], f"{key} dated lease")
        handoff_s = fsum(phases[1:4])
        close(handoff_s, row["handoff_to_verified_s"], f"{key} handoff")
        if handoff_s <= 0:
            raise ValueError(f"{key}: empty verified handoff")
        leases[key] = dict(
            run=run, attempt=attempt, worker=worker, gpu=gpu, start=start, end=end,
            handoff=start + phases[0], verified=end - phases[-1], phases=phases,
            accepted=row["accepted"] == "1", seconds=handoff_s,
            action=row["action"], label=row["label"], error=row["error"],
            split=row["split"], batch=row["batch"], uuid=row["uuid"],
            restored_mib=number(row["restored_mib"]), watchdog=row["watchdog_reason"],
            log=row["log"], log_sha256=row["log_sha256"], fits=[], masks=[],
            measurements={k: number(row[k]) for k in MEASUREMENTS if row[k] != ""},
        )
    if set(registry) != {key[0] for key in leases}:
        raise ValueError("handoffs.csv: run registry coverage differs")
    return leases


def wall_coverage(intervals):
    """Return elapsed time accumulated at each concurrency level."""
    edges = Counter()
    for start, end in intervals:
        edges[start] += 1
        edges[end] -= 1
    active = 0
    previous = min(edges)
    coverage = defaultdict(float)
    for at, change in sorted(edges.items()):
        coverage[active] += at - previous
        active += change
        previous = at
    return dict(coverage)


def audit_summary(leases, summary):
    by_gpu = defaultdict(list)
    for lease in leases:
        by_gpu[lease["gpu"]].append(lease)
    for gpu, jobs in by_gpu.items():
        jobs.sort(key=lambda job: job["start"])
        if any(a["end"] > b["start"] + 1e-6 for a, b in zip(jobs, jobs[1:])):
            raise ValueError(f"overlapping leases on GPU {gpu}")
        if len({job["uuid"] for job in jobs}) != 1 or not jobs[0]["uuid"]:
            raise ValueError(f"unstable card UUID on GPU {gpu}")

    first, last = min(job["start"] for job in leases), max(job["end"] for job in leases)
    coverage = wall_coverage((job["start"], job["end"]) for job in leases)
    phase = [fsum(job["phases"][i] for job in leases) for i in range(len(PHASES))]
    restores = [job["phases"][3] for job in leases]
    measurement_totals = {
        key: fsum(job["measurements"].get(key, 0) for job in leases)
        for key in ("worker_s", "warmup_requests", "timed_requests", "eval_arms", "questions")
    }
    totals = {
        "leases": len(leases),
        "runs": len({job["run"] for job in leases}),
        "failed_leases": sum(not job["accepted"] for job in leases),
        "calendar_s": last - first,
        "occupied_s": last - first - coverage.get(0, 0),
        "gpu_hours": fsum(phase) / 3600,
        "verified_card_hours": fsum(phase[1:4]) / 3600,
        "benchmark_wait_s": phase[0],
        "release_to_worker_s": phase[1],
        "process_hours": phase[2] / 3600,
        "restore_s": phase[3],
        "post_verify_s": phase[4],
        "restore_p50_s": median(restores),
        "restore_max_s": max(restores),
        "restored_min_mib": min(job["restored_mib"] for job in leases),
        "max_cards": max(coverage),
        "worker_s": measurement_totals["worker_s"],
        "timed_requests": measurement_totals["timed_requests"],
        "warmup_requests": measurement_totals["warmup_requests"],
        "quality_arms": measurement_totals["eval_arms"],
        "quality_questions": fsum(job["measurements"].get("questions", 0) for job in leases
                                  if job["action"] == "evaluate"),
    }
    for key, value in totals.items():
        close(value, summary[key], f"summary.json {key}")
    close(first, instant(summary["first"]), "summary.json first")
    close(last, instant(summary["last"]), "summary.json last")
    if set(map(str, coverage)) != set(summary["seconds_by_parallel_cards"]):
        raise ValueError("summary.json: concurrency levels differ")
    for level, seconds in coverage.items():
        close(seconds, summary["seconds_by_parallel_cards"][str(level)], f"concurrency {level}")

    actual = wall_coverage((job["handoff"], job["verified"]) for job in leases)
    return dict(
        first=first, last=last, calendar=last - first, phase=phase,
        active_wall=fsum(seconds for cards, seconds in actual.items() if cards > 0),
        runs=totals["runs"], leases=totals["leases"], failed=totals["failed_leases"],
        restore_p50=totals["restore_p50_s"], restore_max=totals["restore_max_s"],
    )


def attach_training(data, leases, summary):
    groups = defaultdict(list)
    keys = set()
    episode_count = exposure_count = 0
    for row in csv_rows(data, "fits.csv"):
        key = identity(row)
        fit_key = (*key, row["name"])
        job = leases[key]
        if (not job["accepted"] or job["action"] != "train" or not row["name"] or
                job["gpu"] != int(row["gpu"]) or fit_key in keys):
            raise ValueError(f"fits.csv: invalid fit {fit_key}")
        keys.add(fit_key)
        clocks = [number(row[field]) for field in CLOCKS]
        train_s = number(row["train_s"])
        close(fsum(clocks), train_s, f"{fit_key} training clocks")
        steps = int(row["steps"])
        if steps < 1:
            raise ValueError(f"fits.csv: invalid step count {fit_key}")
        job["fits"].append(dict(
            name=row["name"], steps=steps, seconds=train_s, clocks=clocks,
            peak_gib=number(row["peak_allocated_gib"]), seed=row["seed"],
        ))
        groups[row["type"], row["k"], row["steps"]].append((train_s, clocks))
        episode_count += int(row["objects"])
        exposure_count += int(row["question_exposures"])
    close(len(keys), summary["training_branches"], "summary.json training branches")
    close(episode_count, summary["training_objects"], "summary.json training objects")
    close(exposure_count, summary["training_exposure"], "summary.json training question exposure")

    for row in csv_rows(data, "steps.csv"):
        group = row["type"], row["k"], row["steps"]
        fits = groups.pop(group)
        step_total = int(row["steps"]) * len(fits)
        train_seconds = fsum(seconds for seconds, _ in fits)
        close(len(fits), row["branches"], f"{group} fit count")
        close(train_seconds, row["total_s"], f"{group} fitted seconds")
        close(train_seconds / step_total, row["seconds_per_step_including_io"],
              f"{group} seconds per step")
        for index, field in enumerate(CLOCKS):
            close(fsum(clocks[index] for _, clocks in fits) / step_total, row[field],
                  f"{group} {field} per step")
    if groups:
        raise ValueError("steps.csv: missing training groups")

    for row in csv_rows(data, "mask-training.csv"):
        key = identity(row)
        job = leases[key]
        if not job["accepted"] or job["action"] != row["family"] or job["gpu"] != int(row["gpu"]):
            raise ValueError(f"mask-training.csv: invalid fit {key}")
        job["masks"].append(dict(
            name=row["mode"], steps=int(row["steps"]),
            shared_seconds=number(row["shared_job_s"]),
            peak_gib=number(row["peak_allocated_gib"]),
        ))


def relative_link(path, output):
    return quote(Path(os.path.relpath(path.resolve(), output.parent.resolve())).as_posix(), safe="/")


def build(cost_dir, output):
    source, source_hash, data = sealed_tables(cost_dir)
    summary = json.loads(data["summary.json"])
    leases = load_handoffs(data, source["records"])
    overview = audit_summary(list(leases.values()), summary)
    attach_training(data, leases, summary)
    jobs = sorted(leases.values(), key=lambda job: (job["start"], job["gpu"], job["run"]))
    run_links = {
        run: relative_link(RESULTS / "runs" / f"{run}.json", output)
        for run in sorted(source["records"])
    }
    return dict(
        overview=overview, jobs=jobs, source_sha256=source_hash, run_links=run_links,
        record_hashes=source["records"], links={
            **{name: relative_link(cost_dir / name, output) for name in sorted(OUTPUTS | {"source.json"})},
            "experiment": relative_link(HERE / "README.md", output),
        },
    )


def render(cost_dir, output):
    template = (HERE / "cost_timeline.html.in").read_text(encoding="utf-8")
    marker = "__TIMELINE_DATA__"
    if template.count(marker) != 1:
        raise ValueError("cost_timeline.html.in: expected one data marker")
    payload = json.dumps(build(cost_dir, output), ensure_ascii=False, allow_nan=False,
                         sort_keys=True, separators=(",", ":"))
    for character, replacement in (("&", r"\u0026"), ("<", r"\u003c"), (">", r"\u003e")):
        payload = payload.replace(character, replacement)
    return template.replace(marker, payload).encode("utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cost-dir", type=Path, default=RESULTS / "cost",
                        help="directory published by cost_report.py")
    parser.add_argument("--output", type=Path, default=RESULTS / "timeline.html",
                        help="standalone HTML destination")
    parser.add_argument("--check", action="store_true", help="verify byte-for-byte without writing")
    args = parser.parse_args(argv)
    try:
        if args.output.suffix != ".html" or args.output.resolve().suffix != ".html":
            raise ValueError("output must be an .html file")
        expected = render(args.cost_dir, args.output)
        if args.check:
            if args.output.read_bytes() != expected:
                raise ValueError(f"stale timeline: {args.output}")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=args.output.parent, prefix=".timeline-", delete=False) as file:
                temporary = Path(file.name)
                try:
                    file.write(expected)
                    file.close()
                    temporary.replace(args.output)
                finally:
                    temporary.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as error:
        parser.exit(1, f"cost_timeline.py: {error}\n")
    print(f"{'Verified' if args.check else 'Wrote'} {args.output}")


if __name__ == "__main__":
    main()
