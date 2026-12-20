"""Validate Real-IAD timing runs and summarize same-card, same-request comparisons."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from ivt.spec import BANKS, BASELINE, SEED, SIZES, put, read, sha
from ivt.timing import REJECT, THERMAL
from real_eval.stimuli import Cohort
from real_eval.timing import ARMS, DIRECTIONS, LENGTHS, PROJECTIONS, SCHEMA, SHARDS, input_record, requests

BOOTSTRAPS = 2000
DIMENSIONS = ("scope", "edge", "candidate", "projection", "suite", "shard")
INFERENCE_FIELDS = ("model", "dtype", "attention", "tf32", "batch")
FROZEN_PROJECTION_FIELDS = ("n", "k", "text_n", "grid", "input_hash", "visual_hash", "selected_sha",
                            "position_hash", "pre_position_hash", "option_ids", "reference_n")
BANK_FIELDS = ("bank_sha", "bank_manifest_sha256")


@dataclass(frozen=True)
class Run:
    directory: Path
    protocol: dict
    summary: dict
    fixed: int
    rows: tuple
    clean: bool
    exit_sha256: str | None = None

    @property
    def key(self):
        p = self.protocol
        return (*(p[key] for key in DIMENSIONS), self.fixed, p["direction"], p["role"])

    @property
    def gpu(self):
        return self.summary["hostname"], self.summary["gpu"]


@dataclass(frozen=True)
class Pair:
    full: Run
    candidate: Run
    gap_seconds: float

    @property
    def observations(self):
        return zip(self.full.rows, self.candidate.rows, strict=True)


def timing_schedule(protocol):
    lengths = tuple(protocol["lengths"])
    pauses = protocol.get("rest_ms", [0] * len(LENGTHS))
    if (not isinstance(pauses, list) or len(pauses) != len(LENGTHS)
            or not all(isinstance(n, (int, float)) and math.isfinite(n) and n >= 0 for n in pauses)):
        raise ValueError("invalid inter-request timing pauses")
    setup = protocol.get("setup_full_requests", 0)
    if setup not in (0, 8):
        raise ValueError("unknown common initialization")
    return tuple((n, pauses[LENGTHS.index(n)], setup) for n in lengths)


def candidate_output(source):
    source = Path(source).resolve()
    if any((source / name).is_file() for name in ("protocol.json", "oom.json", "deadline.json")):
        return [source]
    if (source / "request.json").is_file():
        return [source / "output"]
    folders = {p.parent for p in source.glob("*/protocol.json")}
    folders.update(p.parent / "output" for p in source.glob("*/request.json")
                   if read(p).get("module") == "real_eval.timing")
    if not folders:
        raise ValueError(f"no Real-IAD timing run under {source}")
    return sorted(folders)


def check_row(row, metadata, *, stamp, warm, ordinal, fixed, arm, data, summary):
    match = dict(metadata, warm=warm, ordinal=ordinal, fixed=fixed, arm=arm,
                 projection=data["projection"], direction=data["direction"])
    if any(row.get(k) != v for k, v in match.items()):
        raise ValueError(f"request identity or order differs from the frozen input: {metadata['id']}")
    if not (0 < row["ttft"] <= row["e2e"] < math.inf and 0 < row["nt"] <= (fixed or row["limit"]) and
            (not fixed or row["nt"] == fixed) and row["nt"] == len(row["generated_ids"]) and
            row["first_id"] == row["generated_ids"][0] and row["reference_n"] == 0 and
            row["k"] == ARMS[arm].count(row["n"]) and row["length"] == row["text_n"] + row["k"] and
            row["start_alloc"] <= row["peak"] <= row["reserved"] and
            row["before"]["pid"] == row["after"]["pid"] == summary["pid"] and
            stamp <= row["stamp"]["begin"] <= row["stamp"]["first"] <= row["stamp"]["end"]):
        raise ValueError(f"invalid latency measurement for {metadata['id']}")
    if not math.isclose(row["e2e"], 1000 * (row["stamp"]["end"] - row["stamp"]["begin"]), abs_tol=1e-6):
        raise ValueError("E2E disagrees with host synchronization timestamps")
    if not math.isclose(row["ttft"], 1000 * (row["stamp"]["first"] - row["stamp"]["begin"]), abs_tol=1e-6):
        raise ValueError("TTFT disagrees with first-ID timestamp")
    if not math.isclose(row["decode_ms"], row["e2e"] - row["ttft"], abs_tol=1e-6):
        raise ValueError("decode span disagrees with TTFT or E2E")
    if data["suite"] == "segments":
        if (not {"vision", "prefill", "projection", "compact", "residual"} <= row["parts"].keys()
                or not math.isclose(sum(row["parts"].values()), row["e2e"], abs_tol=1e-5)):
            raise ValueError("segmented spans do not match their independently instrumented E2E")
    elif "parts" in row:
        raise ValueError("wall timing contains synchronized segment measurements")


def check_launcher(directory, summary, lengths):
    """Bind every timing and health input to the same successful launcher receipt."""
    job = directory.parent
    request = read(job / "request.json")
    raw = (job / "exit.json").read_bytes()
    result = json.loads(raw)
    if (directory != job / "output" or result["rc"] != 0 or result["conflict"] is not False
            or request["module"] != "real_eval.timing" or request["experiment"] != "E001"
            or not request["run_id"] == result["run_id"] == job.name or request["device"] != summary["gpu"]):
        raise ValueError("launcher reported a failed, conflicting or mismatched attempt")
    names = {"protocol.json", "summary.json", *summary["files"], *(f"health-{n}.json" for n in lengths)}
    if any(Path(name).name != name for name in names):
        raise ValueError("unexpected timing evidence path")
    for file in [job / "request.json", *(directory / name for name in sorted(names))]:
        rel = file.relative_to(job).as_posix()
        if file.is_symlink() or result["files"].get(rel) != [file.stat().st_size, sha(file)]:
            raise ValueError(f"timing file differs from launcher receipt: {job.name}/{rel}")
    return hashlib.sha256(raw).hexdigest()


def read_run(directory, cohort):
    data = read(directory / "protocol.json")
    summary = read(directory / "summary.json")
    if (data["schema"] != SCHEMA or summary["schema"] != SCHEMA or data["design_sha256"] != cohort.sha
            or sha(directory / "protocol.json") != summary["protocol_sha256"]):
        raise ValueError("wrong Real-IAD timing schema, inputs, or protocol file hash")
    if (tuple(data[key] for key in INFERENCE_FIELDS) != (BASELINE, "bfloat16", "sdpa", False, 1)
            or not data["lengths"] or data["lengths"] != [n for n in LENGTHS if n in data["lengths"]]
            or data["projection"] not in PROJECTIONS or data["direction"] not in DIRECTIONS
            or data["role"] not in ("full", "candidate") or data["candidate"] not in ARMS
            or data["suite"] not in ("wall", "segments")):
        raise ValueError("unexpected Real-IAD inference or timing protocol")
    timing_schedule(data)
    launched = directory.parent / "request.json"
    exit_digest = check_launcher(directory, summary, data["lengths"]) if launched.is_file() else None
    timed, warm = requests(cohort, data["scope"], data["shard"], data["direction"])
    for name, items in (("timed", timed), ("warm", warm)):
        if data[name] != [input_record(cohort, q) for q in items]:
            raise ValueError(f"{name} request identities differ from the frozen cohort")
    ticks = directory / "timing.jsonl.gz"
    expected_files = {ticks.name}
    if data.get("setup_full_requests"):
        expected_files.add("setup.json")
        setup = read(directory / "setup.json")
        if len(setup) != 8 or any(
                rec["arm"] != "full" or rec["fixed"] != 8 or rec["nt"] != 8 or rec["k"] != rec["n"]
                or rec["projection"] != data["projection"] or rec["direction"] != data["direction"]
                or any(rec[k] != v for k, v in prompt.items())
                for rec, prompt in zip(setup, data["warm"][:8], strict=True)):
            raise ValueError("wrong common startup inputs")
    if 0 in data["lengths"] and data["suite"] == "wall":
        expected_files.add("natural-first-bf16.bin.gz")
    if (set(summary["files"]) != expected_files
            or any(sha(directory / file) != fp for file, fp in summary["files"].items())):
        raise ValueError("timing or first-logit evidence digest differs")
    arm = "full" if data["role"] == "full" else data["candidate"]
    banked = ARMS[arm].method in BANKS
    count = 0
    stamp = 0
    slices = []
    by_image = {}
    with gzip.open(ticks, "rt") as stream:
        for fixed in data["lengths"]:
            warnings = []
            rows = []
            for is_warm, items in ((True, data["warm"]), (False, data["timed"])):
                for ordinal, metadata in enumerate(items):
                    row = json.loads(stream.readline())
                    check_row(row, metadata, stamp=stamp, warm=is_warm, ordinal=ordinal,
                              fixed=fixed, arm=arm, data=data, summary=summary)
                    stamp = row["stamp"]["end"]
                    flags = (row["before"]["reasons"] | row["after"]["reasons"]) & REJECT
                    if flags:
                        warnings.append([count, flags])
                    count += 1
                    if not is_warm:
                        key = row["image_id"]
                        bank = tuple(row["route"].get(field) for field in BANK_FIELDS)
                        if banked and not all(isinstance(value, str) and len(value) == 64 for value in bank):
                            raise ValueError("banked request is missing its reference fingerprints")
                        state = (row["selected_sha"], row["visual_hash"], *bank)
                        if by_image.setdefault(key, state) != state:
                            raise ValueError("an image changed selection, visual rows or bank across its questions")
                        rows.append(row)
            health = read(directory / f"health-{fixed}.json")
            delta = {name: health["end"][name] - value for name, value in health["begin"].items()}
            clean = min(delta.values()) >= 0 and not warnings and not any(delta[name] for name in THERMAL)
            if (warnings, delta, clean) != (health["warnings"], health["delta"], health["clean"]) or (
                    clean != summary["clean"][str(fixed)]):
                raise ValueError("throttle diagnostics disagree with rows or counters")
            slices.append(Run(directory, data, summary, fixed, tuple(rows), clean, exit_digest))
        if stream.readline() or count != summary["rows"]:
            raise ValueError("unexpected extra or missing timing rows")
    return slices


def make_pair(full, candidate, jobs):
    if full.gpu != candidate.gpu or full.summary["affinity"] != candidate.summary["affinity"]:
        raise ValueError("paired arms ran on different physical GPUs or CPU affinities")
    if full.key[:-1] != candidate.key[:-1] or full.key[-1] != "full" or candidate.key[-1] != "candidate":
        raise ValueError("Full and candidate run identities do not pair")
    for field in (*INFERENCE_FIELDS, "timed", "warm"):
        if full.protocol[field] != candidate.protocol[field]:
            raise ValueError(f"paired arms disagree on {field}")
    if timing_schedule(full.protocol) != timing_schedule(candidate.protocol):
        raise ValueError("paired arms used different length or inter-request timing schedules")
    full_device = full.summary.get("device_name", full.summary.get("driver"))
    candidate_device = candidate.summary.get("device_name", candidate.summary.get("driver"))
    if full_device != candidate_device or full.summary["torch"] != candidate.summary["torch"]:
        raise ValueError("paired arms used different hardware or Torch builds")
    if ("driver_version" in full.summary and "driver_version" in candidate.summary
            and full.summary["driver_version"] != candidate.summary["driver_version"]):
        raise ValueError("paired arms used different NVIDIA drivers")
    first, second = (full, candidate) if full.protocol["direction"] == "forward" else (candidate, full)
    end, begin = first.summary["finished"], second.summary["started"]
    if end > begin or first.summary["pid"] == second.summary["pid"] and end == begin:
        raise ValueError("fresh-process paired arms ran out of order")
    if any(job.gpu == first.gpu and job.directory not in (first.directory, second.directory)
           and job.summary["started"] < begin and job.summary["finished"] > end for job in jobs):
        raise ValueError("another timing attempt intervened between paired arms on this GPU")
    return Pair(full, candidate, begin - end)


def same_inputs(left, right):
    fields = ("id", "prompt_sha256", "rgb_sha256", "kind", *FROZEN_PROJECTION_FIELDS)
    return (all(left[field] == right[field] for field in fields)
            and all(left["route"].get(key) == right["route"].get(key) for key in BANK_FIELDS))


def check_directions(forward, reverse):
    for first, second in ((forward.full, reverse.full), (forward.candidate, reverse.candidate)):
        if first.gpu != second.gpu:
            raise ValueError("the two directions ran on different physical GPUs")
        settings = ("affinity", "torch", "device_name", "driver_version")
        if (any(first.summary.get(key) != second.summary.get(key) for key in settings)
                or any(first.protocol[key] != second.protocol[key] for key in INFERENCE_FIELDS)
                or timing_schedule(first.protocol) != timing_schedule(second.protocol)):
            raise ValueError("the two directions used different timing settings or runtimes")
        for left, right in zip(first.rows, reversed(second.rows), strict=True):
            if not same_inputs(left, right):
                raise ValueError(f"the two directions used different inputs, selections or banks for {left['id']}")


def paired_runs(runs):
    pairs = {}
    issues = []
    groups = defaultdict(lambda: defaultdict(list))
    for run in runs:
        groups[run.key[:-1]][run.key[-1]].append(run)
    jobs = list({run.directory: run for run in runs}.values())
    for key, arms in sorted(groups.items()):
        if key[2] == "full":
            continue
        try:
            if any(len(arms[role]) != 1 for role in ("full", "candidate")):
                raise ValueError("a pair requires exactly one selected Full and candidate attempt")
            full, candidate = arms["full"][0], arms["candidate"][0]
            if not full.clean or not candidate.clean:
                raise ValueError("a pair contains an unhealthy arm")
            pairs[key] = make_pair(full, candidate, jobs)
        except ValueError as exc:
            issues.append(dict(key=key, error=str(exc)))
    for common, group in itertools.groupby(sorted(pairs), key=lambda key: key[:-1]):
        keys = list(group)
        if len(keys) == 2:
            try:
                check_directions(pairs[keys[0]], pairs[keys[1]])
            except (KeyError, ValueError) as exc:
                issues.append(dict(key=common, error=str(exc)))
                for key in keys:
                    del pairs[key]
    return pairs, issues


def percentiles(x):
    p50, p95 = np.quantile(x, (.50, .95))
    return dict(p50=float(p50), p95=float(p95))


def observed(rows):
    e2e = percentiles([r["e2e"] for r in rows])
    tail_objects = len({r["group"] for r in rows if r["e2e"] >= e2e["p95"]})
    decode = [r for r in rows if r["nt"] > 1 and r["decode_ms"] > 0]
    return dict(e2e=e2e, ttft=percentiles([r["ttft"] for r in rows]), p95_tail_objects=tail_objects,
                output_ids=percentiles([r["nt"] for r in rows]), min_ids=min(r["nt"] for r in rows),
                max_ids=max(r["nt"] for r in rows), peak_allocated=max(r["peak"] for r in rows),
                peak_reserved=max(r["reserved"] for r in rows), peak_transient=max(r["transient"] for r in rows),
                decode_ids_per_sec=(1000 * sum(r["nt"] - 1 for r in decode)
                                    / sum(r["decode_ms"] for r in decode) if decode else None),
                decode_ms_per_id=(sum(r["decode_ms"] for r in decode) / sum(r["nt"] - 1 for r in decode)
                                  if decode else None),
                shapes=[dict(processor_px=[h, w], n=n, k=k) for h, w, n, k in sorted({
                    (*r["processor_px"], r["n"], r["k"]) for r in rows})],
                segments={part: percentiles([r["parts"].get(part, 0) for r in rows])
                          for part in sorted({p for r in rows for p in r.get("parts", {})})})


def cluster_draws(paired, repeats=BOOTSTRAPS):
    """Each draw keeps whole physical objects, with replacement within category."""
    grouped = defaultdict(lambda: defaultdict(list))
    for j, (full, cand) in enumerate(paired):
        identities = (full["id"], full["group"], full["category"], full["direction"])
        if identities != (cand["id"], cand["group"], cand["category"], cand["direction"]):
            raise ValueError("misaligned paired observations")
        grouped[full["category"]][full["group"]].append(j)
    clusters = [rows for category in sorted(grouped) for _, rows in sorted(grouped[category].items())]
    table = np.full((len(clusters), max(map(len, clusters))), -1, dtype=np.int32)
    for j, rows in enumerate(clusters):
        table[j, :len(rows)] = rows
    rng = np.random.default_rng(SEED)
    draws = []
    offset = 0
    for category in sorted(grouped):
        n = len(grouped[category])
        draws.append(rng.integers(offset, offset + n, size=(repeats, n)))
        offset += n
    return table[np.concatenate(draws, axis=1)].reshape(repeats, -1), len(clusters), len(grouped)


def sample_quantiles(values, draws):
    padded = np.append(values, np.inf)
    ranked = np.sort(padded[draws], axis=1)
    sample_n = (draws >= 0).sum(axis=1)
    location = (sample_n[:, None] - 1) * np.array([.50, .95])
    lo = np.floor(location).astype(int)
    hi = np.ceil(location).astype(int)
    a = np.take_along_axis(ranked, lo, axis=1)
    b = np.take_along_axis(ranked, hi, axis=1)
    return a + (location - lo) * (b - a)


def interval(values):
    return np.quantile(values, (.025, .975)).tolist()


def paired_stats(paired):
    full, candidate = map(list, zip(*paired, strict=True))
    draws, objects, categories = cluster_draws(paired)
    result = dict(requests=len(paired), unique_questions=len({row["id"] for row in full}),
                  objects=objects, categories=categories, repeats=BOOTSTRAPS,
                  full=observed(full), candidate=observed(candidate))
    for metric in ("e2e", "ttft"):
        f = sample_quantiles([r[metric] for r in full], draws)
        c = sample_quantiles([r[metric] for r in candidate], draws)
        fp, cp = result["full"][metric], result["candidate"][metric]
        result[metric] = dict(
            p50_speedup=fp["p50"] / cp["p50"], p50_speedup_ci=interval(f[:, 0] / c[:, 0]),
            p50_ratio=cp["p50"] / fp["p50"], p50_ratio_ci=interval(c[:, 0] / f[:, 0]),
            p95_ratio=cp["p95"] / fp["p95"], p95_ratio_ci=interval(c[:, 1] / f[:, 1]),
            p50_diff_ms=cp["p50"] - fp["p50"], p50_diff_ci_ms=interval(c[:, 0] - f[:, 0]),
            p95_diff_ms=cp["p95"] - fp["p95"], p95_diff_ci_ms=interval(c[:, 1] - f[:, 1]),
        )
    return result


def summarize(pairs):
    groups = defaultdict(dict)
    for (scope, edge, candidate, projection, suite, shard, fixed, direction), pair in pairs.items():
        groups[scope, edge, candidate, projection, suite, fixed][shard, direction] = pair
    summary = []
    for key, items in sorted(groups.items()):
        scope, edge, candidate, projection, suite, fixed = key
        expected_shards = range(SHARDS) if scope == "main" else (0,)
        expected_slots = set(itertools.product(expected_shards, DIRECTIONS))
        schedules = sorted({timing_schedule(p.full.protocol) for p in items.values()})
        complete = items.keys() == expected_slots and len(schedules) == 1
        partitions = {"both": list(itertools.chain.from_iterable(p.observations for p in items.values()))}
        partitions.update({direction: list(itertools.chain.from_iterable(
            p.observations for (_, d), p in items.items() if d == direction)) for direction in DIRECTIONS})
        subsets = {}
        for direction, rows in partitions.items():
            if rows:
                per_task = {kind: [(f, c) for f, c in rows if f["kind"] == kind]
                            for kind in sorted({f["kind"] for f, _ in rows})}
                subsets[direction] = {task: paired_stats(subset) for task, subset in per_task.items()}
                subsets[direction]["all"] = paired_stats(rows)
        result = dict(scope=scope, edge=edge, candidate=candidate, projection=projection, suite=suite,
                      fixed=fixed, complete=complete, timing_schedules=schedules, subsets=subsets,
                      pairs=[dict(shard=shard,
                          direction=direction, gpu=pair.full.gpu, full=str(pair.full.directory),
                          candidate=str(pair.candidate.directory), gap_seconds=pair.gap_seconds,
                          **(dict(full_exit_sha256=pair.full.exit_sha256,
                                  candidate_exit_sha256=pair.candidate.exit_sha256) if scope != "cal" else {}))
                           for (shard, direction), pair in sorted(items.items())],
                      missing=sorted(expected_slots - items.keys()))
        if complete and scope == "main" and suite == "wall" and projection == "last" and fixed == 0:
            result["provisional_latency_checks"] = latency_checks(subsets["both"]["all"]["e2e"])
        summary.append(result)
    return summary


def latency_checks(times):
    """Keep the point estimate even if resampling gives no usable interval."""
    low, high = times["p50_ratio_ci"]
    slow, shigh = times["p50_speedup_ci"]
    lower, upper = times["p95_ratio_ci"]
    tail = "undetermined"
    if lower < upper:
        if upper <= 1.05:
            tail = "within-tolerance"
        elif lower > 1.05:
            tail = "above-tolerance"
    return dict(p50_at_least_10pct=times["p50_ratio"] <= .90,
                speedup_ci_above_one=slow > 1 if low < high and slow < shigh else None,
                p95_ci_within_5pct=upper <= 1.05 if lower < upper else None, p95_ci_state=tail,
                p50_ci_at_least_10pct=high <= .90 if low < high else None)


def median(row, role):
    return row["subsets"]["both"]["all"][role]["e2e"]["p50"]


def device_plan(row):
    return {p["shard"]: tuple(p["gpu"]) for p in row["pairs"]}


def calibration(summary):
    rows = [row for row in summary if row["scope"] == "cal" and row["fixed"] == 8
            and row["suite"] == "wall" and row["complete"]]
    by_key = {(r["edge"], r["projection"], r["candidate"]): r for r in rows}
    matches = []
    for target in rows:
        edge, projection, name = (target[k] for k in ("edge", "projection", "candidate"))
        if ARMS[name].method in ("resize", "full", "prefix"):
            continue
        scales = [by_key.get((edge, projection, f"resize-{scale:g}")) for scale in SIZES]
        eligible = [r for r in scales if r and device_plan(r) == device_plan(target)
                    and r.get("timing_schedules") == target.get("timing_schedules")]
        result = dict(candidate=name, edge=edge, projection=projection, target_ms=median(target, "candidate"),
                      target_runs=target["pairs"], available=[r["candidate"] for r in eligible])
        if len(eligible) == len(SIZES):
            curve = [dict(arm=r["candidate"], ms=median(r, "candidate"), source=r["pairs"],
                          grid=r["subsets"]["both"]["all"]["candidate"]["shapes"]) for r in eligible]
            best = min(curve, key=lambda r: abs(r["ms"] - result["target_ms"]))
            result.update(status="frozen", chosen=best["arm"], resize_ms=best["ms"], curve=curve,
                          delta_ratio=best["ms"] / result["target_ms"] - 1)
        else:
            result.update(status="incomplete-calibration")
        matches.append(result)
    return matches


def check_equal_time(summary, frozen):
    by_key = {(r["edge"], r["projection"], r["candidate"], r["fixed"]): r for r in summary
              if r["scope"] == "main" and r["complete"] and r["suite"] == "wall"}
    checks = []
    for row in frozen:
        if row["status"] != "frozen":
            continue
        edge, projection, candidate, resize = (row[k] for k in ("edge", "projection", "candidate", "chosen"))
        for fixed in (8, 0):
            target = by_key.get((edge, projection, candidate, fixed))
            control = by_key.get((edge, projection, resize, fixed))
            check = dict(edge=edge, projection=projection, candidate=candidate, resize=resize, fixed=fixed)
            if target is None or control is None:
                check.update(status="missing-main-retest")
            else:
                control_ms, target_ms = median(control, "candidate"), median(target, "candidate")
                ratio = control_ms / target_ms - 1
                same_cards = device_plan(target) == device_plan(control)
                same_schedule = target.get("timing_schedules") == control.get("timing_schedules")
                if not same_cards:
                    status = "cross-card-retest"
                elif not same_schedule:
                    status = "different-timing-schedule"
                else:
                    status = "equal-time" if .95 <= control_ms / target_ms <= 1.05 else "different-time"
                check.update(status=status,
                             target_ms=target_ms, resize_ms=control_ms, delta_ratio=ratio,
                             same_shard_cards=same_cards, same_timing_schedule=same_schedule,
                             target_runs=target["pairs"], resize_runs=control["pairs"])
            checks.append(check)
    return checks


def headroom(summary):
    rows = []
    for row in summary:
        if ARMS[row["candidate"]].method != "prefix" or row["fixed"] not in (1, 8) or not row["complete"]:
            continue
        stats = row["subsets"]["both"]["all"]
        full = stats["full"]["e2e"]["p50"]
        prefix = stats["candidate"]["e2e"]["p50"]
        rows.append(dict(**{k: row[k] for k in DIMENSIONS if k != "shard"}, fixed=row["fixed"],
                         optimistic_fraction=1 - prefix / full, full_ms=full, prefix_ms=prefix,
                         compact_ms=stats["candidate"]["segments"].get("compact"),
                         e2e_target_ms=.90 * full, route_headroom_ms=.90 * full - prefix,
                         sources=row["pairs"]))
    return rows


def projection_latency(summary):
    columns = defaultdict(dict)
    for row in summary:
        if row["complete"]:
            fields = ("scope", "edge", "candidate", "suite", "fixed")
            columns[tuple(row[k] for k in fields)][row["projection"]] = row
    result = []
    for (scope, edge, candidate, suite, fixed), comparison in sorted(columns.items()):
        if comparison.keys() == set(PROJECTIONS):
            def saving(row):
                return 1 - row["subsets"]["both"]["all"]["e2e"]["p50_ratio"]

            last, all_ = (comparison[col] for col in PROJECTIONS)
            result.append(dict(scope=scope, edge=edge, candidate=candidate, suite=suite, fixed=fixed,
                               last_saving=saving(last), all_saving=saving(all_),
                               all_minus_last_saving=saving(all_) - saving(last),
                               same_timing_schedule=last.get("timing_schedules") == all_.get("timing_schedules"),
                               same_cards=device_plan(last) == device_plan(all_)))
    return result


def first_logits(stream, row):
    if stream.tell() != row["first_offset"] or row["first_bytes"] <= 0 or row["first_bytes"] % 2:
        raise ValueError("raw first-logit stream is not in frozen request order")
    raw = stream.read(row["first_bytes"])
    if len(raw) != row["first_bytes"] or hashlib.sha256(raw).hexdigest() != row["first_hash"]:
        raise ValueError("BF16 full-vocabulary first logits failed their row digest")
    return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)


def top_margin(values):
    top2 = sorted(values)[-2:]
    return top2[1] - top2[0]


def projection_rows(last, all_, stream):
    if len(last.rows) != len(all_.rows):
        raise ValueError("the two projections produced different request counts")
    with (gzip.open(last.directory / "natural-first-bf16.bin.gz", "rb") if last.fixed == 0 else nullcontext()) as a, (
            gzip.open(all_.directory / "natural-first-bf16.bin.gz", "rb") if all_.fixed == 0 else nullcontext()) as b:
        total = defaultdict(int)
        for lr, ar in zip(last.rows, all_.rows, strict=True):
            if not same_inputs(lr, ar):
                raise ValueError(f"projection paths received different prompts, vision rows, positions or banks for {lr['id']}")
            ld = lr["option_logits"]
            ad = ar["option_logits"]
            diff = np.asarray(ad, dtype=np.float64) - ld
            row = dict(id=lr["id"], kind=lr["kind"], category=lr["category"],
                       logits_equal=lr["first_hash"] == ar["first_hash"],
                       option_diff_max_abs=float(abs(diff).max()),
                       option_pairwise_margin_diff_max_abs=float(diff.max() - diff.min()),
                       option_top2_margin_last=top_margin(ld), option_top2_margin_all=top_margin(ad),
                       option_argmax_equal=int(np.argmax(ld)) == int(np.argmax(ad)),
                       first_id_equal=lr["first_id"] == ar["first_id"],
                       generated_ids_equal=lr["generated_ids"] == ar["generated_ids"],
                       response_equal=lr["raw_response"].strip() == ar["raw_response"].strip())
            if a is not None:
                last_values, all_values = first_logits(a, lr), first_logits(b, ar)
                if (last_values.shape != all_values.shape or not np.isfinite(last_values).all()
                        or not np.isfinite(all_values).all()):
                    raise ValueError("projection full-vocabulary logits disagree in shape or contain nonfinite values")
                if (last_values[lr["option_ids"]].tolist(), all_values[ar["option_ids"]].tolist()) != (ld, ad):
                    raise ValueError("stored option logits disagree with recorded full first-position logits")
                delta = all_values - last_values
                row.update(vocab_logits=len(delta), vocab_logits_changed=int(np.count_nonzero(delta)),
                           vocab_max_abs=float(np.max(np.abs(delta))))
            if not row["generated_ids_equal"] or not row["response_equal"]:
                row.update(last_generated_ids=lr["generated_ids"], all_generated_ids=ar["generated_ids"],
                           last_response=lr["raw_response"], all_response=ar["raw_response"])
            if stream is not None:
                stream.write(json.dumps(dict(run_last=str(last.directory), run_all=str(all_.directory), **row),
                                        ensure_ascii=False, allow_nan=False) + "\n")
            total["requests"] += 1
            for field in ("logits_equal", "option_argmax_equal", "first_id_equal", "generated_ids_equal", "response_equal"):
                total[field] += row[field]
            for field in ("option_diff_max_abs", "option_pairwise_margin_diff_max_abs", "vocab_max_abs"):
                if field in row:
                    total[field] = max(total.get(field, 0), row[field])
        if a is not None and (a.read(1) or b.read(1)):
            raise ValueError("raw first-logit stream exceeds the frozen request counts")
    return dict(total)


def projection_audit(pairs, stream):
    sets = defaultdict(lambda: defaultdict(list))
    for pair in pairs.values():
        for row in (pair.full, pair.candidate):
            if row.protocol["suite"] != "wall":
                continue
            key = row.key
            sets[key[:3] + key[4:]][key[3]].append(row)
    accepted, issues = [], []
    for key, columns in sorted(sets.items()):
        if columns.keys() != set(PROJECTIONS):
            continue
        try:
            if any(len(columns[name]) != 1 for name in PROJECTIONS):
                raise ValueError("select a unique attempt for each projection")
            last, all_ = (columns[name][0] for name in PROJECTIONS)
            accepted.append(dict(key=key, last=str(last.directory), all=str(all_.directory),
                                 same_card=last.gpu == all_.gpu, **projection_rows(last, all_, stream)))
        except (KeyError, ValueError, OSError) as exc:
            issues.append(dict(key=key, error=str(exc)))
    return accepted, issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="launcher root, launcher job, or direct REAL_OUTPUT path")
    parser.add_argument("--output", type=Path, required=True, help="new output directory for compact results")
    parser.add_argument("--scope", choices=("quick", "cal", "main"), action="append",
                        help="select one or more timing cohorts")
    parser.add_argument("--freeze-calibration", action="store_true", help="write the frozen choices from calibration only")
    parser.add_argument("--frozen-calibration", type=Path, help="read prior timing-only choices for main retest")
    parser.add_argument("--skip-projection-audit", action="store_true", help="skip the full-vocabulary diagnostic")
    args = parser.parse_args()
    if args.freeze_calibration and args.scope != ["cal"]:
        parser.error("freeze choices using only --scope cal")
    cohort = Cohort()
    directories = sorted({folder for path in args.runs for folder in candidate_output(path)})
    args.output.mkdir(parents=True, exist_ok=False)
    loaded, issues = [], []
    for folder in directories:
        try:
            if args.scope and (folder / "protocol.json").is_file():
                if read(folder / "protocol.json")["scope"] not in args.scope:
                    continue
            loaded.extend(read_run(folder, cohort))
        except (KeyError, ValueError, OSError, EOFError) as exc:
            issues.append(dict(directory=str(folder), error=str(exc)))
    pairs, defects = paired_runs(loaded)
    issues.extend(defects)
    summary = summarize(pairs)
    matches = calibration(summary)
    locked = None
    if args.freeze_calibration:
        target = args.output / "resize-calibration.json"
        put(target, dict(schema=SCHEMA, design_sha256=cohort.sha, matches=matches))
        locked = dict(path=str(target), sha256=sha(target))
    checks = []
    if args.frozen_calibration:
        frozen = read(args.frozen_calibration)
        if (frozen["schema"], frozen["design_sha256"]) != (SCHEMA, cohort.sha):
            raise ValueError("timing calibration freeze belongs to different inputs")
        checked = frozen["matches"]
        checks = check_equal_time(summary, checked)
        locked = dict(path=str(args.frozen_calibration.resolve()), sha256=sha(args.frozen_calibration))
    projections = []
    if not args.skip_projection_audit:
        with gzip.open(args.output / "projection-requests.jsonl.gz", "xt", compresslevel=1) as stream:
            projections, defects = projection_audit(pairs, stream)
        issues.extend(defects)
    put(args.output / "summary.json", dict(schema=SCHEMA, design_sha256=cohort.sha,
        runs_loaded=len({r.directory for r in loaded}), lengths_loaded=len(loaded), pair_groups=summary,
        issues=issues, projection_audited=not args.skip_projection_audit,
        projection_consistency=projections, projection_latency=projection_latency(summary),
        prefix_headroom=headroom(summary), resize_calibration=matches, frozen_calibration=locked,
        equal_time_retest=checks, provenance="local-measurement"))
    print(f"loaded {len(loaded)} arm lengths, accepted {len(pairs)} directed pairs, {len(issues)} issues", flush=True)


if __name__ == "__main__":
    main()
