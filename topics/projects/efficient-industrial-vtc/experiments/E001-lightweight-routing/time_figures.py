"""Render Chinese Real-IAD timing figures from SHA-256-pinned E001 publications."""
from __future__ import annotations

import argparse
from collections import Counter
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

from real_eval.time_export import (
    FIELDS, PREFIXES, PROJECTIONS, RESIZES, TARGETS, fingerprint, label, slots,
)
from timed_tables import PUBLIC_TIMING_SCHEMA, SCHEMA, pinned, require

METHODS = ("Uniform", "Token Norm", "DIV", "VisionSelector", "Balanced",
           "AP192", "P61-160510", "仅 merger")
LABELS = {arm: (METHODS[i // 2], (192, 72)[i % 2]) for i, arm in enumerate(TARGETS)}
SCALES = dict(zip(RESIZES, (336, 448, 532, 616, 672), strict=True))
COUNTS = {"cal": (8, 8, 8), "quick": (24, 8, 4), "main": (142, 48, 24)}
MAIN_KEYS = tuple((arm, "last") for arm in TARGETS)
DIRECTIONS = ("forward", "reverse")
NAVY, MUTED, GRID = "#15304A", "#47627A", "#DFE8EE"
BLUE, TEAL, ORANGE, GRAY = "#1267B6", "#007B68", "#A44919", "#708595"
BANDS = "#F1F5F8"
MAX_PNG = 650_000


@dataclass(frozen=True)
class Publication:
    digest: str
    summary: dict
    tables: dict

    def get(self, name):
        return self.tables.get(name, [])

    def receipt(self, name):
        return dict(summary_sha256=self.digest, table=name,
                    table_sha256=[item["sha256"] for item in self.summary["tables"].get(name, [])])


def read_publication(path, expected, schema):
    path = Path(path)
    summary = json.loads(pinned(path, expected))
    require(summary["schema"] == schema, "Unexpected figure input schema")
    fingerprint(summary["exporter_sha256"])
    tables = {}
    for table, parts in summary["tables"].items():
        require(re.fullmatch(r"[a-z][a-z-]*", table), "Invalid table name")
        rows, header = [], None
        for i, part in enumerate(parts, 1):
            filename = f"{table}{'-' + str(i) if i > 1 else ''}.csv"
            require(part["file"] == filename, "Unexpected publication partition filename")
            raw = pinned(path.with_name(filename), part["sha256"])
            stream = csv.DictReader(StringIO(raw.decode(), newline=""), strict=True)
            previous, header = header, stream.fieldnames
            require(header and len(set(header)) == len(header) and (previous is None or previous == header),
                    f"Inconsistent CSV header in {filename}")
            parsed = list(stream)
            require((len(raw), len(parsed)) == (part["bytes"], part["rows"])
                    and all(None not in row and None not in row.values() for row in parsed),
                    f"CSV partition row or byte count disagrees in {filename}")
            rows.extend(parsed)
        tables[table] = rows
    return Publication(expected, summary, tables)


def index(rows, *fields):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        require(key not in result, f"Duplicate publication row {key}")
        result[key] = row
    return result


def finite(row, field):
    value = float(row[field])
    require(math.isfinite(value), f"Nonfinite {field}")
    return value


def close(a, b, field, *, abs_tol=2e-6):
    require(math.isclose(a, b, rel_tol=2e-9, abs_tol=abs_tol), f"Inconsistent {field}: {a} vs {b}")


def timing_key(row):
    typed = dict(row, edge=int(row["edge"]), fixed=int(row["fixed"]))
    return tuple(label(typed).values())


def shape(edge, arm):
    px = SCALES.get(arm, 672 if edge == 672 else 1036)
    n = (px // 28) ** 2
    k = n if arm == "full" or arm in SCALES else n // int(arm.rsplit("-", 1)[1])
    return f"{px}x{px}:N={n}:K={k}"


def interval(row, stem, *, positive=False):
    lo, hi = (finite(row, f"{stem}_{side}") for side in ("lo", "hi"))
    require(lo <= hi and (not positive or lo > 0), f"Invalid interval {stem}")
    return lo, hi


class Timing:
    def __init__(self, book, scope):
        self.book = book
        self.scope = scope
        summary = book.summary
        require(summary["scope"] == scope and summary["provenance"] == "local-measurement"
                and summary["quality_gate"] == "pending" and summary["formal_efficiency_claim"] == "undetermined",
                f"Unexpected {scope} timing publication status")
        self.design = fingerprint(summary["design_sha256"])
        self.sources = {fingerprint(r["summary_sha256"]): r for r in summary["sources"]}
        require(len(self.sources) == len(summary["sources"]), "Duplicate timing source digest")
        for row in (*summary["sources"], *summary["calibration_sources"]):
            if row["calibration_sha256"] is not None:
                fingerprint(row["calibration_sha256"])
            fingerprint(row["summary_sha256"])

        keys, actual = {}, {}
        for row in book.get("coverage"):
            key = timing_key(row)
            require(key[0] == scope and key not in keys, "Unexpected or duplicate coverage key")
            keys[key], actual[key] = row, set()
        for row in book.get("pairs"):
            key = timing_key(row)
            slot = int(row["shard"]), row["direction"]
            require(key in keys and slot in slots(scope) and slot not in actual[key]
                    and row["summary_sha256"] == keys[key]["summary_sha256"] in self.sources,
                    "Pair slot or summary digest disagrees with coverage")
            require(finite(row, "gap_seconds") >= 0, "Negative pair gap")
            fingerprint(row["pair_record_sha256"])
            actual[key].add(slot)
        for key, row in keys.items():
            schedule = json.loads(row["timing_schedules"]) if row["timing_schedules"] else []
            expected, got = len(slots(scope)), len(actual[key])
            require(int(row["expected_pairs"]) == expected and int(row["accepted_pairs"]) == got,
                    "Pair counts disagree with coverage")
            require(all(len({item[0] for item in seq}) == len(seq) and key[5] in {item[0] for item in seq}
                        and all(length in (0, 1, 8) and math.isfinite(pause) and pause >= 0
                                and type(start) is int and start >= 0 for length, pause, start in seq)
                        for seq in schedule), "Invalid timing schedule")
            inferred = ("complete" if got == expected and len(schedule) == 1 else
                        "mixed-schedules" if got == expected else "partial" if got else "missing-comparison")
            require(row["status"] == inferred and bool(schedule) == bool(got)
                    and bool(row["summary_sha256"]) == bool(got), "Timing coverage status disagrees")
        require(dict(Counter(row["status"] for row in keys.values())) == summary["coverage"],
                "Summary coverage disagrees with its table")
        self.coverage = keys
        self.both = {}
        for row in book.get("timing-both"):
            key = timing_key(row) + (row["task"], row["metric"])
            require(key not in self.both and key[:-2] in keys and keys[key[:-2]]["status"] == "complete"
                    and row["direction"] == "both" and row["comparison_status"] == "complete",
                    "Combined timing requires one complete comparison")
            self.both[key] = row

    def key(self, edge, arm, projection, fixed):
        return self.scope, edge, arm, projection, "wall", fixed

    def complete(self, edge, arm, projection, fixed):
        key = self.key(edge, arm, projection, fixed)
        status = self.coverage[key]["status"]
        duration = self.both.get(key + ("all", "e2e"))
        require((status == "complete") == (duration is not None), "Complete coverage and timing values disagree")
        if duration is None:
            return None
        validate_latency(duration, self.scope, edge, arm, fixed)
        require(int(duration["repeats"]) == 2000, "Expected 2,000 timing bootstrap draws")
        return duration


def validate_latency(row, scope, edge, arm, fixed):
    questions, objects, categories = COUNTS[scope]
    require(tuple(int(row[field]) for field in ("requests", "unique_questions", "objects", "categories")) ==
            (2 * questions, questions, objects, categories), "Unexpected timing denominator")
    for role, name in (("full", "full"), ("candidate", arm)):
        require(row[role + "_shape"] == shape(edge, name), f"Unexpected visual geometry for {name}")
        require(0 < finite(row, role + "_p50_ms") <= finite(row, role + "_p95_ms"), "Invalid timing quantiles")
        lo, hi = (int(row[f"{role}_{kind}_ids"]) for kind in ("min", "max"))
        require(1 <= lo <= finite(row, role + "_ids_p50") <= finite(row, role + "_ids_p95") <= hi <= 32
                and (not fixed or lo == hi == fixed), "Unexpected output ID count")
        require(1 <= int(row[role + "_e2e_p95_tail_objects"]) <= objects, "Unexpected P95 tail support")
    for quantile in ("p50", "p95"):
        a, b = (finite(row, f"{role}_{quantile}_ms") for role in ("full", "candidate"))
        close(finite(row, quantile + "_ratio"), b / a, quantile + " ratio", abs_tol=2e-9)
        close(finite(row, quantile + "_diff_ms"), b - a, quantile + " milliseconds")
        interval(row, quantile + "_ratio_ci", positive=True)
        interval(row, quantile + "_diff_ci_ms")
    close(finite(row, "p50_speedup"), 1 / finite(row, "p50_ratio"), "P50 speedup", abs_tol=2e-9)
    interval(row, "p50_speedup_ci", positive=True)


def read_calibration(cal):
    choices = index(cal.book.get("calibration"), *FIELDS)
    points = index(cal.book.get("calibration-curve"), *FIELDS, "resize")
    expected = set(product(TARGETS, PROJECTIONS))
    require(len(choices) == len(expected) and len(points) == len(expected) * len(RESIZES),
            "Calibration requires 32 choices and 160 five-scale points")
    lock_shas = {r["calibration_sha256"] for r in cal.sources.values() if r["calibration_file_verified"] is True}
    require(len(lock_shas) == 1 and None not in lock_shas, "Expected one verified calibration lock")
    lock, = lock_shas
    curves = {}
    selected = {}
    for arm, projection in sorted(expected):
        key = "cal", "672", arm, projection, "wall", "8"
        row = choices[key]
        require(row["status"] == "frozen" and row["lock_sha256"] == lock
                and row["available_scales"].split(";") == list(RESIZES), "Unexpected frozen scale selection")
        target = cal.complete(672, arm, projection, 8)
        require(target is not None, "Calibration target is missing a complete pair")
        target_ms = finite(row, "target_ms")
        close(target_ms, finite(target, "candidate_p50_ms"), "calibration target P50")
        points_ms = []
        for resize in RESIZES:
            point = points[key + (resize,)]
            observed = cal.complete(672, resize, projection, 8)
            require(observed and point["shape"] == observed["candidate_shape"], "Calibration scale grid mismatch")
            control_key = cal.key(672, resize, projection, 8)
            target_key = cal.key(672, arm, projection, 8)
            for field in ("summary_sha256", "timing_schedules"):
                require(cal.coverage[control_key][field] == cal.coverage[target_key][field],
                        "Calibration target and scale evidence differ")
            median = finite(point, "ms")
            close(median, finite(observed, "candidate_p50_ms"), "calibration scale P50")
            points_ms.append(median)
        if projection in curves:
            require(tuple(points_ms) == curves[projection], "Repeated calibration curves disagree")
        curves[projection] = tuple(points_ms)
        scale_i = RESIZES.index(row["resize"])
        gap = abs(points_ms[scale_i] - target_ms)
        # The lock was selected before the public medians were rounded to ten significant digits.
        require(gap <= min(abs(ms - target_ms) for ms in points_ms) + 2e-6,
                "Frozen scale is not the nearest calibration median")
        close(finite(row, "resize_ms"), points_ms[scale_i], "selected scale milliseconds")
        close(finite(row, "delta_ms"), points_ms[scale_i] - target_ms, "calibration difference in milliseconds")
        close(finite(row, "delta_ratio"), points_ms[scale_i] / target_ms - 1, "calibration fractional difference")
        selected[arm, projection] = row
    return lock, curves, selected


class Quality:
    def __init__(self, book, timing, cal):
        self.book, self.timing = book, timing
        self.scope = timing.scope
        summary = book.summary
        require(summary["evidence"] == "local-measurement" and summary["cohort_sha256"] == timing.design == cal.design
                and summary["formal_quality"] == "pending" and summary["formal_efficiency"] == "undetermined",
                "Quality publication cohort or formal gate disagrees")
        require(summary["calibration"] == cal.book.receipt("calibration"), "Quality uses a different calibration table")
        expected_main = timing.book.receipt("equal-time") if timing.scope == "main" else None
        require(summary["main_publication"] == expected_main, "Quality uses a different main-publication receipt")
        self.inputs = {}
        for row in summary["inputs"]:
            scope, edge = row["scope"], row["edge"]
            require(scope == timing.scope and edge in ((672,) if scope == "main" else (672, 1024))
                    and edge not in self.inputs and row["cohort_sha256"] == timing.design,
                    "Unexpected timed-quality source cohort")
            for field in ("timed_quality_sha256", "analysis_sha256", "quality_provenance_sha256",
                          "quality_calibration_sha256"):
                fingerprint(row[field])
            for digest in row["quality_run_list_sha256"]:
                fingerprint(digest)
            for source in row["timing_sources"]:
                digest = fingerprint(source["summary_sha256"])
                require(digest in timing.sources and source["resize_calibration_sha256"]
                        == timing.sources[digest]["calibration_sha256"], "Quality and timing source digests disagree")
            self.inputs[edge] = {r["summary_sha256"] for r in row["timing_sources"]}
        require(self.inputs.keys() == ({672} if timing.scope == "main" else {672, 1024}),
                "Timed-quality input coverage disagrees")

        self.coverage = self.grid("coverage")
        self.latency = self.grid("latency", "direction", "task", "metric")
        self.quality = self.grid("quality", "sample", "task", "visibility", "rule")

    def grid(self, name, *extra):
        rows = self.book.get(name)
        require(all(row["scope"] == self.scope for row in rows), f"Unexpected scope in {name}")
        return index(rows, "edge", "candidate", "projection", *extra)

    def comparison(self, edge, arm, projection):
        result = self.timing.complete(edge, arm, projection, 0)
        key = str(edge), arm, projection
        coverage = self.coverage[key]
        quality_times = self.latency.get(key + ("both", "all", "e2e"))
        registered = self.timing.coverage[self.timing.key(edge, arm, projection, 0)]
        got_digest = coverage["timescore_sha256"]
        questions, objects, _ = COUNTS[self.scope]
        require((int(coverage["expected_slots"]), int(coverage["accepted_slots"])) ==
                (int(registered["expected_pairs"]), int(registered["accepted_pairs"]))
                and coverage["timing_schedules"] == registered["timing_schedules"]
                and str(registered["status"] == "complete") == coverage["timing_complete"]
                and int(coverage["expected_questions"]) == questions
                and (not coverage.get("expected_objects") or int(coverage["expected_objects"]) == objects)
                and got_digest == registered["summary_sha256"]
                and (not got_digest or got_digest in self.inputs[edge]), "Timed QA coverage or source disagrees")
        if result is None:
            return None
        require(quality_times and quality_times["timing_complete"] == "True"
                and all(int(coverage[f"observed_questions_{lane}"]) == questions for lane in DIRECTIONS),
                "Missing timed-quality full natural-generation denominator")
        validate_latency(quality_times, self.scope, edge, arm, 0)
        for field, value in quality_times.items():
            if field in result and (field.endswith(("_ms", "_lo", "_hi", "_ratio", "_speedup", "_ids",
                                                     "_p50", "_p95", "_objects")) or field in ("requests", "objects")):
                close(float(value), float(result[field]), "natural E2E " + field)
        return quality_times

    def strict(self, edge, arm, projection, lane):
        key = str(edge), arm, projection
        question_count, objects, categories = COUNTS[self.scope]
        if self.coverage[key].get(f"observed_questions_{lane}") != str(question_count):
            return None
        row = self.quality[key + (lane, "all", "all", "generated")]
        require(tuple(int(row[field]) for field in ("n", "pieces", "categories")) ==
                (question_count, objects, categories), "Unexpected strict quality denominator")
        full, target, same, wrong, up, down = (int(row[k]) for k in
            ("full_correct", "candidate_correct", "both_right", "both_wrong", "wrong_to_right", "right_to_wrong"))
        require(min(same, wrong, up, down) >= 0 and same + wrong + up + down == question_count
                and same + down == full == int(row["before"]) and same + up == target == int(row["after"])
                and up - down == int(row["net"]), "Strict quality transition counts disagree")
        for role, good in (("full", full), ("candidate", target)):
            require(0 <= int(row[role + "_invalid"]) <= question_count - good, "Invalid quality counts disagree")
            close(finite(row, role + "_accuracy"), good / question_count, "strict accuracy rate")
        close(finite(row, "delta_pp"), 100 * (target - full) / question_count, "strict accuracy percentage points")
        draws = int(row["bootstrap_draws"])
        require(draws in (0, 2000) and (bool(row["lo_pp"]) == bool(row["hi_pp"]) == bool(draws)),
                "Unexpected strict quality interval receipt")
        if draws:
            lo, hi = finite(row, "lo_pp"), finite(row, "hi_pp")
            require(-100 <= lo <= hi <= 100, "Invalid strict-quality interval")
        return row


def main_checks(arm, times, published, timed):
    if times is None:
        require(published is None and timed["check_status"] == "missing-or-incomplete",
                f"Unexpected provisional latency checks for {arm}")
        return
    require(published and published["quality_gate"] == "pending" and timed["check_status"] == "provisional",
            f"Missing provisional latency checks for {arm}")
    p50_lo, p50_hi = interval(times, "p50_ratio_ci")
    speed_lo, speed_hi = interval(times, "p50_speedup_ci")
    p95_lo, p95_hi = interval(times, "p95_ratio_ci")
    tail = ("within-tolerance" if p95_lo < p95_hi <= 1.05 else
            "above-tolerance" if 1.05 < p95_lo < p95_hi else "undetermined")
    checks = dict(
        p50_at_least_10pct=finite(times, "p50_ratio") <= .90,
        speedup_ci_above_one=speed_lo > 1 if speed_lo < speed_hi and p50_lo < p50_hi else None,
        p50_ci_at_least_10pct=p50_hi <= .90 if p50_lo < p50_hi else None,
        p95_ci_within_5pct=p95_hi <= 1.05 if p95_lo < p95_hi else None,
        p95_ci_state=tail,
    )
    for key, value in checks.items():
        require(published[key] == timed[key] == ("" if value is None else str(value)),
                f"Provisional latency check disagrees for {arm}: {key}")


def resize_retest(arm, choice, lock, target, control, resize, public):
    require((resize["resize"], resize["lock_sha256"], resize["calibration_fixed_ids"]) ==
            (choice["resize"], lock, "8"), f"Frozen resize evidence disagrees for {arm}")
    close(finite(resize, "calibration_target_p50_ms"), finite(choice, "target_ms"), "resize lock target P50")
    close(finite(resize, "calibration_resize_p50_ms"), finite(choice, "resize_ms"), "resize lock control P50")
    state = resize["timing_status"]
    if public is not None:
        require(public["resize"] == choice["resize"] and public["lock_sha256"] == lock,
                f"Public natural-generation retest used another resize choice for {arm}")
    missing = {"missing-main-input", "missing-frozen-resize-comparison", "missing-or-incomplete-main-retest",
               "missing-main-retest", "missing-timescore-retest"}
    if target is None or control is None:
        require(state in missing and not resize.get("resize_over_target"),
                f"Resize timing requires complete target and control for {arm}")
        return None, state
    ta, rz = finite(target, "candidate_p50_ms"), finite(control, "candidate_p50_ms")
    ratio = rz / ta
    for field, value in (("target_p50_ms", ta), ("resize_p50_ms", rz), ("resize_over_target", ratio),
                         ("resize_minus_target_ms", rz - ta)):
        close(finite(resize, field), value, f"natural resize {field}")
    unverified = missing | {"same-card-receipt-unavailable", "unverified-calibration-receipt"}
    if state in unverified:
        return ratio, state
    require(public and state == public["status"] and state in (
        "equal-time", "different-time", "cross-card-retest", "different-timing-schedule"),
        f"Unknown or inconsistent same-card timing status for {arm}")
    for field, value in (("target_ms", ta), ("resize_ms", rz), ("delta_ratio", ratio - 1), ("delta_ms", rz - ta)):
        close(finite(public, field), value, f"public resize {field}")
    for field in ("same_shard_cards", "same_timing_schedule"):
        require(resize[field] == public[field] in ("True", "False"), f"Resize {field} disagrees")
    if public["same_shard_cards"] == "False":
        require(state == "cross-card-retest", "Retest has different cards")
    elif public["same_timing_schedule"] == "False":
        require(state == "different-timing-schedule", "Retest has different timing schedules")
    else:
        require(state == ("equal-time" if .95 <= ratio <= 1.05 else "different-time"),
                "Equal-time status disagrees with the frozen same-card ±5% retest")
        if public["calibration_receipt_verified"] != "True":
            require(state != "equal-time", "Equal-time needs a verified calibration lock")
            return ratio, "different-time-unverified"
    return ratio, state


def read_main(main, qa, lock, choices):
    times, strict, effects = {}, {}, {}
    public_checks = index(main.book.get("latency-checks"), *FIELDS)
    timed_checks = qa.grid("latency-checks")
    public_resize = index(main.book.get("equal-time"), *FIELDS)
    timed_resize = qa.grid("resize")
    resize_quality = index(
        (r for r in qa.book.get("resize-quality") if r.get("task") == "all" and r.get("visibility") == "all"
         and r.get("rule") == "generated" and r.get("sample") in DIRECTIONS),
        "edge", "candidate", "projection", "sample",
    )
    verified_locks = {r["calibration_sha256"] for r in main.book.summary["calibration_sources"]}
    require(all(row["calibration_receipt_verified"] != "True" or row["lock_sha256"] in verified_locks
                for row in public_resize.values()), "Retest claims a calibration lock absent from the publication")
    for arm, projection in MAIN_KEYS:
        key = "672", arm, projection
        control_arm = choices[arm, projection]["resize"]
        target = qa.comparison(672, arm, projection)
        control = qa.comparison(672, control_arm, projection) if ("672", control_arm, projection) in qa.coverage else None
        if control is None:
            require(main.complete(672, control_arm, projection, 0) is None,
                    "Main resize timing has no corresponding quality evidence")
        times[arm] = target
        k = "main", *key, "wall", "0"
        main_checks(arm, target, public_checks.get(k), timed_checks[key])
        ratio, state = resize_retest(arm, choices[arm, projection], lock, target, control,
                                     timed_resize[key], public_resize.get(k))
        strict[arm], comparisons = {}, {}
        for lane in DIRECTIONS:
            a = qa.strict(672, arm, projection, lane)
            b = qa.strict(672, control_arm, projection, lane) if ("672", control_arm, projection) in qa.coverage else None
            strict[arm][lane] = a
            row = resize_quality.get(key + (lane,))
            comparisons[lane] = None
            if row is None:
                require(a is None or b is None, "Complete strict answers lack a resize quality comparison")
                continue
            require(row["scope"] == "main" and row["resize"] == control_arm
                    and row["quality_status"] == "same-frozen-questions"
                    and row["paired_transitions_status"] == "unavailable-in-aggregate"
                    and a and b and row["n"] == a["n"] == b["n"],
                    f"Invalid same-question resize quality for {arm}")
            for side, source in (("target", a), ("resize", b)):
                for field in ("correct", "invalid", "accuracy"):
                    close(finite(row, f"{side}_{field}"), finite(source, "candidate_" + field), f"resize {field}")
            delta = 100 * (int(a["candidate_correct"]) - int(b["candidate_correct"])) / int(a["n"])
            close(finite(row, "target_minus_resize_pp"), delta, "target minus resize percentage points")
            comparisons[lane] = delta
        effects[arm] = (control_arm, ratio, state, comparisons)
    return times, strict, effects


def read_quick(quick, qa):
    head = index((r for r in quick.book.get("headroom") if r["suite"] == "wall" and r["projection"] == "last"),
                 *FIELDS)
    prefix, vision = {}, {}
    for edge, arm in product((672, 1024), PREFIXES):
        for fixed in (1, 8):
            row = head["quick", str(edge), arm, "last", "wall", str(fixed)]
            result = quick.complete(edge, arm, "last", fixed)
            require(result and row["provenance"] == "estimate", "Incomplete fixed-prefix diagnostic")
            full, short = (finite(result, f"{role}_p50_ms") for role in ("full", "candidate"))
            for field, value in (("full_ms", full), ("prefix_ms", short), ("e2e_target_ms", .9 * full),
                                 ("optimistic_fraction", 1 - short / full), ("route_headroom_ms", .9 * full - short)):
                close(finite(row, field), value, "fixed-prefix " + field)
            prefix[edge, arm, fixed] = row
    if qa:
        for edge, arm in product((672, 1024), ("vs-3", "vs-8")):
            row = qa.comparison(edge, arm, "last")
            require(row is not None, "Quick VisionSelector natural timing is incomplete")
            vision[edge, arm] = row, [qa.strict(edge, arm, "last", lane) for lane in DIRECTIONS]
    return prefix, vision


def canvas(plt, title, subtitle, footer, height, *, tag):
    fig = plt.figure(figsize=(12.4, height), dpi=150, facecolor="white")
    fig.text(.052, 1 - .27 / height, f"E001  /  Real-IAD   ·   {tag}", color=TEAL, weight="bold", size=11)
    fig.text(.946, 1 - .27 / height, "Qwen2.5-VL-7B  /  RTX 3090", ha="right", color=MUTED, size=10.5)
    fig.text(.052, 1 - .72 / height, title, size=21, weight="bold", color=NAVY)
    fig.text(.052, 1 - 1.06 / height, subtitle, size=11.4, color=MUTED)
    fig.text(.052, .19 / height, footer, size=10, color=MUTED, linespacing=1.6)
    return fig


def finish(plt, fig, folder, filename):
    destination = folder / filename
    fig.savefig(destination, metadata={"Software": "E001 / Real-IAD"}, pil_kwargs={"optimize": True})
    plt.close(fig)
    require(destination.stat().st_size < MAX_PNG, f"{filename} exceeds {MAX_PNG} bytes")


def render_calibration(plt, out, curves, selected):
    height = 8.2
    fig = canvas(plt, "五档缩图的计时校准与冻结选择",
                 "672² 输入 · 固定输出 8 ID · 8 件独立校准实物各一题 · 正反两轮共 16 请求／臂",
                 "格内为对齐边长和缩图减候选的中位时延。各投影栏独立配卡并按本栏时延选最近点。\n"
                 "自然回答的同题复测另行判断 ±5% 容差。", height, tag="独立校准")
    chart = fig.add_axes([.105, .565, .836, .252])
    x = list(SCALES.values())
    for projection, name, color, marker in (("last", "末位投影", BLUE, "o"), ("all", "全序列投影", TEAL, "s")):
        y = curves[projection]
        chart.plot(x, y, color=color, linewidth=2.3, marker=marker, markersize=6, label=name)
        for px, ms in zip(x, y, strict=True):
            chart.annotate(f"{ms:.1f}", (px, ms), xytext=(0, -17 if projection == "last" else 9),
                           textcoords="offset points", ha="center", color=color, fontsize=10.5)
    medians = [p50 for curve in curves.values() for p50 in curve]
    chart.set(xlim=(305, 700), ylim=(min(medians) - 52, max(medians) + 36), xticks=x, ylabel="端到端中位时延（ms）", xlabel="实际对齐边长（px）")
    chart.grid(axis="y", color=GRID, lw=.8)
    chart.set_axisbelow(True)
    chart.legend(loc="upper left", frameon=False, ncol=2, columnspacing=1.8, handlelength=1.7)
    chart.spines["bottom"].set_color(GRID)

    matrix = fig.add_axes([.052, .104, .894, .38], xlim=(0, 1), ylim=(8.5, -.6))
    matrix.axis("off")
    matrix.text(.02, -.18, "方法", color=MUTED, weight="bold", va="center")
    groups = tuple(product(PROJECTIONS, ("3", "8")))
    columns = (.30, .48, .67, .85)
    for x0, (projection, divisor) in zip(columns, groups, strict=True):
        title = ("末位" if projection == "last" else "全序列") + (" · 192 行" if divisor == "3" else " · 72 行")
        matrix.text(x0, -.18, title, ha="center", va="center", color=MUTED, weight="bold")
    for i, method in enumerate(METHODS):
        y = i + .7
        if i % 2 == 0:
            matrix.axhspan(y - .46, y + .46, color=BANDS, lw=0)
        base = TARGETS[2 * i].rsplit("-", 1)[0]
        matrix.text(.02, y, method, weight="bold", va="center", size=11)
        for x0, (projection, divisor) in zip(columns, groups, strict=True):
            row = selected[f"{base}-{divisor}", projection]
            text = f"{SCALES[row['resize']]} px  {finite(row, 'delta_ms'):+.1f} ms"
            matrix.text(x0, y, text, ha="center", va="center", color=BLUE if projection == "last" else TEAL, size=11)
    finish(plt, fig, out, "calibration.png")


def row_axes(fig, widths, titles, *, wspace=.16):
    grid = fig.add_gridspec(1, len(widths), left=.052, right=.946, top=.807, bottom=.119,
                            width_ratios=widths, wspace=wspace)
    axes = [fig.add_subplot(grid[0, i]) for i in range(len(widths))]
    for i, (ax, title) in enumerate(zip(axes, titles, strict=True)):
        ax.set(ylim=(len(TARGETS) - .4, -.62), yticks=[])
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc="left" if i == 0 else "center", weight="bold", fontsize=11.3, pad=9)
        for j in range(len(TARGETS)):
            if (j // 2) % 2 == 0:
                ax.axhspan(j - .48, j + .48, color=BANDS, lw=0, zorder=0)
        ax.set_axisbelow(True)
    for i, arm in enumerate(TARGETS):
        method, count = LABELS[arm]
        if i % 2 == 0:
            axes[0].text(.035, i + .48, method, va="center", weight="bold", fontsize=11)
        axes[0].text(.98, i, str(count), ha="right", va="center", color=MUTED, fontsize=10.8)
    text_axis(axes[0])
    return axes


def text_axis(ax):
    ax.set(xlim=(0, 1), xticks=[])


def value_axis(ax, limits, ref=None):
    from matplotlib.ticker import MaxNLocator

    ax.set_xlim(limits)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(axis="x", pad=6, labelsize=10)
    ax.grid(axis="x", color=GRID, linewidth=.75)
    if ref is not None:
        ax.axvline(ref, color=GRAY, lw=1.05, ls="--", zorder=1)


def extent(values, *, padding=.062):
    lo, hi = min(values), max(values)
    pad = max((hi - lo) * padding, 1e-3)
    return lo - pad, hi + pad


def point(ax, x, y, color, marker, bounds=None):
    if bounds is not None:
        ax.plot(bounds, [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=3)
    ax.plot(x, y, marker=marker, color=color, ms=6.2, mec=color if marker == "x" else "white", mew=1.15 if marker == "x" else .7, zorder=4)


def text_cell(ax, y, text, color=MUTED, x=.5):
    ax.text(x, y, text, ha="center", va="center", color=color, fontsize=10.4)


def render_latency(plt, out, times, *, synthetic):
    fig = canvas(plt, "自然回答的端到端时延与尾部",
                 "672² · 末位投影 · 48 件实物、142 道自动题 · 正反各一轮，完整配置合计 284 请求／臂",
                 "点为候选／配对 Full，横线为实物分层配对重抽 2,000 次的 95% 区间。虚线为 1.00。\n"
                 "P50 点线为降时 10% 的目标，P95 点线为拟议容差。尾部件数取各臂达到各自 P95 的实物。正式效率待验收。",
                 8.6, tag="合成主集夹具" if synthetic else "主集墙钟")
    _, p50, p95, detail = row_axes(
        fig, [1.9, 2.35, 2.35, 1.65], ("方法／保留行", "P50 比值", "P95 比值", "P95 Δms／尾部件数"))
    values = [.90, 1., 1.05]
    for row in times.values():
        if row:
            for q in ("p50", "p95"):
                values.extend((finite(row, q + "_ratio"), *interval(row, q + "_ratio_ci")))
    for ax, threshold in ((p50, .90), (p95, 1.05)):
        value_axis(ax, extent(values), 1)
        ax.axvline(threshold, lw=1.1, ls=":", color=ORANGE, zorder=1)
    text_axis(detail)
    for i, arm in enumerate(TARGETS):
        row = times[arm]
        if row is None:
            text_cell(detail, i, "缺完整配对")
            continue
        color, mark = (BLUE, "o") if LABELS[arm][1] == 192 else (TEAL, "s")
        for q, ax in (("p50", p50), ("p95", p95)):
            point(ax, finite(row, q + "_ratio"), i, color, mark, interval(row, q + "_ratio_ci"))
        f, c = (int(row[role + "_e2e_p95_tail_objects"]) for role in ("full", "candidate"))
        text_cell(detail, i, f"{finite(row, 'p95_diff_ms'):+.1f}  /  {f}→{c}")
    finish(plt, fig, out, "main-latency.png")


RETEST_LABELS = {
    "equal-time": ("±5% 内", TEAL),
    "different-time": ("超出 ±5%", ORANGE),
    "different-time-unverified": ("超 ±5% · 待核锁", ORANGE),
    "cross-card-retest": ("跨卡", ORANGE),
    "different-timing-schedule": ("日程不同", ORANGE),
    "same-card-receipt-unavailable": ("待核同卡", GRAY),
    "unverified-calibration-receipt": ("待核锁", GRAY),
}


def render_tradeoff(plt, out, strict, effects, *, synthetic):
    fig = canvas(plt, "严格答题质量与冻结缩图的取舍",
                 "672² · 末位投影 · 每方向同一冻结自动题单 142 题 · 正向 ● 反向 ◆",
                 "质量差为候选减对照。Full 对照横线为 95% 配对区间。时延差为缩图除以候选的自然回答 P50 再减 1。\n"
                 "青绿时延点处于 ±5% 内并已核同卡、同日程。橙色状态标出未满足的条件。人工关系、结构与同图联合质量待验证。",
                 8.65, tag="合成主集夹具" if synthetic else "主集同题复测")
    _, v_full, v_resize, v_time, state_ax = row_axes(
        fig, [1.8, 1.55, 1.48, 1.6, 1.55],
        ("方法／保留行", "相对 Full · pp", "相对缩图 · pp", "缩图时延差 · %", "边长／复测"))
    text_axis(state_ax)
    quality_values = [-2., 2.]
    time_values = [-5., 5.]
    for arm in TARGETS:
        for row in strict[arm].values():
            if row:
                quality_values.extend(float(row[k]) for k in ("delta_pp", "lo_pp", "hi_pp") if row[k])
        _, ratio, _, resize = effects[arm]
        quality_values.extend(d for d in resize.values() if d is not None)
        if ratio is not None:
            time_values.append(100 * (ratio - 1))
    for ax in (v_full, v_resize):
        value_axis(ax, extent(quality_values), 0)
    value_axis(v_time, extent(time_values), 0)
    v_time.axvspan(-5, 5, color=TEAL, alpha=.085, zorder=1)
    for edge in (-5, 5):
        v_time.axvline(edge, color=TEAL, alpha=.55, ls=":", linewidth=1, zorder=1)
    for i, arm in enumerate(TARGETS):
        control, ratio, state, resize = effects[arm]
        badge, tint = RETEST_LABELS.get(state, ("缺复测", GRAY))
        text_cell(state_ax, i, f"{SCALES[control]} px  {badge}", tint)
        if ratio is not None:
            point(v_time, 100 * (ratio - 1), i, tint, "o" if state == "equal-time" else "x")
        for lane, offset, color, marker in (("forward", -.15, BLUE, "o"), ("reverse", .15, TEAL, "D")):
            row = strict[arm][lane]
            if row:
                bounds = tuple(finite(row, k) for k in ("lo_pp", "hi_pp")) if row["lo_pp"] else None
                point(v_full, finite(row, "delta_pp"), i + offset, color, marker, bounds)
            if resize[lane] is not None:
                point(v_resize, resize[lane], i + offset, color, marker)
    finish(plt, fig, out, "main-quality-resize.png")


def render_quick(plt, out, prefix, vision):
    height = 6.85 if vision else 4.65
    fig = canvas(plt, "快检的视觉前缀余量",
                 "末位投影 · 8 件实物、24 道自动题 · 预置前缀保留整图视觉塔与序列收紧",
                 "前缀余量仅适用于固定长度和当前实现。自然答表按各臂自己的 Full 配对。1024² 输入实际对齐到 1036²。",
                 height, tag="快检诊断")
    chart = fig.add_axes([.053, .41 if vision else .145, .891, .388 if vision else .54],
                         xlim=(0, 1), ylim=(4.48, -.55))
    chart.axis("off")
    cols = (.29, .62)
    chart.text(.023, -.17, "输入／保留行", va="center", weight="bold", color=MUTED)
    for x, fixed in zip(cols, (1, 8), strict=True):
        chart.text(x, -.17, f"固定 {fixed} ID  ·  相对减时  /  路由余量", va="center", weight="bold", color=MUTED)
    all_pct = [100 * finite(r, "optimistic_fraction") for r in prefix.values()]
    bar_cap = max(1, *(abs(x) for x in all_pct))
    for i, (edge, arm) in enumerate(product((672, 1024), PREFIXES)):
        y = i + .65
        if i % 2 == 0:
            chart.axhspan(y - .47, y + .47, color=BANDS, lw=0)
        k = (576 if edge == 672 else 1369) // int(arm[-1])
        chart.text(.023, y, f"{edge}²  /  {k} 行", va="center", weight="bold")
        for x, fixed, tint in zip(cols, (1, 8), (BLUE, TEAL), strict=True):
            row = prefix[edge, arm, fixed]
            saving = 100 * finite(row, "optimistic_fraction")
            length = .11 * saving / bar_cap
            chart.plot([x + .04, x + .04 + length], [y + .22, y + .22], lw=2.6, color=tint,
                       solid_capstyle="round")
            chart.text(x, y - .08, f"{saving:+.1f}%   /   {finite(row, 'route_headroom_ms'):+.1f} ms",
                       va="center", color=tint, size=11)
    if vision:
        lower = fig.add_axes([.053, .103, .891, .222], xlim=(0, 1), ylim=(4.5, -.6))
        lower.axis("off")
        fig.text(.055, .353, "VisionSelector · 自然回答", weight="bold", size=13)
        for x, title in ((.02, "输入／保留行"), (.29, "E2E P50 · Full → 候选（ms）"),
                         (.61, "正向答对"), (.82, "反向答对")):
            lower.text(x, -.19, title, va="center", color=MUTED, weight="bold", size=10.5)
        for i, ((edge, arm), (row, qa)) in enumerate(vision.items()):
            y = i + .63
            if i % 2 == 0:
                lower.axhspan(y - .46, y + .46, color=BANDS, lw=0)
            k = (576 if edge == 672 else 1369) // int(arm[-1])
            lower.text(.02, y, f"{edge}²  /  {k} 行", va="center", weight="bold", size=10.8)
            t = [finite(row, role + "_p50_ms") for role in ("full", "candidate")]
            lower.text(.29, y, f"{t[0]:.1f} → {t[1]:.1f}", va="center", size=10.6)
            for x, result in zip((.61, .82), qa, strict=True):
                text = f"{result['full_correct']}→{result['candidate_correct']} /24" if result else "缺题"
                lower.text(x, y, text, va="center", size=10.6)
    finish(plt, fig, out, "quick-diagnostics.png")


def draw(calibration, output, fonts, *, main_publication=None, timed_tables=None,
         quick=None, qa_quick=None, synthetic=False):
    require(bool(main_publication) == bool(timed_tables), "Supply main-publication and timed-tables together")
    require(quick or not qa_quick, "Quick QA requires its quick timing publication")
    require(not output.exists() and output.parent.is_dir(), "Use a new figure directory within an existing parent")
    cal = Timing(read_publication(*calibration, PUBLIC_TIMING_SCHEMA), "cal")
    lock, curves, choices = read_calibration(cal)
    inputs = {"cal": cal.book.digest}
    main_data = quick_data = None
    if main_publication:
        main = Timing(read_publication(*main_publication, PUBLIC_TIMING_SCHEMA), "main")
        qa = Quality(read_publication(*timed_tables, SCHEMA), main, cal)
        main_data = read_main(main, qa, lock, choices)
        inputs.update(main=main.book.digest, timed_tables=qa.book.digest)
    if quick:
        check = Timing(read_publication(*quick, PUBLIC_TIMING_SCHEMA), "quick")
        require(check.design == cal.design, "The quick and calibration designs disagree")
        inputs["quick"] = check.book.digest
        qa = None
        if qa_quick:
            qa = Quality(read_publication(*qa_quick, SCHEMA), check, cal)
            inputs["qa_quick"] = qa.book.digest
        quick_data = read_quick(check, qa)

    from curve_figures import FONT, configure
    from matplotlib import pyplot as plt

    configure(fonts)
    with TemporaryDirectory(prefix=".time-figures-", dir=output.parent) as scratch:
        stage = Path(scratch, "figures")
        stage.mkdir()
        render_calibration(plt, stage, curves, choices)
        if main_data:
            times, strict, effects = main_data
            render_latency(plt, stage, times, synthetic=synthetic)
            render_tradeoff(plt, stage, strict, effects, synthetic=synthetic)
        if quick_data:
            render_quick(plt, stage, *quick_data)
        figures = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(stage.glob("*.png"))}
        proof = dict(design_sha256=cal.design, resize_calibration_sha256=lock, inputs=inputs,
                     renderer_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), font_sha256=FONT,
                     figures=figures, formal_efficiency="undetermined")
        if synthetic:
            proof["synthetic_main"] = True
        (stage / "provenance.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
        require(not output.exists(), "Use a new figure directory")
        stage.rename(output)
    return figures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("calibration", "main-publication", "timed-tables", "quick", "qa-quick"):
        parser.add_argument("--" + key, nargs=2, metavar=("SUMMARY_JSON", "SHA256"), required=key == "calibration")
    parser.add_argument("--fonts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        figures = draw(args.calibration, args.out, args.fonts,
                       main_publication=args.main_publication, timed_tables=args.timed_tables,
                       quick=args.quick, qa_quick=args.qa_quick)
    except (KeyError, OSError, TypeError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Timer figure export failed: {exc}\n")
    for name, digest in figures.items():
        print(f"{digest}  {name}")


if __name__ == "__main__":
    main()
