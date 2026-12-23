"""CPU scoring for the locked Real-IAD automatic questions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from itertools import zip_longest
import json
import math
from pathlib import Path
import re
import sys

from ivt.spec import BANKS, FREE, RUNS, SIZES, digest, put, read, sha

from .stimuli import Cohort, LABELS


JOBS = RUNS / "E001" / "real-jobs"
CALIBRATION_SCHEMA = "E001.Real-IAD.Full.last.calibration.v1"
ARMS = ("full", *(f"{method}-{divisor}" for method in (
    *FREE, "balanced", "vs_fast", "vs_mean", *BANKS
) for divisor in (3, 8)), *(f"resize-{scale:g}" for scale in SIZES[:-1]))
PROJECTIONS = (("last", "all"), ("last",), ("all",))
RULES = ("generated", "period", "common", "zero")
CORE_ARMS = tuple(arm for arm in ARMS if not arm.startswith(("vs_fast-", "vs_mean-")))
EDGES = (672, 1024)
SMALL_GAP = 0.0001


def require(condition, message):
    if not condition:
        raise ValueError(message)


def resolve_runs(entries, lists):
    sources = [(entry, Path.cwd()) for entry in entries]
    for listing in lists:
        sources.extend((line.strip(), listing.resolve().parent) for line in listing.read_text().splitlines()
                       if line.strip() and not line.lstrip().startswith("#"))
    runs = []
    for value, base in sources:
        path = Path(value).expanduser()
        candidate = base / path
        if path.is_absolute() or len(path.parts) > 1 or candidate.is_dir():
            runs.append(candidate.resolve())
        else:
            runs.append((JOBS / path).resolve())
    require(runs and len(set(runs)) == len(runs), "Give one or more unique run directories or IDs")
    return runs


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def fingerprint(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def check_result(row, stim, source, arm, projection, edge):
    expected = dict(source=source, native_image=stim.native_image, question_id=stim.question_id,
                    kind=stim.kind, variant=stim.variant, prompt_hash=digest(stim.prompt),
                    repeat=stim.repeat, arm=arm, projection=projection, edge=edge)
    require(all(k in row and row[k] == v for k, v in expected.items()),
            "Prediction identity or order differs from the frozen request")
    require(all(fingerprint(row[k]) for k in (
        "position_hash", "pre_position_hash", "visual_hash", "input_hash", "first_hash"
    )), "Prediction is missing tensor or first-logit evidence")
    ids = row["generated_ids"]
    require(isinstance(ids, list) and ids and all(type(i) is int and i >= 0 for i in ids)
            and len(ids) == row["nt"] and ids[0] == row["first_id"]
            and row["stop"] in ("eos", "limit") and isinstance(row["raw_response"], str),
            "Invalid natural generation record")
    options, logits = row["option_ids"], row["option_logits"]
    count = len(LABELS[stim.kind])
    require(len(options) == count and len(set(options)) == count
            and all(type(i) is int and i >= 0 for i in options)
            and len(logits) == count and all(map(number, logits)), "Invalid first-position option record")
    if stim.kind == "binary":
        require(options == [9454, 2753] and all(number(row[k]) for k in ("yes", "no", "s"))
                and row["s"] == row["yes"] - row["no"], "Invalid Yes/No option order or score")
    n, k, text_n = (row[key] for key in ("n", "k", "text_n"))
    grid = row["grid"]
    require(all(type(v) is int for v in (n, k, text_n)) and 0 <= k <= n and text_n > 0
            and row["reference_n"] == 0 and row["length"] == text_n + k,
            "Invalid effective sequence lengths")
    if stim.native_image is None:
        require(grid == [] and n == k == 0, "Text-only prediction contains image rows")
    else:
        require(isinstance(grid, list) and len(grid) == 1 and len(grid[0]) == 3,
                "Expected one image grid")
        temporal, h, w = grid[0]
        scale = float(arm.removeprefix("resize-")) if arm.startswith("resize-") else 1.0
        side = math.floor(edge * scale / 28 + 0.5)
        require(temporal == 1 and h == w == 2 * side and n == side * side,
                "Image grid disagrees with the locked square stimulus and scale")
    selected, selected_sha = row["selected"], row["selected_sha"]
    if arm == "full" or arm.startswith("resize-"):
        require(n == k and selected is None and selected_sha is None, "Invalid unselected arm")
    else:
        divisor = int(arm.rsplit("-", 1)[1])
        require(k == (2 * n + divisor) // (2 * divisor) and k > 0
                and isinstance(selected, list) and len(selected) == k
                and all(type(i) is int and 0 <= i < n for i in selected)
                and all(i < j for i, j in zip(selected, selected[1:])) and fingerprint(selected_sha),
                "Invalid selection budget or row indices")


@dataclass(frozen=True)
class Run:
    receipt: dict
    summary: dict
    answers: dict


def load_run(path, cohort, allowed_groups):
    request_path, exit_path = path / "request.json", path / "exit.json"
    request, exit_record = read(request_path), read(exit_path)
    run_id = request["run_id"]
    require(run_id == path.name == exit_record["run_id"] and
            request["experiment"] == "E001" and request["module"] == "real_eval.quality"
            and exit_record["rc"] == 0 and exit_record["conflict"] is False
            and fingerprint(request["source"]) and re.fullmatch(r"[a-f0-9]{40}", request["git"]),
            "Require a completed, conflict-free E001 Real-IAD quality run")
    summary_rel, prediction_rel = "output/summary.json", "output/answers.jsonl.gz"
    hashes = {}

    def verify_artifact(relative):
        file = path / relative
        observed = [file.stat().st_size, sha(file)]
        require(exit_record["files"][relative] == observed, "Run artifact differs from launcher receipt")
        hashes[relative] = observed[1]

    verify_artifact(summary_rel)
    summary = read(path / summary_rel)
    group, scope = summary["group"], summary["scope"]
    require(group in allowed_groups and summary["cohort_sha256"] == cohort.sha,
            "Run group or cohort lock mismatch")
    verify_artifact(prediction_rel)
    require(summary["outputs_sha256"] == hashes[prediction_rel], "Prediction output digest mismatch")
    require((scope == "calibration" and group == "calibration")
            or (scope in ("design", "quick", "rest") and group in ("original", "control")),
            "Invalid run scope")
    arm_names, projs, edge = summary["arms"], tuple(summary["projections"]), summary["edge"]
    require(arm_names and len(set(arm_names)) == len(arm_names) and set(arm_names) <= set(ARMS)
            and projs in PROJECTIONS and edge in EDGES, "Invalid run arms, projections or resolution")
    if group != "original":
        require(arm_names == ["full"] and projs == ("last",) and edge == 672,
                "Calibration and controls must be Full, 672 and last projection")
    if edge == 1024:
        require(not any(arm.rsplit("-", 1)[0] in ("balanced", *BANKS) for arm in arm_names),
                "1024-pixel quality jobs only contain arms without a bank or the 672-only balanced selector")
    cmd = request["cmd"]
    categories = [cmd[i + 1] if arg == "--category" else arg.removeprefix("--category=")
                  for i, arg in enumerate(cmd) if arg == "--category" or arg.startswith("--category=")]
    names = cohort.select(scope, summary["index"], summary["total"], categories=categories or None)
    require(names == summary["names"], "Run image order differs from the frozen shard")
    roster = ((source, stim, arm, proj) for source in names for stim in cohort.batches[group][source]
              for arm in arm_names for proj in projs)
    answers = {}
    with gzip.open(path / prediction_rel, "rt", encoding="utf-8") as stream:
        for line, item in zip_longest(stream, roster):
            require(line is not None and item is not None, "Missing or extra prediction records")
            source, stim, arm, proj = item
            row = json.loads(line)
            check_result(row, stim, source, arm, proj, edge)
            key = (stim.question_id, stim.variant, edge, arm, proj)
            require(key not in answers, "Duplicate prediction in one run")
            answers[key] = row
    require(len(answers) == summary["requests"] > 0, "Prediction count differs from the run summary")
    receipt = dict(run_id=run_id, group=group, scope=scope, edge=edge, arms=arm_names,
                   projections=list(projs), requests=len(answers), source_sha256=request["source"],
                   git=request["git"], request_sha256=sha(request_path), exit_sha256=sha(exit_path),
                   summary_sha256=hashes[summary_rel], answers_sha256=hashes[prediction_rel])
    return Run(receipt, summary, answers)


def collect(paths, cohort, allowed_groups):
    answers, receipts = {}, []
    for path in paths:
        run = load_run(path, cohort, allowed_groups)
        require(answers.keys().isdisjoint(run.answers), "Run list contains overlapping predictions")
        answers.update(run.answers)
        receipts.append(run.receipt)
    return answers, sorted(receipts, key=lambda receipt: receipt["run_id"])


def calibration(answers, cohort, receipts):
    images = cohort.rows("calibration_images")
    design = cohort.rows("design_images")
    groups = {row["group_id"] for row in images}
    categories = Counter(row["category"] for row in images)
    cameras = Counter(row["camera"] for row in images)
    require(len(images) == len(groups) == 240 and len(categories) == 24
            and set(categories.values()) == {10} and cameras == {f"C{i}": 48 for i in range(1, 6)}
            and all(row["visibility"] == "normal" and row["role"] == "calibration"
                    and row["repeats"] == 3 for row in images)
            and groups.isdisjoint(cohort.images[k].group for k in cohort.keys["design"]),
            "Calibration must contain 240 independent, camera- and category-balanced normal pieces")
    for field in ("view_id", "source_sha256", "rgb_sha256"):
        values = {row[field] for row in images}
        require(len(values) == len(images) and values.isdisjoint(row[field] for row in design),
                "A calibration view or image fingerprint overlaps the design group")
    counts, scores = defaultdict(dict), defaultdict(dict)
    for row in answers.values():
        image, repeat = row["native_image"], row["repeat"]
        require(repeat not in scores[image], "Duplicate calibration image repeat")
        counts[image][repeat] = row
        scores[image][repeat] = row["s"]
    require(set(scores) == set(cohort.keys["calibration"])
            and all(set(readings) == {1, 2, 3} for readings in scores.values()),
            "Calibration requires all three repeats for all independent views")
    rank = (95 * len(images) + 99) // 100
    threshold = sorted(readings[1] for readings in scores.values())[rank - 1]
    ranges = [max(readings.values()) - min(readings.values()) for readings in scores.values()]
    per_image = list(scores.values())
    noise_band = sorted(ranges)[rank - 1]

    for repeated in counts.values():
        signature = {(row["input_hash"], row["visual_hash"], row["position_hash"], row["k"])
                     for row in repeated.values()}
        require(len(signature) == 1, "A calibration repeat changed the visual input or prompt positions")

    def repeat_counts(repeat):
        rows = [item[repeat] for item in counts.values()]
        generated = [parse(row) for row in rows]
        return dict(repeat=repeat, above=sum(row["s"] > threshold for row in rows),
                    equal=sum(row["s"] == threshold for row in rows),
                    below=sum(row["s"] < threshold for row in rows),
                    in_repeat_band=sum(abs(row["s"]-threshold) <= noise_band for row in rows),
                    zero_positive=sum(row["s"] > 0 for row in rows),
                    zero_equal=sum(row["s"] == 0 for row in rows),
                    near_zero=sum(abs(row["s"]) <= SMALL_GAP for row in rows),
                    option_ties=sum(row["option_logits"][0] == row["option_logits"][1] for row in rows),
                    option_near_ties=sum(abs(row["option_logits"][0]-row["option_logits"][1]) <= SMALL_GAP
                                         for row in rows),
                    generated_yes=generated.count("Yes"), generated_no=generated.count("No"),
                    generated_invalid=generated.count(None))

    return dict(schema=CALIBRATION_SCHEMA, cohort_sha256=cohort.sha, threshold=threshold,
                noise_band=noise_band, rank=rank, n=len(images), small_gap=SMALL_GAP,
                full="full", edge=672, projection="last", threshold_repeat=1,
                decision="s > threshold", band="abs(s - threshold) <= noise_band",
                categories=dict(sorted(categories.items())), cameras=dict(sorted(cameras.items())),
                repeats=[repeat_counts(r) for r in (1, 2, 3)],
                distinct_repeat_scores=sum(len(set(item.values())) > 1 for item in per_image),
                crosses_threshold=sum(min(item.values()) <= threshold < max(item.values()) for item in per_image),
                crosses_zero=sum(min(item.values()) <= 0 < max(item.values()) for item in per_image),
                max_range=max(ranges), scorer_sha256=sha(Path(__file__)), sources=receipts)


def read_calibration(path, cohort):
    frozen = read(path)
    threshold, band = frozen["threshold"], frozen["noise_band"]
    require(frozen["schema"] == CALIBRATION_SCHEMA and frozen["cohort_sha256"] == cohort.sha
            and (frozen["n"], frozen["rank"], frozen["threshold_repeat"]) == (240, 228, 1)
            and (frozen["full"], frozen["edge"], frozen["projection"]) == ("full", 672, "last")
            and number(threshold) and number(band) and band >= 0,
            "Expected the frozen independent Full last-projection calibration for this cohort")
    return threshold, band


def parse(row, period=False):
    kind, text = row["kind"], row["raw_response"].strip()
    if row["nt"] > (32 if kind == "binary" else 8):
        return None
    if period:
        text = text.removesuffix(".")
    if kind == "binary":
        return {"yes": "Yes", "no": "No"}.get(text.casefold())
    return text if text in LABELS[kind] else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze-calibration")
    score = commands.add_parser("score")
    for command in (freeze, score):
        command.add_argument("--run", action="append", default=[], help="E001 run ID or directory, repeatable")
        command.add_argument("--run-list", action="append", default=[], type=Path,
                             help="One E001 run ID or directory per line, repeatable")
        command.add_argument("--output", required=True, type=Path)
    score.add_argument("--calibration", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        require(__debug__, "The frozen cohort validation requires Python assertions")
        require(not args.output.exists(), "Use a new output path")
        cohort = Cohort()
        paths = resolve_runs(args.run, args.run_list)
        if args.command == "freeze-calibration":
            answers, receipts = collect(paths, cohort, {"calibration"})
            put(args.output, calibration(answers, cohort, receipts))
        else:
            from .paired import report

            threshold, band = read_calibration(args.calibration, cohort)
            answers, receipts = collect(paths, cohort, {"original", "control"})
            report(answers, cohort, receipts, threshold, band, sha(args.calibration), args.output)
    except (AssertionError, KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"Real-IAD scoring failed: {exc or type(exc).__name__}\n")


if __name__ == "__main__":
    sys.exit(main())
