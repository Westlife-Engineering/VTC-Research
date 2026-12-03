"""Summarize paired W0/W1 latency JSONL records into an auditable CSV."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from profile_latency import FACTOR, PHASES, TIMED_REPETITIONS


ARM_FIELDS = (
    "status", "failure_phases", "grid_thw", "compressed_grid_thw", "original_visual_tokens", "prefix_visual_tokens",
    "text_and_special_tokens", "clean_samples", "segmented_samples", "clean_e2e_ms",
    "clean_e2e_min_ms", "clean_e2e_max_ms", "segmented_e2e_ms", "segmented_vs_clean_pct",
    "segmented_vs_clean_check", "paired_clean_minus_five_phases_ms", "five_phase_sum_ms",
    "preprocess_ms", "vision_ms", "compressor_ms", "prefill_ms",
    "ttft_ms", "decode_ms", "decode_steps", "tpot_ms", "first_token_selection_region_ms", "residual_ms",
    "vision_e2e_pct", "vision_ttft_pct", "vision_plus_compressor_e2e_pct", "vision_plus_compressor_ttft_pct",
    "raw_logs",
)
MEM_FIELDS = ("baseline_alloc_bytes", "peak_alloc_bytes", "peak_delta_bytes", "baseline_reserved_bytes",
              "peak_reserved_bytes", "peak_reserved_delta_bytes")
SPEED_FIELDS = ("clean_e2e_ms", "ttft_ms", "prefill_ms", "vision_ms", "decode_ms", "tpot_ms")


def require_equal(samples, name):
    value = samples[0][name]
    if any(row[name] != value for row in samples[1:]):
        raise ValueError(f"Unequal {name} across records: {[row[name] for row in samples]}")
    return value


def five_phase_sum(row):
    return sum(row[f"{phase}_ms"] for phase in PHASES)


def load_runs(paths):
    groups = defaultdict(lambda: {"samples": [], "statuses": [], "logs": set()})
    sources = []
    input_sizes = {}
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        if not records:
            raise ValueError(f"Empty log: {path}")
        run = records[0]
        if run["kind"] != "run":
            raise ValueError(f"Missing run record: {path}")
        sources.append(run["source"])
        for row in records[1:]:
            kind = row["kind"]
            if kind == "end":
                continue
            if row["arm"] != run["arm"] or row["mode"] != run["mode"]:
                raise ValueError(f"Arm or input mode changed inside {path}")
            caps = (row["cap"],) if "cap" in row else run["caps"][:1]
            lengths = (row["length"],) if "length" in row else run["lengths"]
            for cap in caps:
                if kind == "tier":
                    key = (row["mode"], cap)
                    dimensions = (row["expected_hw"], row["upsample_baseline_hw"], row["upsample_hw"])
                    if key in input_sizes and input_sizes[key] != dimensions:
                        raise ValueError(f"Arms report different input sizes at {key}")
                    input_sizes[key] = dimensions
                for length in lengths:
                    group = groups[row["mode"], cap, length, row["arm"]]
                    group["logs"].add(path.name)
                    if kind == "sample":
                        group["samples"].append({**row, "raw_log": path.name,
                                                 "docvqa_question_id": run["source"]["question_id"],
                                                 "source_sha256": run["source"]["source_sha256"]})
                    elif kind in {"saturated", "oom", "deadline", "error"}:
                        group["statuses"].append((kind, row.get("phase", "")))
    if not sources:
        raise ValueError("No profile logs found")
    for name in ("source_sha256", "revision", "question_id", "question", "source_hw"):
        require_equal(sources, name)
    return sources[0], input_sizes, groups


def aggregate(group, length, pressure):
    if group is None:
        return {"status": "not_run"}
    samples = group["samples"]
    clean = {row["repeat"]: row for row in samples if row["measurement"] == "clean"}
    segmented = {row["repeat"]: row for row in samples if row["measurement"] == "segmented"}
    if len(clean) + len(segmented) != len(samples):
        raise ValueError(f"Duplicate repeats or unrecognized measurement in {group['logs']}")
    result = {"clean_samples": max(len(clean) - (0 in clean), 0),
              "segmented_samples": max(len(segmented) - (0 in segmented), 0),
              "raw_logs": " ".join(sorted(group["logs"]))}
    expected = set(range(TIMED_REPETITIONS + 1))
    clean_expected, segmented_expected = (set(), {1}) if pressure else (expected, expected)
    if set(clean) != clean_expected or set(segmented) != segmented_expected:
        result["status"] = "+".join(sorted({status for status, _ in group["statuses"]})) or "incomplete"
        result["failure_phases"] = " ".join(sorted({phase for _, phase in group["statuses"] if phase}))
        return result
    if group["statuses"]:
        raise ValueError(f"Complete samples with conflicting run status in {group['logs']}")
    for repeat in segmented_expected:
        row = segmented[repeat]
        pair = (row,) if pressure else (clean[repeat], row)
        if not require_equal(pair, "generated_ids_sha256") or require_equal(pair, "output_tokens") != length:
            raise ValueError(f"Unmatched generated tokens in {group['logs']}")
        if require_equal(pair, "warmup") != (repeat == 0):
            raise ValueError(f"Invalid warmup label in {group['logs']}")
        phase_total = five_phase_sum(row) + row["residual_ms"]
        if not math.isclose(phase_total, row["e2e_ms"], abs_tol=1e-6):
            raise ValueError(f"Five phases plus residual differ from instrumented total in {group['logs']}")
        if row["decode_steps"] != length - 1 or not math.isclose(row["decode_ms"] / (length - 1), row["tpot_ms"]):
            raise ValueError(f"Wrong TPOT denominator in {group['logs']}")
    for name in ("grid_thw", "compressed_grid_thw", "original_visual_tokens", "prefix_visual_tokens",
                 "text_and_special_tokens"):
        result[name] = require_equal(samples, name)
    result["status"] = "pressure_passed" if pressure else "complete"
    measured_clean = [clean[i] for i in sorted(clean_expected - {0})]
    measured_seg = [segmented[i] for i in sorted(segmented_expected - {0})]
    result["segmented_e2e_ms"] = median(row["e2e_ms"] for row in measured_seg)
    result["five_phase_sum_ms"] = median(map(five_phase_sum, measured_seg))
    if measured_clean:
        clean_e2e = [row["e2e_ms"] for row in measured_clean]
        result["clean_e2e_ms"] = median(clean_e2e)
        result["clean_e2e_min_ms"] = min(clean_e2e)
        result["clean_e2e_max_ms"] = max(clean_e2e)
        drift_ms = result["segmented_e2e_ms"] - result["clean_e2e_ms"]
        result["segmented_vs_clean_pct"] = 100 * drift_ms / result["clean_e2e_ms"]
        result["paired_clean_minus_five_phases_ms"] = median(
            clean[i]["e2e_ms"] - five_phase_sum(segmented[i]) for i in clean_expected - {0}
        )
        # Flag material overhead or run-to-run drift. Clean E2E remains the speedup endpoint.
        tolerance_ms = max(25.0, result["clean_e2e_ms"] * 0.10)
        result["segmented_vs_clean_check"] = "within_10pct_or_25ms" if abs(drift_ms) <= tolerance_ms else "review"
    for name in [*(f"{phase}_ms" for phase in PHASES), "ttft_ms", "tpot_ms",
                 "first_token_selection_region_ms", "residual_ms"]:
        result[name] = median(row[name] for row in measured_seg)
    result["decode_steps"] = length - 1
    for denominator in ("e2e", "ttft"):
        result[f"vision_{denominator}_pct"] = median(100 * row["vision_ms"] / row[f"{denominator}_ms"]
                                                     for row in measured_seg)
        result[f"vision_plus_compressor_{denominator}_pct"] = median(
            100 * (row["vision_ms"] + row["compressor_ms"]) / row[f"{denominator}_ms"]
            for row in measured_seg
        )
    for measurement, rows in (("clean", measured_clean), ("segmented", measured_seg)):
        if not rows:
            continue
        for row in rows:
            if row["peak_alloc_bytes"] - row["baseline_alloc_bytes"] != row["peak_delta_bytes"]:
                raise ValueError(f"Incorrect memory delta in {group['logs']}")
            if row["peak_reserved_bytes"] - row["baseline_reserved_bytes"] != row["peak_reserved_delta_bytes"]:
                raise ValueError(f"Incorrect reserved memory delta in {group['logs']}")
        for field in MEM_FIELDS:
            summarize = median if field.startswith("baseline_") else max
            result[f"{measurement}_{field}"] = summarize(row[field] for row in rows)
    return result


def rectangular(values):
    return "x".join(map(str, values)) if values else ""


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: round(value, 6) if isinstance(value, float) else value for key, value in row.items()}
                         for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, help="Directory containing profile JSONL logs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-output", type=Path, help="By default, use <summary-stem>-samples.csv")
    args = parser.parse_args()
    samples_output = args.samples_output or args.output.with_stem(args.output.stem + "-samples")
    if args.output == samples_output or args.output.exists() or samples_output.exists():
        raise ValueError("Output paths must be separate and must not already exist")
    source, sizes, groups = load_runs(sorted(args.logs.glob("*.jsonl")))
    rows = []
    for mode, cap, length in sorted({key[:3] for key in groups}):
        image_hw, baseline_hw, upsample_hw = sizes.get((mode, cap), (None, None, None))
        row = {
            "mode": mode, "nominal_visual_token_cap": cap, "max_pixels": cap * FACTOR**2,
            "output_tokens": length, "docvqa_question_id": source["question_id"],
            "source_sha256": source["source_sha256"], "source_hw": rectangular(source["source_hw"]),
            "effective_image_hw": rectangular(image_hw), "upsample_baseline_hw": rectangular(baseline_hw),
            "upsample_input_hw": rectangular(upsample_hw),
        }
        arms = {}
        for arm in ("W0", "W1"):
            arms[arm] = aggregate(groups.get((mode, cap, length, arm)), length, pressure=mode == "upsample")
            for name, value in arms[arm].items():
                row[f"{arm}_{name}"] = rectangular(value) if name.endswith("grid_thw") else value
        vanilla, fourier = arms["W0"], arms["W1"]
        if vanilla["status"] == fourier["status"] and vanilla["status"] in {"complete", "pressure_passed"}:
            for name in ("grid_thw", "original_visual_tokens", "text_and_special_tokens"):
                require_equal((vanilla, fourier), name)
        if vanilla["status"] == fourier["status"] == "complete":
            for field in SPEED_FIELDS:
                row[f"speedup_W0_over_W1_{field.removesuffix('_ms')}"] = vanilla[field] / fourier[field]
        rows.append(row)
    if not rows:
        raise ValueError("No latency rows to summarize")
    fields = ["mode", "nominal_visual_token_cap", "max_pixels", "output_tokens", "docvqa_question_id",
              "source_sha256", "source_hw", "effective_image_hw", "upsample_baseline_hw", "upsample_input_hw"]
    for arm in ("W0", "W1"):
        fields.extend(f"{arm}_{name}" for name in ARM_FIELDS)
        fields.extend(f"{arm}_{measurement}_{name}" for measurement in ("clean", "segmented") for name in MEM_FIELDS)
    fields.extend(f"speedup_W0_over_W1_{name.removesuffix('_ms')}" for name in SPEED_FIELDS)
    write_csv(args.output, fields, rows)
    samples = []
    for key in sorted(groups):
        group_samples = groups[key]["samples"]
        clean_by_repeat = {row["repeat"]: row for row in group_samples if row["measurement"] == "clean"}
        for sample in group_samples:
            raw = {name: rectangular(value) if name.endswith("grid_thw") else value
                   for name, value in sample.items() if name != "kind"}
            if sample["measurement"] == "segmented":
                raw["five_phase_sum_ms"] = five_phase_sum(sample)
                if sample["repeat"] in clean_by_repeat:
                    pair = clean_by_repeat[sample["repeat"]]
                    raw["paired_clean_minus_five_phases_ms"] = pair["e2e_ms"] - raw["five_phase_sum_ms"]
            samples.append(raw)
    samples.sort(key=lambda row: (row["mode"], row["cap"], row["length"], row["arm"],
                                  row["repeat"], row["measurement"]))
    sample_fields = ["mode", "cap", "length", "arm", "repeat", "warmup", "measurement", "output_tokens",
                     "docvqa_question_id", "source_sha256", "grid_thw", "compressed_grid_thw",
                     "original_visual_tokens", "prefix_visual_tokens", "text_and_special_tokens",
                     "generated_ids_sha256", "e2e_ms", *(f"{phase}_ms" for phase in PHASES),
                     "ttft_ms", "decode_steps", "tpot_ms", "first_token_selection_region_ms", "residual_ms",
                     "five_phase_sum_ms", "paired_clean_minus_five_phases_ms",
                     *MEM_FIELDS, "raw_log"]
    write_csv(samples_output, sample_fields, samples)
    print(f"{len(rows)} rows -> {args.output}; {len(samples)} individual requests -> {samples_output}")


if __name__ == "__main__":
    main()
