"""Pair Stage 2A native lmms-eval samples and visual traces on CPU."""

import argparse
import csv
import hashlib
import json
import math
import re
import shlex
from collections import Counter, defaultdict, deque
from io import BytesIO
from pathlib import Path
from statistics import mean, quantiles

import pyarrow.parquet as pq
import torch
from PIL import Image, ImageOps
from qwen_vl_utils.vision_process import smart_resize as chat_resize
from transformers import Qwen2VLImageProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

from summarize import logs, read_run

ROOT = logs.parent
LMMS_SHA = "9a895c4424b71c65745cf260c6a6b25b25c3e428"
FOURIER_SHA = "3e30ffa8dd24fde54f1326cacf217529344f6a16"
HME_FIX_SHA = "f54dd288584fba5660b79dc7a2bca4b5dc97435f"
PIXELS = (200_704, 1_806_336)
WEIGHT_REVISIONS = {
    "W0": "66285546d2b821cf421d4f5eb2576359d3770cd3",
    "W1": "efa34af7f4a8a63503d700e5e8595235960f8a67",
}
RUNS = {
    "ocrbench": (
        "echo840/OCRBench", "92a54bd1384387c178d5a07140a2d85e0a3d12e1",
        "test", 1000, "ocrbench_accuracy", "answer",
    ),
    "docvqa_val": (
        "lmms-lab/DocVQA", "539088ef8a8ada01ac8e2e6d4e372586748a265e",
        "validation", 5349, "anls", "answers",
    ),
}
DOC_PROMPT_SUFFIX = "\nAnswer the question using a single word or phrase."
RESOLUTION_BINS = (250_000, 500_000, 1_000_000, 2_000_000)
TOKEN_BINS = (256, 512, 1024, 1536, 2048)
ANLS_DELTA_BINS = (-1, -.75, -.5, -.25, -.1, -.01, 0, .01, .1, .25, .5, .75, 1)


def require(test, context):
    if not test:
        raise ValueError(context)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def one_file(folder, glob):
    paths = sorted(folder.rglob(glob))
    require(len(paths) == 1, f"{folder}: expected one {glob}, found {paths}")
    return paths[0]


def load_arm(task, phase, arm, n, split, metric, target_field):
    tag = f"s2a-{phase}-{task}-{arm}"
    run, trace = read_run(tag)
    native = json.loads(Path(run["raw_results"]).read_text(encoding="utf-8"))
    with Path(run["trace"]).open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
    samples = sorted(
        (json.loads(line) for line in Path(run["raw_samples"]).read_text(encoding="utf-8").splitlines()),
        key=lambda row: row["doc_id"],
    )
    config = native["configs"][task]
    require(run["task"] == task and run["split"] == split, tag)
    require(native["n-samples"][task] == {"original": RUNS[task][3], "effective": n}, tag)
    require(native["config"]["limit"] == (n if phase == "smoke" else None), tag)
    require(str(native["config"]["batch_size"]) == "1" and not native["config"]["gen_kwargs"], tag)
    require(config["repeats"] == 1 and config["num_fewshot"] == 0, tag)
    require(config["doc_to_target"] == target_field and config["output_type"] == "generate_until", tag)
    require(run["generate_module"] == "lmms_eval.models.chat.qwen2_5_vl", tag)
    require(run["dtype"] == "torch.bfloat16" and run["attention"] == "sdpa", tag)
    require(run["checkpoint_gen"]["repetition_penalty"] == 1.05, tag)
    require(tuple(header["pixels"]) == PIXELS and WEIGHT_REVISIONS[arm] in Path(header["model"]).parts, tag)
    command = shlex.split(run["command"])
    model_args = dict(arg.split("=", 1) for arg in command[command.index("--model_args") + 1].split(","))
    require(
        model_args["pretrained"] == header["model"]
        and tuple(int(model_args[name]) for name in ("min_pixels", "max_pixels")) == PIXELS,
        f"{tag}: native command differs from observed checkpoint or pixels",
    )
    require(run["image_processor"] == "Qwen2VLImageProcessor", tag)
    require(run["adapter"] == {"W0": "ObservedChat", "W1": "FourierChat"}[arm], tag)
    require([row["doc_id"] for row in samples] == list(range(n)), f"{tag}: unexpected doc IDs")
    require(set(run["official_raw"]) == {f"{metric},none"}, f"{tag}: expected one scoring filter")
    require(
        run["gen_args"]["max_new_tokens"] == {"ocrbench": 128, "docvqa_val": 32}[task]
        and run["gen_args"]["do_sample"] is False and run["gen_args"]["num_beams"] == 1,
        f"{tag}: unexpected generation arguments",
    )
    # The mapping used by source_image_tokens.py. The native tracker writes
    # arguments[0] as input. With one gen-kwargs group the Chat Collator
    # stably sorts the original doc_id-order requests by (input, input).
    sorted_requests = sorted(samples, key=lambda row: row["input"])
    trace_by_id = {row["doc_id"]: image for row, image in zip(sorted_requests, trace, strict=True)}
    run["cli_log"] = str(logs / tag / "cli.log")
    run["native_task_hash"] = native["task_hashes"][task]
    run["pixels"] = header["pixels"]
    run["observed_checkpoint"] = header["model"]
    return run, samples, trace_by_id


def dataset_rows(parquet_files, n):
    seen = 0
    for path in parquet_files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=24):
            for row in batch.to_pylist():
                yield row
                seen += 1
                if seen == n:
                    return


def image_identity(image, min_pixels, max_pixels, hash_processor=None):
    raw = image["bytes"]
    require(raw is not None, "expected image bytes stored in Parquet")
    with Image.open(BytesIO(raw)) as decoded:
        width, height = decoded.size
        if decoded.getexif().get(274) in (5, 6, 7, 8):
            width, height = height, width
        resized_h, resized_w = chat_resize(height, width)
        resized_h, resized_w = smart_resize(
            resized_h, resized_w, min_pixels=min_pixels, max_pixels=max_pixels
        )
        tensor_hash = None
        if hash_processor is not None:
            from qwen_vl_utils.vision_process import fetch_image

            rgb = ImageOps.exif_transpose(decoded).convert("RGB")
            pixels = hash_processor(images=[fetch_image({"image": rgb})], return_tensors="pt")
            tensor = pixels["pixel_values"].to(torch.bfloat16).contiguous().view(torch.uint8)
            tensor_hash = digest(tensor.numpy().tobytes())
    return width, height, digest(raw), [1, resized_h // 14, resized_w // 14], tensor_hash


def ocr_score(pred, answers, dataset, hme_fix=False):
    if dataset == "HME100k":
        pred = pred if hme_fix else pred.lower()
        normalized = pred.strip().replace("\n", " ").replace(" ", "")
        return int(any(answer.strip().replace("\n", " ").replace(" ", "") in normalized for answer in answers))
    normalized = pred.lower().strip().replace("\n", " ")
    return int(any(answer.lower().strip().replace("\n", " ") in normalized for answer in answers))


def edit_distance(left, right):
    previous = list(range(len(left) + 1))
    for row, rchar in enumerate(right, 1):
        current = [row]
        for col, lchar in enumerate(left, 1):
            current.append(min(previous[col] + 1, current[-1] + 1, previous[col - 1] + (lchar != rchar)))
        previous = current
    return previous[-1]


def doc_anls(pred, answers):
    # ConfigurableTask.process_results strips the generated response before
    # metrics.py::anls normalizes whitespace and derives its denominator.
    pred = pred.strip()
    pred_norm = " ".join(pred.lower().split())
    distances = []
    for answer in answers:
        answer_norm = " ".join(answer.strip().lower().split())
        denominator = max(len(answer.upper()), len(pred.upper()))
        distances.append(edit_distance(answer_norm, pred_norm) / denominator if denominator else 0.0)
    score = 1 - min(distances)
    return score if score >= 0.5 else 0.0


def scored_output(task, source, sample, metric, answers):
    responses = sample["filtered_resps"]
    require(len(responses) == 1 and isinstance(responses[0], str), f"{task}: expected one response")
    pred = responses[0]
    output = {"response": pred, "score": sample[metric]}
    if "resps" in sample:
        output["resps"] = sample["resps"]
    if task == "ocrbench":
        native = sample[metric]
        output["score"] = native["score"]
        require(
            native["ground_truth"] == answers
            and native["question_type"] == source["question_type"]
            and native["prediction"] == pred.lower().strip()
            and native["score"] == ocr_score(pred, answers, source["dataset"]),
            f"{task} doc_id={sample['doc_id']}: native OCR sample mismatch",
        )
        output["hme_casefix_score"] = ocr_score(pred, answers, source["dataset"], hme_fix=True)
    else:
        require(
            math.isclose(output["score"], doc_anls(pred, answers), rel_tol=0.0, abs_tol=1e-12),
            f"{task} doc_id={sample['doc_id']}: native ANLS sample mismatch",
        )
    return output


def upper_bin(value, endpoints):
    lower = 0
    for upper in endpoints:
        if value <= upper:
            return f"{lower + 1}-{upper}"
        lower = upper
    return f">{lower}"


def score_stats(rows, metric, score_field="score"):
    pairs = [(row["W0"][score_field], row["W1"][score_field]) for row in rows]
    full = Counter((left == 1, right == 1) for left, right in pairs)
    result = {
        "n_questions": len(pairs),
        "W0_score_sum": math.fsum(left for left, _ in pairs),
        "W1_score_sum": math.fsum(right for _, right in pairs),
        "W0_score_mean": mean(left for left, _ in pairs),
        "W1_score_mean": mean(right for _, right in pairs),
        "net_score_mean_W1_minus_W0": mean(right - left for left, right in pairs),
        "full_score_transition": {
            "both_full": full[True, True],
            "W0_full_to_W1_below_full": full[True, False],
            "W0_below_full_to_W1_full": full[False, True],
            "both_below_full": full[False, False],
        },
    }
    if metric == "anls":
        deltas = [right - left for left, right in pairs]
        result["continuous_direction"] = {
            "decreased": sum(delta < 0 for delta in deltas),
            "unchanged": sum(delta == 0 for delta in deltas),
            "increased": sum(delta > 0 for delta in deltas),
        }
    return result


def anls_difference_distribution(rows):
    deltas = [row["W1"]["score"] - row["W0"]["score"] for row in rows]
    hist = {"=0": sum(delta == 0 for delta in deltas)}
    previous = -1
    for edge in ANLS_DELTA_BINS[1:]:
        if edge <= 0:
            count = sum(previous <= delta < edge for delta in deltas)
            hist[f"[{previous},{edge})"] = count
        else:
            count = sum(previous < delta <= edge for delta in deltas)
            hist[f"({previous},{edge}]"] = count
        previous = edge
    require(sum(hist.values()) == len(rows), "incomplete ANLS histogram")
    cuts = quantiles(deltas, n=100, method="inclusive") if len(deltas) > 1 else deltas * 99
    return {
        "min": min(deltas), "p05": cuts[4], "p25": cuts[24], "median": cuts[49], "p75": cuts[74],
        "p95": cuts[94], "max": max(deltas),
        "histogram_W1_minus_W0": hist,
    }


def strata(rows, metric):
    by_type, by_dataset, by_resolution, by_tokens = (defaultdict(list) for _ in range(4))
    for row in rows:
        for category in set(row["question_types"]):
            by_type[category].append(row)
        if row["dataset"] is not None:
            by_dataset[row["dataset"]].append(row)
        by_resolution[row["resolution_bin_pixels"]].append(row)
        by_tokens[row["original_token_bin"]].append(row)
    return {
        name: {label: score_stats(items, metric) for label, items in sorted(groups.items())}
        for name, groups in (
            ("question_type", by_type), ("source_dataset", by_dataset),
            ("source_image_resolution", by_resolution), ("original_visual_tokens", by_tokens),
        )
        if groups
    }


def check_ocr_aggregate(run, rows, arm):
    path = one_file(logs / run["tag"], "ocrbench_results.txt")
    lines = {
        label: (int(total), int(score))
        for label, total, score in re.findall(r"^(.*?)\(Total (\d+)\): (\d+)$", path.read_text(), re.M)
    }
    categories = Counter(row["question_types"][0] for row in rows)
    scores = Counter()
    for row in rows:
        scores[row["question_types"][0]] += row[arm]["score"]
    excluded = {"Text Recognition", "Final Score"}
    require(len(lines) == 12 and set(categories) <= lines.keys() - excluded, str(path))
    require(all(scores[key] == hits and categories[key] <= total for key, (total, hits) in lines.items() if key not in excluded), str(path))
    if len(rows) == 1000:
        require(all(categories[key] == total for key, (total, _) in lines.items() if key not in excluded), str(path))
    require(lines["Final Score"] == (1000, sum(scores.values())), str(path))
    recognition = sum(scores[label] for label, (total, _) in lines.items() if total == 50)
    require(lines["Text Recognition"] == (300, recognition), str(path))
    run["native_ocr_category_file"] = str(path)
    return {label: {"denominator": total, "hits": hits} for label, (total, hits) in lines.items()}


def typical_drops(rows):
    by_type = defaultdict(list)
    for row in rows:
        if row["W0"]["score"] == 1 and row["W1"]["score"] < 1:
            by_type[tuple(sorted(row["question_types"]))].append(row)
    queues = []
    for category in sorted(by_type):
        items = sorted(
            by_type[category],
            key=lambda row: (row["W1"]["score"], row["doc_id"]),
        )
        queues.append(deque(items))
    active = deque(queues)
    selected, deferred, images = [], [], set()
    while active and len(selected) < 25:
        group = active.popleft()
        row = group.popleft()
        if row["source_image_sha256"] in images:
            deferred.append(row)
        else:
            selected.append(row)
            images.add(row["source_image_sha256"])
        if group:
            active.append(group)
    selected.extend(deferred[:25 - len(selected)])
    return selected


def diagnose(task, phase):
    repo, revision, split, full_n, metric, target_field = RUNS[task]
    n = 4 if phase == "smoke" else full_n
    files = sorted((ROOT / "datasets" / repo).glob(f"{split}-*.parquet"))
    require(files and sum(pq.ParquetFile(path).metadata.num_rows for path in files) == full_n, f"{task}: wrong parquet count")
    require(all(revision in path.resolve().parts for path in files), f"{task}: wrong source revision")
    w0, samples0, trace0 = load_arm(task, phase, "W0", n, split, metric, target_field)
    w1, samples1, trace1 = load_arm(task, phase, "W1", n, split, metric, target_field)
    for field in ("gen_args", "checkpoint_gen", "task_gen", "task_prompt", "native_task_hash"):
        require(w0[field] == w1[field], f"{task}: arm configuration differs in {field}")
    processor_path = Path(w0["observed_checkpoint"])
    min_pixels, max_pixels = PIXELS
    processor = Qwen2VLImageProcessor.from_pretrained(
        processor_path, min_pixels=min_pixels, max_pixels=max_pixels
    )
    spot_ids = {i * (n - 1) // min(31, n - 1) for i in range(min(32, n))}
    rows, sources = [], {}
    for doc_id, (source, sample0, sample1) in enumerate(
        zip(dataset_rows(files, n), samples0, samples1, strict=True)
    ):
        key = f"{task} doc_id={doc_id}"
        answers = source[target_field]
        require(isinstance(answers, list) and answers, f"{key}: missing gold references")
        question = source["question"]
        expected_prompt = question.strip() if task == "ocrbench" else question + DOC_PROMPT_SUFFIX
        require(sample0["input"] == sample1["input"] == expected_prompt, f"{key}: prompt mismatch")
        require(sample0["target"] == sample1["target"] == str(answers), f"{key}: target mismatch")
        require(sample0["doc_hash"] == sample1["doc_hash"], f"{key}: native document hash mismatch")
        width, height, source_sha, expected_grid, cpu_hash = image_identity(
            source["image"], min_pixels, max_pixels, processor if doc_id in spot_ids else None
        )
        image0, image1 = trace0[doc_id], trace1[doc_id]
        require(image0["image"] == image1["image"], f"{key}: tensor hash mismatch")
        require(image0["grid"] == image1["grid"] == expected_grid, f"{key}: visual grid mismatch")
        if cpu_hash is not None:
            require(cpu_hash == image0["image"], f"{key}: CPU reproduction of tensor hash failed")
        t, h, w = expected_grid
        original = t * (h // 2) * (w // 2)
        compressed = t * max(1, (h // 2) * 2 // 3) * max(1, (w // 2) * 2 // 3)
        require(image0["original"] == image1["original"] == image0["actual"] == original, f"{key}: W0 token mismatch")
        require(image1["actual"] == compressed < original, f"{key}: W1 token mismatch")
        source_id = source_sha if task == "ocrbench" else [source["ucsf_document_id"], source["ucsf_document_page_no"]]
        source_key = source_id if task == "ocrbench" else tuple(source_id)
        source_record = (source_sha, width, height, image0["image"], tuple(expected_grid), original, compressed)
        require(sources.setdefault(source_key, source_record) == source_record, f"{key}: source image has inconsistent traces")
        row = {
            "doc_id": doc_id,
            "question_id": source.get("questionId"),
            "question": question,
            "input": expected_prompt,
            "answers": answers,
            "native_doc_hash": sample0["doc_hash"],
            "question_types": [source["question_type"]] if task == "ocrbench" else source["question_types"] or ["unlabeled"],
            "dataset": source.get("dataset"),
            "source_image_id": source_id,
            "source_image_sha256": source_sha,
            "source_path_in_parquet": source["image"]["path"],
            "source_width": width,
            "source_height": height,
            "resolution_bin_pixels": upper_bin(width * height, RESOLUTION_BINS),
            "pixel_tensor_sha256": image0["image"],
            "original_grid_thw": expected_grid,
            "original_tokens": original,
            "original_token_bin": upper_bin(original, TOKEN_BINS),
        }
        for arm, sample, image in (("W0", sample0, image0), ("W1", sample1, image1)):
            row[arm] = scored_output(task, source, sample, metric, answers)
            row[arm]["visual_tokens"] = image["actual"]
        row["score_delta_W1_minus_W0"] = row["W1"]["score"] - row["W0"]["score"]
        rows.append(row)
    if task == "docvqa_val":
        require(len({row["question_id"] for row in rows}) == n, f"{task}: duplicate question IDs")

    overall = score_stats(rows, metric)
    for arm, run in (("W0", w0), ("W1", w1)):
        denominator = 1000 if task == "ocrbench" else n
        expected = overall[f"{arm}_score_sum"] / denominator
        require(math.isclose(run["official_raw"][f"{metric},none"], expected, rel_tol=0, abs_tol=1e-10), f"{task} {arm}: native aggregate mismatch")
    source_tokens = {
        "source_images": len(sources),
        "distinct_source_file_sha256": len({image[0] for image in sources.values()}),
        "distinct_processed_tensor_sha256": len({image[3] for image in sources.values()}),
        "avg_original": mean(image[5] for image in sources.values()),
        "avg_W0": mean(image[5] for image in sources.values()),
        "avg_W1": mean(image[6] for image in sources.values()),
    }
    source_tokens["reduction_percent"] = 100 * (1 - source_tokens["avg_W1"] / source_tokens["avg_original"])
    summary = {
        "dataset_revision": revision,
        "dataset_shards": [{"path": str(path), "resolved_path": str(path.resolve())} for path in files],
        "runs": {"W0": w0, "W1": w1},
        "pairing": {
            "paired_doc_ids": n,
            "checked_prompt_target_and_pixel_hash_grid_by_doc_id": True,
            "ordered_pair_identity_sha256": digest(json.dumps(
                [(row["doc_id"], row["input"], row["answers"], row["source_image_id"],
                  row["pixel_tensor_sha256"], row["original_grid_thw"]) for row in rows],
                ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")),
            "independent_cpu_tensor_hash_match_doc_ids": sorted(spot_ids),
            "distinct_native_doc_hashes": len({row["native_doc_hash"] for row in rows}),
        },
        "source_weighted_visual_tokens": source_tokens,
        "question_weighted_visual_tokens": {
            "avg_original": mean(row["original_tokens"] for row in rows),
            **{f"avg_{arm}": mean(row[arm]["visual_tokens"] for row in rows) for arm in ("W0", "W1")},
        },
        "overall": overall,
        "strata": strata(rows, metric),
    }
    if task == "ocrbench":
        summary["native_ocr_category_counts"] = {
            arm: check_ocr_aggregate(run, rows, arm) for arm, run in (("W0", w0), ("W1", w1))
        }
        hme = [row for row in rows if row["dataset"] == "HME100k"]
        summary["hme_casefix_check"] = {
            "all_questions_with_hme_casefix": score_stats(rows, metric, "hme_casefix_score"),
            "hme_native": score_stats(hme, metric) if hme else None,
            "hme_casefix": score_stats(hme, metric, "hme_casefix_score") if hme else None,
            "arm_native_to_fix": {
                arm: {
                    "gain": sum(row[arm]["score"] < row[arm]["hme_casefix_score"] for row in hme),
                    "loss": sum(row[arm]["score"] > row[arm]["hme_casefix_score"] for row in hme),
                }
                for arm in ("W0", "W1")
            },
        }
    else:
        summary["anls_difference_distribution"] = anls_difference_distribution(rows)
    return summary, rows, typical_drops(rows)


def write_strata(path, results):
    fields = (
        "task", "stratum", "label", "n_questions", "W0_score_sum", "W1_score_sum",
        "W0_score_mean", "W1_score_mean", "net_score_mean_W1_minus_W0",
        "both_full", "W0_full_to_W1_below_full", "W0_below_full_to_W1_full", "both_below_full",
        "decreased", "unchanged", "increased",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for task, (summary, _, _) in results.items():
            for dimension, groups in summary["strata"].items():
                for label, stats in groups.items():
                    record = dict(stats)
                    transitions = record.pop("full_score_transition")
                    continuous = record.pop("continuous_direction", {})
                    writer.writerow({"task": task, "stratum": dimension, "label": label, **record, **transitions, **continuous})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "full"), default="full")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "s2a-diagnostics")
    parser.add_argument("--raw-out", type=Path, help="Directory for paired JSONL; defaults to external logs for repository reports")
    parser.add_argument("--tasks", nargs="+", choices=RUNS, default=list(RUNS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    summary = {
        "phase": args.phase,
        "lmms_eval_commit": LMMS_SHA,
        "fourier_compressor_commit": FOURIER_SHA,
        "hme_casefix_commit": HME_FIX_SHA,
        "definitions": {
            "full_score": "Native 1 for OCRBench and ANLS exactly 1 for DocVQA",
            "stratum_denominator": "Every evaluated question in the stratum. A DocVQA question can carry multiple labels.",
            "source_image_id": "OCRBench exact original image-byte SHA-256. DocVQA UCSF document-page pair.",
            "source_resolution": "EXIF-oriented source width × height in pixels before any Qwen resize.",
            "native_doc_hash": "Native logged value. A constant hash of null carries no per-document identity.",
            "hme_casefix_score": "Only preserve prediction case for HME100k; keep pinned native scoring elsewhere.",
            "examples": (
                "Up to 25 questions per benchmark with native W0 score 1 and W1 score below 1. "
                "Round-robin by question-type set, largest drops first within each set. "
                "Distinct source images take priority; remaining questions on the same images fill any unused slots."
            ),
            "trace_join": "source_image_tokens.py stable prompt order, all-row grid checks, and independent CPU precompression tensor reconstruction for listed doc IDs.",
        },
        "tasks": {},
    }
    results = {task: diagnose(task, args.phase) for task in args.tasks}
    args.out.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).resolve().parent
    raw_out = args.raw_out or (ROOT / "logs" / args.out.name if args.out.resolve().is_relative_to(code) else args.out)
    raw_out.mkdir(parents=True, exist_ok=True)
    strata_path = args.out / "strata.csv"
    write_strata(strata_path, results)
    summary["strata_csv"] = str(strata_path.resolve())
    examples = {}
    for task, (result, rows, drops) in results.items():
        path = raw_out / f"{task}-paired.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        result["paired_samples"] = str(path.resolve())
        summary["tasks"][task] = result
        examples[task] = drops
    for name, payload in (("examples.json", examples), ("summary.json", summary)):
        (args.out / name).write_text(
            json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
