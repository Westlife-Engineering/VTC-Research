"""Score a frozen MMAD manifest against per-arm prediction JSONL shards."""

import argparse
from collections import Counter, defaultdict
from difflib import get_close_matches
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np

from . import SOURCES, TASKS, normalize_source, option_letters
from .manifest import atomic_writer, unique_object

BINARY = TASKS[0]
SLOTS = ("Normal", "Abnormal") + TASKS[1:]
LEGACY_LETTERS = "ABCDE"
LETTERS_RE = re.compile(r"\b([A-E])\b")
ALL_QUESTION_ENDPOINTS = (
    "All Questions Correct",
    "All Questions Correct (Normal)",
    "All Questions Correct (Abnormal)",
)
JOINT_PAIRS = (
    ("Defect Localization", "Object Analysis"),
    ("Anomaly Detection", "Object Analysis"),
    ("Anomaly Detection", "Defect Localization"),
    ("Defect Localization", "Defect Analysis"),
    ("Object Classification", "Object Analysis"),
)
JOINT_ENDPOINTS = ALL_QUESTION_ENDPOINTS + tuple(" + ".join(pair) for pair in JOINT_PAIRS)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            try:
                record = json.loads(line, object_pairs_hook=unique_object)
                if not isinstance(record, dict):
                    raise TypeError("expected JSON object")
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_no}: {error}") from error
            yield record


def load_manifest(path):
    images = list(jsonl(path))
    ids = set()
    question_index = {}
    strata = defaultdict(list)
    for image_idx, image in enumerate(images):
        image_id = image["id"]
        rel_parts = image_id.split("/")
        source = normalize_source(rel_parts[0])
        expected_status = "normal" if "good" in image_id else "abnormal"
        if (image_id in ids or image["source"] != source or source not in SOURCES
                or image["category"] != rel_parts[1] or image["status"] != expected_status):
            raise ValueError(f"Invalid or duplicate image identity: {image_id}")
        ids.add(image_id)
        strata[(source, image["category"])].append(image_idx)
        for ordinal, item in enumerate(image["questions"], 1):
            qid = item["id"]
            if (qid != f"{image_id}#q{ordinal:03d}" or qid in question_index
                    or item["answer"] not in option_letters(item["options"])
                    or item["task"] not in TASKS):
                raise ValueError(f"Invalid or duplicate question: {qid}")
            question_index[qid] = (len(question_index), image_id)
    if not question_index:
        raise ValueError("Empty MMAD manifest")
    return images, question_index, strata


def load_predictions(paths, question_index):
    seen = {}
    for path in paths:
        previous = -1
        for record in jsonl(path):
            qid = record["id"]
            if qid not in question_index:
                raise ValueError(f"Unknown prediction ID {qid} in {path}")
            index, image_id = question_index[qid]
            if qid in seen or index <= previous or record["image_id"] != image_id:
                raise ValueError(f"Duplicate, out-of-order, or misaligned prediction {qid} in {path}")
            raw = record["raw_response"]
            if raw is not None and not isinstance(raw, str):
                raise ValueError(f"Invalid raw_response in {path}: {qid}")
            seen[qid] = raw
            previous = index
    return seen


def parse_fixed(raw, options):
    """Use the official latest-letter rule and require the item to offer that letter."""
    matches = LETTERS_RE.findall(raw) if raw is not None else []
    letters = option_letters(options)
    return matches[-1] if matches and matches[-1] in letters else None


def parse_strict(raw, options):
    if raw is None:
        return None
    letter = raw.strip()
    return letter if len(letter) == 1 and letter in option_letters(options) else None


def parse_legacy(raw, options):
    """Reproduce the pinned GPT4Query.parse_answer fallback used by QwenQuery."""
    if raw is None:
        return None
    matches = LETTERS_RE.findall(raw)
    if matches:
        return matches[-1]
    closest = get_close_matches(raw, options, n=1, cutoff=0.0)
    return option_letters(options)[options.index(closest[0])] if closest else None


def slot_for(image, question):
    if question["task"] == BINARY:
        return int(image["status"] != "normal")
    return SLOTS.index(question["task"])


def finite(value):
    return float(value) if np.isfinite(value) else None


def scores(stats, absent_value=np.nan):
    """Transform [..., slot, denominator + method numerators] into percentages."""
    denom = stats[..., :1]
    ratios = np.full(stats[..., 1:].shape, absent_value, dtype=np.float64)
    np.divide(stats[..., 1:] * 100.0, denom, out=ratios, where=denom > 0)
    detection = ratios[..., :2, :].mean(axis=-2, keepdims=True)
    return np.concatenate([detection, ratios[..., 2:, :]], axis=-2)


def metrics_table(values):
    return {
        **{task: finite(value) for task, value in zip(TASKS, values)},
        "Average": finite(values.mean()),
    }


def slot_counts(stats):
    return {
        slot: {"n": int(row[0]), "correct": int(row[1])}
        for slot, row in zip(SLOTS, stats)
    }


def report_arm(stats_by_source, stats_by_category):
    present_sources = [source for source in SOURCES if source in stats_by_source]
    stack = np.array([scores(stats_by_source[source])[:, 0] for source in present_sources])
    overall = stack.mean(axis=0) if len(present_sources) == len(SOURCES) else np.full(len(TASKS), np.nan)
    return {
        "official_source_macro": metrics_table(overall),
        "by_source": {
            source: {
                "metrics": metrics_table(scores(stats_by_source[source])[:, 0]),
                "counts": slot_counts(stats_by_source[source]),
            }
            for source in present_sources
        },
        "by_source_category": {
            source: {
                category: {
                    "metrics": metrics_table(scores(stats_by_category[(source, category)])[:, 0]),
                    "counts": slot_counts(stats_by_category[(source, category)]),
                }
                for src, category in stats_by_category if src == source
            }
            for source in present_sources
        },
    }


def legacy_score(entries):
    """Audit summary.py's original A–E handling and in-place iteration mutation."""
    counts = defaultdict(lambda: np.zeros((len(SLOTS), 2), dtype=np.int64))
    displayed_tasks = set()
    for source, task, _, _, _ in entries:
        counts[source]
        displayed_tasks.add(task)
    skipped = 0
    invalid = 0
    skip_next = False
    for source, _, slot, answer, pred in entries:
        if skip_next:
            skipped += 1
            skip_next = False
            continue
        if answer not in LEGACY_LETTERS or pred is None or pred not in LEGACY_LETTERS:
            invalid += 1
            skip_next = True
            continue
        counts[source][slot] += (1, int(answer == pred))

    retained = [i for i, task in enumerate(TASKS) if task in displayed_tasks]
    values = {source: scores(stats, absent_value=0)[:, 0] for source, stats in counts.items()}

    def table(metrics):
        return {
            **{TASKS[i]: finite(metrics[i]) for i in retained},
            "Average": finite(metrics[retained].mean()) if retained else None,
        }

    return {
        "scores_macro_available_sources": table(np.stack(list(values.values())).mean(axis=0)) if values else {},
        "by_source": {
            source: {"metrics": table(values[source]), "counts": slot_counts(stats)}
            for source, stats in counts.items()
        },
        "present_records": len(entries),
        "invalid_records_removed_by_upstream": invalid,
        "following_records_skipped_due_to_mutation": skipped,
    }


def bounds(deltas, repeats):
    valid = deltas[np.isfinite(deltas)]
    if not len(valid):
        return {"ci95_pp": None, "finite_resamples": 0, "resamples": repeats}
    interval = np.percentile(valid, [2.5, 97.5])
    return {
        "ci95_pp": [float(interval[0]), float(interval[1])],
        "finite_resamples": len(valid),
        "resamples": repeats,
    }


def summarize_deltas(point, draws, baseline_idx, arms):
    results = {}
    for method_idx, arm in enumerate(arms):
        if method_idx == baseline_idx:
            continue
        point_delta = point[:, method_idx] - point[:, baseline_idx]
        draw_delta = draws[:, :, method_idx] - draws[:, :, baseline_idx]
        results[arm] = {
            task: {
                "delta_pp": finite(point_delta[task_idx]),
                **bounds(draw_delta[:, task_idx], len(draw_delta)),
            }
            for task_idx, task in enumerate(TASKS + JOINT_ENDPOINTS)
        }
        results[arm]["Average"] = {
            "delta_pp": finite(point_delta[:len(TASKS)].mean()),
            **bounds(draw_delta[:, :len(TASKS)].mean(axis=1), len(draw_delta)),
        }
    return results


def stratified_bootstrap(stats, strata, arms, baseline_idx, repeats, seed):
    rng = np.random.RandomState(seed)
    sources = {source: [] for source in SOURCES}
    draws_by_source = defaultdict(lambda: np.zeros((repeats,) + stats.shape[1:], dtype=np.int64))
    category_results = defaultdict(dict)
    for (source, category), image_idxs in sorted(strata.items()):
        data = stats[image_idxs]
        draws = np.zeros((repeats,) + stats.shape[1:], dtype=np.int64)
        n = len(image_idxs)
        for start in range(0, repeats, 64):
            end = min(start + 64, repeats)
            sample_idxs = rng.randint(0, n, size=(end - start, n))
            draws[start:end] = data[sample_idxs].sum(axis=1)
        sources[source].extend(image_idxs)
        draws_by_source[source] += draws
        category_results[source][category] = summarize_deltas(
            scores(data.sum(axis=0)), scores(draws), baseline_idx, arms,
        )

    point_by_source = {source: scores(stats[idxs].sum(axis=0)) for source, idxs in sources.items() if idxs}
    resampled_by_source = {source: scores(draws_by_source[source]) for source in point_by_source}
    overall = {}
    if len(point_by_source) == len(SOURCES):
        overall = summarize_deltas(
            np.stack(list(point_by_source.values())).mean(axis=0),
            np.stack(list(resampled_by_source.values())).mean(axis=0),
            baseline_idx, arms,
        )
    return {
        "source_macro": overall,
        "by_source": {
            source: summarize_deltas(point_by_source[source], resampled_by_source[source], baseline_idx, arms)
            for source in point_by_source
        },
        "by_source_category": dict(category_results),
    }


def record_transitions(counter, baseline, candidate):
    if baseline and candidate:
        key = "both_correct"
    elif baseline:
        key = "right_to_wrong"
    elif candidate:
        key = "wrong_to_right"
    else:
        key = "both_wrong"
    counter[key] += 1


def finalize_transitions(counter):
    gains = counter["wrong_to_right"]
    losses = counter["right_to_wrong"]
    kept = counter["both_correct"]
    neither = counter["both_wrong"]
    baseline_correct = kept + losses
    return {
        "n": gains + losses + kept + neither,
        "wrong_to_right": gains,
        "right_to_wrong": losses,
        "both_correct": kept,
        "both_wrong": neither,
        "net_correct": gains - losses,
        "baseline_correct": baseline_correct,
        "baseline_correct_retained_fraction": kept / baseline_correct if baseline_correct else None,
    }


def sum_by_source(stats, strata):
    per_category = {key: stats[idxs].sum(axis=0) for key, idxs in strata.items()}
    per_source = defaultdict(lambda: np.zeros(stats.shape[1:], dtype=np.int64))
    for (source, _), value in per_category.items():
        per_source[source] += value
    return per_source, per_category


def joint_inputs(stats, normal):
    detection = stats[:, :2, :].sum(axis=1, keepdims=True)
    task_counts = np.concatenate([detection, stats[:, 2:, :]], axis=1)
    total_questions = task_counts[:, :, 0].sum(axis=1)
    all_eligible = total_questions > 0
    all_correct = task_counts[:, :, 1:].sum(axis=1) == total_questions[:, None]
    available = task_counts[:, :, 0] > 0
    correct = task_counts[:, :, 1:] == task_counts[:, :, :1]
    criteria = [
        (all_eligible, all_correct),
        (all_eligible & normal, all_correct),
        (all_eligible & ~normal, all_correct),
    ]
    for pair in JOINT_PAIRS:
        first, second = (TASKS.index(task) for task in pair)
        pair_eligible = available[:, first] & available[:, second]
        pair_correct = correct[:, first, :] & correct[:, second, :]
        criteria.append((pair_eligible, pair_correct))
    endpoints = np.zeros((len(stats), len(JOINT_ENDPOINTS), stats.shape[2]), dtype=np.int32)
    for end, (eligible, hit) in enumerate(criteria):
        endpoints[:, end, 0] = eligible
        endpoints[:, end, 1:] = hit & eligible[:, None]
    return endpoints, available, correct


def report_joint(source_indices, endpoints, available, correct, arm_idx):
    output = {}
    for source, idxs in source_indices.items():
        all_questions = {}
        for slot, name in enumerate(("all", "normal", "abnormal")):
            n, yes = endpoints[idxs, slot, :][:, [0, arm_idx]].sum(axis=0)
            all_questions[name] = {
                "eligible_images": int(n),
                "all_correct": int(yes),
                "all_correct_pct": 100.0 * yes / n if n else None,
            }
        task_pairs = {}
        present = available[idxs]
        hit = correct[idxs, :, arm_idx - 1]
        for first, second in combinations(range(len(TASKS)), 2):
            eligible = present[:, first] & present[:, second]
            first_ok = hit[eligible, first]
            second_ok = hit[eligible, second]
            paired_n = int(eligible.sum())
            both = int((first_ok & second_ok).sum())
            task_pairs[f"{TASKS[first]} + {TASKS[second]}"] = {
                "eligible_images": paired_n,
                "both_correct": both,
                "first_only": int((first_ok & ~second_ok).sum()),
                "second_only": int((~first_ok & second_ok).sum()),
                "neither_correct": int((~first_ok & ~second_ok).sum()),
                "both_correct_pct": 100.0 * both / paired_n if paired_n else None,
            }
        output[source] = {
            "all_questions": all_questions,
            "task_pairs": task_pairs,
        }
    return output


def evaluate(images, strata, predictions, baseline, repeats, seed):
    arms = list(predictions)
    baseline_idx = arms.index(baseline)
    n = len(arms)
    fixed = np.zeros((len(images), len(SLOTS), n + 1), dtype=np.int32)
    strict = np.zeros_like(fixed)
    semantic = np.zeros_like(fixed)
    legacy = {arm: [] for arm in arms}
    status = {arm: defaultdict(Counter) for arm in arms}
    transitions = {arm: defaultdict(Counter) for arm in arms if arm != baseline}

    for i, image in enumerate(images):
        source = image["source"]
        category = image["category"]
        for question in image["questions"]:
            qid, task, answer, options = (question[f] for f in ("id", "task", "answer", "options"))
            slot = slot_for(image, question)
            semantic_slot = slot
            if task == BINARY:
                meaning = options[ord(answer) - ord("A")].strip().lower().rstrip(".")
                if meaning not in ("yes", "no"):
                    raise ValueError(f"Cannot read semantic Anomaly Detection answer for {qid}")
                semantic_slot = int(meaning == "yes")
            fixed[i, slot, 0] += 1
            strict[i, slot, 0] += 1
            semantic[i, semantic_slot, 0] += 1
            primary_correct = []
            for arm_idx, arm in enumerate(arms, 1):
                arm_predictions = predictions[arm]
                raw = arm_predictions.get(qid)
                parsed = parse_fixed(raw, options)
                is_correct = answer == parsed
                primary_correct.append(is_correct)
                fixed[i, slot, arm_idx] += is_correct
                strict[i, slot, arm_idx] += answer == parse_strict(raw, options)
                semantic[i, semantic_slot, arm_idx] += is_correct
                if qid in arm_predictions:
                    old = parse_legacy(raw, options)
                    legacy[arm].append((source, task, slot, answer, old))
                    state = "invalid" if parsed is None else "correct" if is_correct else "wrong"
                else:
                    state = "missing"
                status[arm][(source, task)][state] += 1

            base_hit = primary_correct[baseline_idx]
            for arm, hit in zip(arms, primary_correct):
                if arm == baseline:
                    continue
                for scope in [("overall", "all"), ("overall", task), (source, "all"), (source, task),
                              (f"{source}/{category}", "all"), (f"{source}/{category}", task)]:
                    record_transitions(transitions[arm][scope], base_hit, hit)

    normal = np.array([image["status"] == "normal" for image in images], dtype=bool)
    endpoints, task_presence, task_correct = joint_inputs(fixed, normal)
    source_indices = {"pooled": slice(None)}
    for (source, _), idxs in strata.items():
        source_indices.setdefault(source, []).extend(idxs)
    for arm_idx, arm in enumerate(arms, 1):
        if arm == baseline:
            continue
        for end, metric in enumerate(JOINT_ENDPOINTS):
            for i in np.flatnonzero(endpoints[:, end, 0]):
                image = images[i]
                source = image["source"]
                category = image["category"]
                base_hit = bool(endpoints[i, end, baseline_idx + 1])
                arm_hit = bool(endpoints[i, end, arm_idx])
                for scope in ("overall", source, f"{source}/{category}"):
                    record_transitions(transitions[arm][(scope, metric)], base_hit, arm_hit)

    per_arm = {}
    for arm_idx, arm in enumerate(arms, 1):
        methods = {}
        for name, table in (("fixed_denominator", fixed), ("strict_letter", strict), ("semantic_detection_strata", semantic)):
            methods[name] = report_arm(*sum_by_source(table[:, :, [0, arm_idx]], strata))
        methods["pinned_helper_audit"] = legacy_score(legacy[arm])
        methods["image_joint_correctness"] = report_joint(
            source_indices, endpoints, task_presence, task_correct, arm_idx,
        )
        methods["coverage_by_source_task"] = {
            source: {
                task: {
                    key: status[arm][(source, task)][key]
                    for key in ("correct", "wrong", "invalid", "missing")
                }
                for task in TASKS
            }
            for source in SOURCES
        }
        methods["coverage"] = {
            key: sum(group[key] for group in status[arm].values())
            for key in ("correct", "wrong", "invalid", "missing")
        }
        per_arm[arm] = methods

    return {
        "metrics": per_arm,
        "baseline": baseline,
        "compare_correctness_transitions": {
            arm: {
                scope: {
                    task: finalize_transitions(record)
                    for (record_scope, task), record in groups.items() if record_scope == scope
                }
                for scope in dict.fromkeys(key[0] for key in groups)
            }
            for arm, groups in transitions.items()
        },
        "paired_bootstrap": {
            "resamples": repeats,
            "seed": seed,
            "unit": "original benchmark query image",
            "strata": ["normalized benchmark source", "category"],
            **stratified_bootstrap(
                np.concatenate([fixed, endpoints], axis=1), strata, arms, baseline_idx, repeats, seed,
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--arm", required=True, nargs="+", action="append", metavar="LABEL_OR_SHARD")
    parser.add_argument("--baseline", default="Full")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.resamples < 1:
        parser.error("--resamples must be positive")

    images, questions, strata = load_manifest(args.manifest)
    predictions = {}
    evidence = {}
    for label, *files in args.arm:
        if not files or label in predictions:
            parser.error(f"Each arm needs a unique label and one or more shards: {label}")
        paths = [Path(file) for file in files]
        evidence[label] = [{"path": str(path.resolve()), "sha256": sha256(path)} for path in paths]
        predictions[label] = load_predictions(paths, questions)
    if args.baseline not in predictions:
        parser.error(f"No arm named {args.baseline!r}")
    report = {
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256(args.manifest),
        "question_count": len(questions),
        "image_count": len(images),
        "predictions": evidence,
        **evaluate(images, strata, predictions, args.baseline, args.resamples, args.seed),
    }
    with atomic_writer(args.output) as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
