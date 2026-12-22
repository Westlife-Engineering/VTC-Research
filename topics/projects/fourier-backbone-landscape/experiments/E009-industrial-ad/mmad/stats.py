"""Score the eleven frozen E009 MMAD arms from ordered JSONL evidence."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import re
from string import ascii_uppercase
from tempfile import NamedTemporaryFile

import numpy as np


if __package__:
    from .data import E001_COMMIT, SOURCES, TASKS, parse as parse_fixed
else:
    from data import E001_COMMIT, SOURCES, TASKS, parse as parse_fixed
AVERAGE = "MMAD three-task mean"
ENDPOINTS = (*TASKS, AVERAGE)
ARM_NAMES = ("Z-V", "O-V", "Z-F", "O-F", "C-F", "Z-D", "O-D", "C-D", "Z-S", "O-S", "C-S")
PARSERS = ("fixed", "strict_letter")
METHODS = {"V": "Vanilla", "F": "Fourier-0.67", "D": "DivPrune", "S": "VisionSelector"}
EXPECTED_SOURCE_SLOTS = {
    "MVTec-AD": (465, 1226, 1205, 1193),
    "MVTec-LOCO": (573, 992, 982, 982),
    "VisA": (943, 1198, 1190, 1197),
    "GoodsAD": (1269, 1631, 1311, 1506),
}
EXPECTED_IMAGES = dict(zip(SOURCES, (1691, 1566, 2141, 2928)))
REPS = 2000
SEED = 42
ORDINAL_RE = re.compile(r"#q([0-9]{3})$")
CONTRASTS = (
    *(("O-Z", f"O-{method}", f"Z-{method}") for method in "VFDS"),
    *(("C-O", f"C-{method}", f"O-{method}") for method in "FDS"),
    *(("Z vs Vanilla", f"Z-{method}", "Z-V") for method in "FDS"),
    *(("O vs Vanilla", f"O-{method}", "O-V") for method in "FDS"),
    *(("C vs Z-V", f"C-{method}", "Z-V") for method in "FDS"),
)


@dataclass
class Manifest:
    rows: list
    questions: list
    image_index: np.ndarray
    slots: np.ndarray
    source_index: np.ndarray
    tasks: tuple = TASKS


@dataclass
class Predictions:
    correct: np.ndarray
    invalid: np.ndarray
    coverage: dict


def jsonl(path):
    def unique_pairs(pairs):
        record = {}
        for key, value in pairs:
            if key in record:
                raise ValueError(f"duplicate key {key}")
            record[key] = value
        return record

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line, text in enumerate(handle, 1):
            try:
                record = json.loads(text, object_pairs_hook=unique_pairs)
                if not isinstance(record, dict):
                    raise ValueError("expected JSON object")
            except ValueError as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
            yield record


def checksum(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def option_letters(options):
    return ascii_uppercase[:len(options)]


def parse_strict(raw, options):
    """E001 score.py parse_strict, which accepts exactly one offered letter."""
    letter = raw.strip() if raw is not None else ""
    return letter if len(letter) == 1 and letter in option_letters(options) else None


def tokens(arm):
    regime, method = arm.split("-")
    reference = {"Z": 0, "O": 576, "C": 256}[regime]
    query = 576 if method == "V" else 256
    return dict(reference_tokens=reference, query_tokens=query, total_tokens=reference + query)


def load_manifest(path, *, locked=True, tasks=TASKS, slots_by_source=EXPECTED_SOURCE_SLOTS,
                  image_counts_by_source=EXPECTED_IMAGES):
    images = list(jsonl(path))
    seen_images = set()
    questions, image_index, slots, source_index = [], [], [], []
    source_images = Counter()
    source_slots = Counter()
    extra_detection = 0
    for index, image in enumerate(images):
        image_id = image["id"]
        parts = image_id.split("/")
        source = "MVTec-AD" if parts[0] == "DS-MVTec" else parts[0]
        status = "normal" if "good" in image_id else "abnormal"
        if (len(parts) < 3 or image_id in seen_images or source not in SOURCES
                or image["source"] != source or image["category"] != parts[1] or image["status"] != status):
            raise ValueError(f"Invalid or duplicate image identity: {image_id}")
        seen_images.add(image_id)
        source_images[source] += 1
        last_ordinal = 0
        for question in image["questions"]:
            qid = question["id"]
            options = question["options"]
            match = ORDINAL_RE.search(qid)
            if (match is None or qid[:match.start()] != image_id
                    or int(match[1]) <= last_ordinal or question["task"] not in tasks
                    or not isinstance(options, list) or not 2 <= len(options) <= 26
                    or not all(isinstance(option, str) and option for option in options)
                    or question["answer"] not in tuple(option_letters(options))):
                raise ValueError(f"Invalid or duplicate question: {qid}")
            last_ordinal = int(match[1])
            task = tasks.index(question["task"])
            slot = int(status == "abnormal") if task == 0 else task + 1
            questions.append(question)
            image_index.append(index)
            source_index.append(SOURCES.index(source))
            slots.append(slot)
            source_slots[source, slot] += 1
            extra_detection += task == 0 and len(options) > 2
    if not questions:
        raise ValueError("MMAD manifest has no selected questions")
    observed = {source: tuple(source_slots[source, slot] for slot in range(len(tasks)+1)) for source in SOURCES}
    if locked and (observed != slots_by_source or dict(source_images) != image_counts_by_source
                   or extra_detection != 27):
        raise ValueError(f"Manifest differs from locked MMAD image/slot counts: {source_images}, "
                         f"{observed}, {extra_detection} detection questions with extra options")
    return Manifest(images, questions, np.array(image_index), np.array(slots), np.array(source_index), tasks)


def load_predictions(manifest, directory):
    n = len(manifest.questions)
    index = {question["id"]: i for i, question in enumerate(manifest.questions)}
    correct = np.zeros((n, len(PARSERS), len(ARM_NAMES)), dtype=bool)
    invalid = np.zeros_like(correct)
    coverage = {}
    for arm_index, arm in enumerate(ARM_NAMES):
        path = directory / f"{arm}.jsonl"
        present = np.zeros(n, dtype=bool)
        previous = -1
        if path.is_file():
            for record in jsonl(path):
                qid = record["id"]
                if qid not in index:
                    raise ValueError(f"{path}: unknown prediction {qid}")
                row = index[qid]
                original_image = manifest.rows[manifest.image_index[row]]["id"]
                if row <= previous or record["image_id"] != original_image:
                    raise ValueError(f"{path}: duplicate, out-of-order or image-misaligned prediction {qid}")
                previous = row
                present[row] = True
                raw = record["raw_response"]
                if raw is not None and not isinstance(raw, str):
                    raise ValueError(f"{path}: invalid raw_response for {qid}")
                question = manifest.questions[row]
                fixed = parse_fixed(raw, question["options"])
                if record["parsed"] != fixed:
                    raise ValueError(f"{path}: saved parse disagrees with E001 parser for {qid}")
                strict = parse_strict(raw, question["options"])
                for parser, letter in enumerate((fixed, strict)):
                    correct[row, parser, arm_index] = letter == question["answer"]
                    invalid[row, parser, arm_index] = letter is None
        missing = [manifest.questions[row]["id"] for row in np.flatnonzero(~present)]
        coverage[arm] = dict(
            path=str(path.resolve()), sha256=checksum(path) if path.is_file() else None,
            expected=n, present=n - len(missing), missing_count=len(missing), missing_ids=missing,
        )
    return Predictions(correct, invalid, coverage)


def image_counts(manifest, predictions):
    """Pack per-image slot denominators and arm/parser numerators for joint draws."""
    counts = np.zeros((len(manifest.rows), len(manifest.tasks)+1, 1 + len(PARSERS) * len(ARM_NAMES)), dtype=np.int32)
    key = (manifest.image_index, manifest.slots)
    np.add.at(counts[:, :, 0], key, 1)
    np.add.at(counts[:, :, 1:], key, predictions.correct.reshape(len(manifest.questions), -1))
    return counts


def bootstrap_points(manifest, predictions, repetitions=REPS, seed=SEED):
    counts = image_counts(manifest, predictions)
    groups = defaultdict(list)
    for index, image in enumerate(manifest.rows):
        groups[image["source"], image["category"], image["status"]].append(index)

    result = np.zeros((repetitions + 1, len(SOURCES), *counts.shape[1:]), dtype=np.int64)
    rng = np.random.RandomState(seed)
    for (source, _, _), indices in sorted(groups.items()):
        block = counts[indices]
        n = len(indices)
        source_rows = result[:, SOURCES.index(source)]
        source_rows[0] += block.sum(axis=0)
        for start in range(1, repetitions + 1, 64):
            end = min(start + 64, repetitions + 1)
            draw = rng.randint(0, n, size=(end - start, n))
            source_rows[start:end] += block[draw].sum(axis=1)

    denominator = result[..., :1]
    rates = np.full(result[..., 1:].shape, np.nan)
    np.divide(100 * result[..., 1:], denominator, out=rates, where=denominator > 0)
    detection = rates[..., :2, :].mean(axis=-2, keepdims=True)
    scores = np.concatenate((detection, rates[..., 2:, :]), axis=-2)
    scores = np.concatenate((scores, scores.mean(axis=-2, keepdims=True)), axis=-2)
    # Source averaging requires all four values on each resample.
    macro = scores.mean(axis=1, keepdims=True)
    scores = np.concatenate((macro, scores), axis=1)
    return scores.reshape(*scores.shape[:-1], len(PARSERS), len(ARM_NAMES))


def interval(values):
    finite_draws = values[1:][np.isfinite(values[1:])]
    lo, hi = np.percentile(finite_draws, (2.5, 97.5)) if len(finite_draws) else (None, None)
    return dict(
        estimate=float(values[0]) if np.isfinite(values[0]) else None,
        ci95_low=float(lo) if lo is not None else None, ci95_high=float(hi) if hi is not None else None,
        valid_resamples=len(finite_draws), resamples=len(values) - 1,
    )


def score_tables(manifest, predictions, repetitions=REPS, seed=SEED, *,
                 contrasts=CONTRASTS, average=AVERAGE, columns=None):
    endpoints = (*manifest.tasks, average)
    if columns is None:
        columns = ("detection_pct", "classification_pct", "localization_pct", "three_task_mean_pct")
    assert len(columns) == len(endpoints)
    missing_arms = [arm for arm, item in predictions.coverage.items() if item["missing_count"]]
    if missing_arms:
        raise ValueError(f"Incomplete evidence for {', '.join(missing_arms)}")
    scores = bootstrap_points(manifest, predictions, repetitions, seed)
    tables = defaultdict(list)
    slot_mask = {task: (manifest.slots < 2 if i == 0 else manifest.slots == i+1)
                 for i, task in enumerate(manifest.tasks)}
    slot_mask[average] = np.ones(len(manifest.questions), dtype=bool)
    extra = np.array([len(q["options"]) > 2 for q in manifest.questions]) & slot_mask[TASKS[0]]

    for scope_index, source in enumerate(("ALL", *SOURCES)):
        sourcing = (slot_mask[average] if source == "ALL" else manifest.source_index == scope_index - 1)
        for parser_index, parser in enumerate(PARSERS):
            hit = predictions.correct[:, parser_index, :]
            invalid = predictions.invalid[:, parser_index, :]
            for arm_index, arm in enumerate(ARM_NAMES):
                if scope_index == 0:
                    summary = "main_results" if parser == "fixed" else "strict/main_results"
                    tables[summary].append(dict(
                        arm=arm, method=METHODS[arm[-1]], **tokens(arm),
                        **{col: float(scores[0, 0, i, parser_index, arm_index])
                           for i, col in enumerate(columns)},
                        questions=int(sourcing.sum()), correct=int(hit[:, arm_index].sum()),
                        invalid=int(invalid[:, arm_index].sum()),
                    ))
                for task_index, task in enumerate(endpoints):
                    included = sourcing & slot_mask[task]
                    draws = scores[:, scope_index, task_index, parser_index, arm_index]
                    row = dict(
                        source=source, parser=parser, arm=arm, task=task, unit="percent",
                        n=int(included.sum()), correct=int((included & hit[:, arm_index]).sum()),
                        invalid=int((included & invalid[:, arm_index]).sum()),
                        **interval(draws), seed=seed,
                    )
                    if task == TASKS[0]:
                        for slot, status in enumerate(("normal", "abnormal")):
                            status_rows = included & (manifest.slots == slot)
                            row[f"{status}_n"] = int(status_rows.sum())
                            row[f"{status}_correct"] = int((status_rows & hit[:, arm_index]).sum())
                            row[f"{status}_invalid"] = int((status_rows & invalid[:, arm_index]).sum())
                        row["extra_options_n"] = int((included & extra).sum())
                    tables["task_results"].append(row)

            for family, candidate, reference in contrasts:
                c, r = (ARM_NAMES.index(arm) for arm in (candidate, reference))
                candidate_hit = hit[:, c]
                reference_hit = hit[:, r]
                for task_index, task in enumerate(endpoints):
                    included = sourcing & slot_mask[task]
                    both = int((included & candidate_hit & reference_hit).sum())
                    wins = int((included & candidate_hit & ~reference_hit).sum())
                    losses = int((included & ~candidate_hit & reference_hit).sum())
                    n = int(included.sum())
                    if wins - losses != ((candidate_hit & included).sum() - (reference_hit & included).sum()):
                        raise ValueError("paired correct counts do not reconcile")
                    task_draws = scores[:, scope_index, task_index, parser_index]
                    difference = task_draws[:, c] - task_draws[:, r]
                    tables["paired_comparison"].append(dict(
                        source=source, parser=parser, comparison=family, candidate=candidate,
                        reference=reference, task=task, n=n,
                        both_correct=both, wrong_to_right=wins, right_to_wrong=losses,
                        both_wrong=n - both - wins - losses, net_correct=wins - losses,
                        reference_correct=both + losses, candidate_correct=both + wins,
                        unit="percentage_points", **interval(difference), seed=seed,
                    ))
    return tables


@contextmanager
def atomic_text(path):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                            prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            yield handle
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, payload):
    with atomic_text(path) as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def write_csvs(directory, tables):
    for name, rows in tables.items():
        fields = list(dict.fromkeys(key for row in rows for key in row))
        target = directory / f"{name}.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        with atomic_text(target) as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def display_rate(value):
    return f"{value:.2f}" if value is not None and np.isfinite(value) else "NA"


def markdown_table(header, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in (header, ["---"] * len(header), *rows)
    ) + "\n"


def write_markdown(directory, tables):
    acronym = dict(zip(ENDPOINTS, ("异常判别", "缺陷分类", "缺陷定位", "三任务均分")))
    task_rows = {
        (row["source"], row["arm"], row["task"]): row
        for row in tables["task_results"] if row["parser"] == "fixed"
    }
    sensitivity = [
        row for row in tables["task_results"] if row["source"] == "ALL" and row["parser"] == "strict_letter"
    ]
    pair_rows = [row for row in tables["paired_comparison"] if row["source"] == "ALL"
                 and row["parser"] == "fixed"]
    main_rows = [
        (r["arm"], r["reference_tokens"], r["query_tokens"], r["total_tokens"],
         *(display_rate(r[k]) for k in ("detection_pct", "classification_pct", "localization_pct",
                                         "three_task_mean_pct")),
         r["correct"], r["invalid"], r["questions"])
        for r in tables["main_results"]
    ]
    with atomic_text(directory / "tables.md") as handle:
        handle.write("# E009 MMAD 三任务统计表\n\n")
        handle.write("分数单位为百分比。异常判别在每个来源等权平均正常和异常组正确率，"
                     "分类与定位在各来源按题计分。每项等权平均四来源。"
                     "三任务均分等权平均三项。答对数和无效数按原题计。\n\n")
        handle.write(markdown_table(
            ("配置", "参考行", "待检行", "合计行", *acronym.values(), "答对", "无效", "题数"),
            main_rows,
        ))
        for source in SOURCES:
            handle.write(f"\n## {source}\n\n")
            handle.write(markdown_table(
                ("配置", *acronym.values(), "答对", "无效", "题数"),
                [(arm, *(display_rate(task_rows[source, arm, metric]["estimate"]) for metric in ENDPOINTS),
                  *(task_rows[source, arm, AVERAGE][count] for count in ("correct", "invalid", "n")))
                 for arm in ARM_NAMES],
            ))
        handle.write("\n## 配对差值\n\n先列待比较配置，减去参照配置。区间来自按"
                     "来源、产品和路径正常状态分层、以待检图为簇的 2,000 次成对重抽。"
                     "改对与改错是逐题原始计数，百分点差仍使用来源等权计分。"
                     "同一参考图可能用于多个待检图，这类相关性未纳入重抽。"
                     "C 对 Z-V 比较两个压缩图与一个完整图，图数和视觉计算不同。"
                     "Fourier 使用微调权重。\n\n")
        handle.write(markdown_table(
            ("比较", "配置", "参照", "任务", "题数", "改对", "改错", "净增", "差值（pp）",
             "95% 区间（pp）"),
            [(r["comparison"], r["candidate"], r["reference"], acronym[r["task"]], r["n"],
              r["wrong_to_right"], r["right_to_wrong"], r["net_correct"],
              display_rate(r["estimate"]), f"[{display_rate(r['ci95_low'])}, {display_rate(r['ci95_high'])}]")
             for r in pair_rows],
        ))
        handle.write("\n## 单字母敏感性\n\n去首尾空白后只接受一个有效选项字母。各列按"
                     "主解析、单字母解析的顺序列出分数与无效数。\n\n")
        strict_rows = {(row["arm"], row["task"]): row for row in sensitivity}
        handle.write(markdown_table(
            ("配置", *acronym.values(), "无效总数"),
            [(arm, *(f"{display_rate(task_rows['ALL', arm, task]['estimate'])} / "
                     f"{display_rate(strict_rows[arm, task]['estimate'])}" for task in ENDPOINTS),
              f"{task_rows['ALL', arm, AVERAGE]['invalid']} / {strict_rows[arm, AVERAGE]['invalid']}")
             for arm in ARM_NAMES],
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True, help="Directory of named arm JSONL files")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--coverage-only", action="store_true",
                        help="Write raw coverage including missing IDs, for an incomplete run")
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    predictions = load_predictions(manifest, args.pred_dir)
    evidence = dict(
        manifest=dict(path=str(args.manifest.resolve()), sha256=checksum(args.manifest),
                      images=len(manifest.rows), questions=len(manifest.questions)),
        scorer=dict(path="mmad/stats.py", sha256=checksum(Path(__file__)), e001_revision=E001_COMMIT),
        arms=predictions.coverage,
        bootstrap=dict(repetitions=REPS, seed=SEED, cluster="query image",
                       strata=["source", "product category", "path-based normal or abnormal"]),
    )
    if args.coverage_only:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.out_dir / "coverage.json", evidence)
        return

    tables = score_tables(manifest, predictions)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csvs(args.out_dir, tables)
    write_markdown(args.out_dir, tables)
    # Write as the final artifact so the receipt identifies a completed reduction.
    write_json(args.out_dir / "evidence.json", evidence)


if __name__ == "__main__":
    main()
