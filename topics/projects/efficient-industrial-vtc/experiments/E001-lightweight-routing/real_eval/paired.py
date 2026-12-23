"""Aggregate locked E001 questions and preserve the sampling units of their comparisons."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import io
from functools import lru_cache
import math
from pathlib import Path
import tempfile

import numpy as np

from ivt.estimates import ci, cluster_counts
from ivt.spec import put, sha

from . import scoring
from .scoring import ARMS, CORE_ARMS, EDGES, RULES, SMALL_GAP, parse, require
from .stimuli import LABELS, unique


SCOPES = ("quick", "rest", "design")
BOOTSTRAPS = 2_000
FILE_LIMIT = 1_000_000
MAIN_RULES = ("generated", "common", "zero")
VISIBILITY = ("visible", "normal", "invisible")
CTRL_VARIANTS = ("text-only", "swapped-image", "reordered-options")
IDENTITY_FIELDS = ("visual_hash", "input_hash", "pre_position_hash", "position_hash", "grid",
                   "n", "k", "selected_sha", "selected", "option_ids")


@dataclass(frozen=True)
class Question:
    id: str
    view: str
    category: str
    piece: str
    pair: str
    camera: str
    visibility: str
    area: str | None
    kind: str
    truth: str
    semantic: str
    options: dict


@dataclass(frozen=True)
class Control:
    truth: str
    options: dict
    input_visibility: str


@dataclass(frozen=True)
class Reading:
    row: dict
    generated: str | None
    period: str | None
    common: str | None
    zero: str | None

    @classmethod
    def from_row(cls, row, threshold):
        binary = row["kind"] == "binary"
        common = ("Yes" if row["s"] > threshold else "No") if binary else None
        zero = ("Yes" if row["s"] > 0 else "No") if binary else None
        return cls(row, parse(row), parse(row, period=True), common, zero)


def roster(cohort):
    image_rows = unique(cohort.rows("design_images"), lambda row: row["view_id"])
    pairs = {}
    for row in cohort.rows("design_pairs"):
        for tag in ("visible", "normal"):
            view = row[tag + "_view_id"]
            image = image_rows[view]
            require(view not in pairs and image["group_id"] == row[tag + "_group_id"]
                    and image["visibility"] == tag and image["category"] == row["category"]
                    and image["camera"] == row["camera"], "Invalid locked design pairing")
            pairs[view] = (row["pair_id"], row["visible_area_bin"])
    require(set(pairs) == set(image_rows), "Every design view must have a registered pair")
    questions = {}
    by_view_kind = {}
    for row in cohort.rows("questions"):
        qid, view, kind = row["question_id"], row["view_id"], row["kind"]
        image = image_rows[view]
        stim = cohort.base_q[qid]
        area, visibility = image["area_bin"], image["visibility"]
        if visibility == "visible":
            require(area == ("tiny" if image["mask_pixels"] * 400 < image["height"] * image["width"] else "larger")
                    and area == pairs[view][1], "Invalid frozen defect-area slice")
        options = {letter: letter for letter in LABELS["binary"]} if kind == "binary" else row["option_ids"]
        require(qid not in questions and image["native_image"] == stim.native_image
                and row["prompt"] == stim.prompt and kind == stim.kind
                and set(options) == set(LABELS[kind]) and len(set(options.values())) == len(options)
                and options[row["answer"]] == row["semantic_answer"],
                "Frozen answer does not identify the original question")
        questions[qid] = Question(qid, view, image["category"], image["group_id"], pairs[view][0],
                                  image["camera"], visibility, area, kind, row["answer"],
                                  row["semantic_answer"], options)
        require((view, kind) not in by_view_kind, "Duplicate question kind for one view")
        by_view_kind[view, kind] = questions[qid]
    require(questions.keys() == cohort.base_q.keys(), "Missing or extra frozen original answers")
    control_requests = {(r.question_id, r.variant): r for requests in cohort.batches["control"].values()
                        for r in requests}
    controls = {}
    for row in cohort.rows("controls"):
        qid, variant = row["question_id"], row["variant"]
        key = qid, variant
        q = questions[qid]
        options = row.get("option_ids", q.options)
        stim = control_requests[key]
        require(key not in controls and variant in CTRL_VARIANTS
                and row["source_view_id"] == q.view and row["kind"] == q.kind
                and row["native_image"] == stim.native_image and row["prompt"] == stim.prompt
                and options.keys() == q.options.keys() and set(options.values()) == set(q.options.values())
                and row["answer"] in options, "Incorrect frozen control answer mapping")
        target = row["input_view_id"]
        require((image_rows[target]["native_image"] if target else None) == stim.native_image,
                "Control input and answer refer to different views")
        input_visibility = image_rows[target]["visibility"] if target else "no-image"
        if variant == "swapped-image":
            require(target != q.view and pairs[target][0] == q.pair and row["answer"] != q.truth
                    and options == q.options and options[row["answer"]] == by_view_kind[target, q.kind].semantic,
                    "Swap must replace the image with its paired counter-answer")
        elif variant == "reordered-options":
            require(target == q.view and row["answer"] != q.truth and options[row["answer"]] == q.semantic,
                    "Reordering must change the correct letter and preserve the correct concept")
        else:
            require(target is None and row["answer"] == q.truth, "Invalid text-only control")
        controls[key] = Control(row["answer"], options, input_visibility)
    require(controls.keys() == control_requests.keys(), "Missing or extra frozen control answers")

    quick_images = set(cohort.keys["quick"])
    quick = {q for q in questions if cohort.base_q[q].native_image in quick_images}
    design = set(questions)
    return questions, controls, {"quick": quick, "rest": design - quick, "design": design}


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def mean(values):
    values = [v for v in values if v is not None]
    return math.fsum(values) / len(values) if values else None


def matched_slices(ids, questions):
    result = defaultdict(list)
    for key in sorted(ids):
        q = questions[key]
        for name in ("all", q.visibility, f"visible-{q.area}" if q.area else None):
            if name:
                result[q.kind, name].append(key)
    return result


def by_category(ids, questions):
    groups = defaultdict(list)
    for key in ids:
        groups[questions[key].category].append(key)
    return groups


@lru_cache(maxsize=256)
def bootstrap_weights(units):
    return cluster_counts(tuple(category for category, _ in units), repeats=BOOTSTRAPS)


def paired_transition(ids, questions, before, after, *, swap=False):
    if not ids:
        return dict(n=0, pieces=0, categories=0, bootstrap_draws=0)
    cluster = lambda key: (questions[key].category, questions[key].pair if swap else questions[key].piece)
    aggregates = defaultdict(lambda: [0, 0])
    n_before = n_after = gain = loss = 0
    for key in ids:
        a, b = bool(before(key)), bool(after(key))
        n_before += a
        n_after += b
        gain += not a and b
        loss += a and not b
        unit = aggregates[cluster(key)]
        unit[0] += b - a
        unit[1] += 1
    units = tuple(sorted(aggregates))
    values = np.asarray([aggregates[unit] for unit in units], dtype=np.int32)
    strata = Counter(category for category, _ in units)
    acceptable = any(n > 1 for n in strata.values())
    bounds = (None, None)
    if acceptable:
        total = bootstrap_weights(units) @ values
        bounds = ci(total[:, 0] / total[:, 1])
    return dict(n=len(ids), pieces=len({questions[q].piece for q in ids}), clusters=len(units),
                categories=len(strata), before=n_before, after=n_after, wrong_to_right=gain, right_to_wrong=loss,
                both_right=n_before-loss, both_wrong=len(ids)-n_before-gain, net=gain-loss,
                retained=rate(n_before-loss, n_before), delta_pp=100 * (gain-loss) / len(ids),
                lo_pp=None if bounds[0] is None else 100 * bounds[0],
                hi_pp=None if bounds[1] is None else 100 * bounds[1],
                bootstrap_draws=BOOTSTRAPS if acceptable else 0)


def margin(q, record):
    logits = record.row["option_logits"]
    index = LABELS[q.kind].index(q.truth)
    return logits[index] - max(x for i, x in enumerate(logits) if i != index)


def accuracy(ids, questions, readings, rule):
    guesses = [getattr(readings[key], rule) for key in ids]
    correct = sum(pred == questions[key].truth for key, pred in zip(ids, guesses, strict=True))
    stats = dict(n=len(ids), correct=correct, invalid=guesses.count(None), accuracy=rate(correct, len(ids)))
    if ids and questions[ids[0]].kind != "binary":
        no_visible_defect = sum(questions[key].options.get(pred) == "no-visible-defect"
                                for key, pred in zip(ids, guesses, strict=True))
        stats.update(no_visible_defect=no_visible_defect,
                     defect_concept=len(ids)-stats["invalid"]-no_visible_defect)
    return stats


def score_summary(ids, questions, readings, threshold, band):
    rows = [readings[key].row for key in ids]
    gaps = [sorted(row["option_logits"])[-2:] for row in rows]
    scores = [r["s"] for r in rows] if rows[0]["kind"] == "binary" else []
    ns, ks, lengths = ([r[key] for r in rows] for key in ("n", "k", "nt"))
    return dict(pieces=len({questions[key].piece for key in ids}),
                n_min=min(ns), n_max=max(ns), k_min=min(ks), k_max=max(ks),
                keep_min=min(k / n for n, k in zip(ns, ks, strict=True)),
                keep_max=max(k / n for n, k in zip(ns, ks, strict=True)),
                ids_median=float(np.median(lengths)), ids_max=max(lengths),
                limit_count=sum(row["stop"] == "limit" for row in rows),
                mean_margin=mean(margin(questions[key], readings[key]) for key in ids),
                option_ties=sum(a == b for a, b in gaps), option_near_ties=sum(b-a <= SMALL_GAP for a, b in gaps),
                equal_zero=sum(s == 0 for s in scores) if scores else None,
                near_zero=sum(abs(s) <= SMALL_GAP for s in scores) if scores else None,
                equal_cut=sum(s == threshold for s in scores) if scores else None,
                near_cut=sum(abs(s-threshold) <= SMALL_GAP for s in scores) if scores else None,
                in_repeat_band=sum(abs(s-threshold) <= band for s in scores) if scores else None)


def ranking(ids, questions, readings):
    by_score = defaultdict(lambda: [0, 0])
    positives = 0
    for key in ids:
        s = readings[key].row["s"]
        positive = questions[key].truth == "Yes"
        positives += positive
        by_score[s][int(positive)] += 1
    false_count = true_count = concordant = 0
    ap = 0.0
    for s in sorted(by_score, reverse=True):
        false, true = by_score[s]
        concordant += false * (true_count + 0.5 * true)
        false_count += false
        true_count += true
        ap += true * true_count / (true_count + false_count)
    scores = [readings[key].row["s"] for key in ids]
    return dict(n=len(ids), positives=positives, negatives=len(ids)-positives,
                min_s=min(scores), mean_s=mean(scores), median_s=float(np.median(scores)), max_s=max(scores),
                auroc=rate(concordant, positives * false_count),
                ap=rate(ap, positives) if false_count else None)


def binary_counts(ids, questions, readings, rule):
    counts = Counter((questions[key].truth, getattr(readings[key], rule)) for key in ids)
    tp, fp, fn, tn = (counts[pair] for pair in (("Yes", "Yes"), ("No", "Yes"), ("Yes", "No"), ("No", "No")))
    missing_pos, missing_neg = counts["Yes", None], counts["No", None]
    positive, negative = tp+fn+missing_pos, tn+fp+missing_neg
    tpr, tnr = rate(tp, positive), rate(tn, negative)
    return dict(n=len(ids), positives=positive, negatives=negative, tp=tp, fn=fn, fp=fp, tn=tn,
                invalid_positive=missing_pos, invalid_negative=missing_neg,
                tpr=tpr, fpr=rate(fp, negative), tnr=tnr,
                balanced_accuracy=mean((tpr, tnr)) if positive and negative else None)


def attach_macro(summary, categories, metrics):
    summary["categories"] = len(categories)
    for metric in metrics:
        values = [counts[metric] for counts in categories if counts[metric] is not None]
        summary["macro_" + metric] = mean(values)
        summary["macro_" + metric + "_categories"] = len(values)


def arrangements(answers, questions):
    original, controls = defaultdict(dict), defaultdict(dict)
    for (qid, variant, edge, arm, proj), reading in answers.items():
        if variant == "original":
            original[edge, arm, proj][qid] = reading
        else:
            controls[variant][qid] = reading
    signatures = {}
    for (edge, arm, proj), answers in original.items():
        for key, reading in answers.items():
            row = reading.row
            image = questions[key].view
            signature = row["visual_hash"], row["selected_sha"], tuple(row["selected"] or ()), row["n"], row["k"]
            ident = edge, arm, proj, image
            require(signatures.setdefault(ident, signature) == signature,
                    "Same image and arm changed visual selection between questions")
    return original, controls


def coverage_status(actual, expected):
    return "complete" if actual == expected else "partial" if actual else "missing"


def write_table(directory, name, rows):
    """Keep the exact CSV size below one megabyte, splitting oversized tables."""
    if not rows:
        return []
    fields = list(dict.fromkeys(field for row in rows for field in row))
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")

    def encode(row):
        buffer.seek(0)
        buffer.truncate()
        writer.writerow(row)
        return buffer.getvalue().encode("utf-8")

    header = encode(fields)
    chunks, current = [], bytearray(header)
    for row in rows:
        values = [row.get(key) for key in fields]
        line = encode(format(value, ".9g") if isinstance(value, float) else value for value in values)
        require(len(header) + len(line) < FILE_LIMIT, f"One row exceeds the {name} size limit")
        if len(current) + len(line) >= FILE_LIMIT:
            chunks.append(current)
            current = bytearray(header)
        current.extend(line)
    chunks.append(current)
    filenames = []
    for i, chunk in enumerate(chunks, 1):
        filename = f"{name}.csv" if len(chunks) == 1 else f"{name}.{i:03d}.csv"
        (directory / filename).write_bytes(chunk)
        filenames.append(filename)
    return filenames


def quality_tables(tables, label, readings, expected, questions, threshold, band):
    expected_slices = matched_slices(expected, questions)
    for (kind, slice_name), ids in matched_slices(readings, questions).items():
        expected_ids = expected_slices[kind, slice_name]
        subgroups, target_groups = by_category(ids, questions), by_category(expected_ids, questions)
        keys = dict(label, kind=kind, slice=slice_name)
        for rule in RULES if kind == "binary" else RULES[:2]:
            stats = accuracy(ids, questions, readings, rule)
            parts, bin_parts = [], []
            for category, group in sorted(subgroups.items()):
                per_class = dict(keys, rule=rule, category=category, expected=len(target_groups[category]),
                                 **accuracy(group, questions, readings, rule))
                parts.append(per_class)
                tables["quality-by-category"].append(per_class)
                if kind == "binary":
                    per_binary = dict(keys, rule=rule, category=category, expected=len(target_groups[category]),
                                      **binary_counts(group, questions, readings, rule))
                    bin_parts.append(per_binary)
                    tables["binary-by-category"].append(per_binary)
            summary = dict(keys, rule=rule, expected=len(expected_ids), **stats)
            summary.update(score_summary(ids, questions, readings, threshold, band))
            attach_macro(summary, parts, ("accuracy",))
            if kind != "binary":
                semantics = defaultdict(list)
                for key in ids:
                    semantics[questions[key].semantic].append(key)
                label_stats = [dict(keys, rule=rule, semantic=semantic, **accuracy(group, questions, readings, rule))
                               for semantic, group in sorted(semantics.items())]
                tables["quality-by-semantics"].extend(label_stats)
                summary["macro_semantic_accuracy"] = mean(r["accuracy"] for r in label_stats)
                summary["macro_semantic_classes"] = len(label_stats)
            tables["quality"].append(summary)
            if kind == "binary":
                binary = dict(keys, rule=rule, expected=len(expected_ids), **binary_counts(ids, questions, readings, rule))
                attach_macro(binary, bin_parts, ("tpr", "fpr", "tnr", "balanced_accuracy"))
                tables["binary"].append(binary)
        if kind == "binary":
            rank_table(tables, keys, ids, questions, readings)
        elif slice_name in VISIBILITY:
            counts = Counter()
            for key in ids:
                q, reading = questions[key], readings[key]
                predicted = q.options.get(reading.generated, "invalid")
                counts[q.semantic, predicted] += 1
            for (truth, guess), n in sorted(counts.items()):
                tables["confusion"].append(dict(keys, truth=truth, guess=guess, n=n))
    visible_tiny = {questions[k].pair for k in readings if questions[k].kind == "binary"
                    and questions[k].area == "tiny"}
    normal_pairs = {questions[k].pair for k in readings if questions[k].kind == "binary"
                    and questions[k].visibility == "normal"}
    tiny_pairs = visible_tiny & normal_pairs
    tiny_with_normals = [k for k in sorted(readings) if questions[k].kind == "binary"
                         and questions[k].pair in tiny_pairs]
    if tiny_with_normals:
        rank_table(tables, dict(label, kind="binary", slice="tiny-and-matched-normals"),
                   tiny_with_normals, questions, readings)


def rank_table(tables, keys, ids, questions, readings):
    ranks = [dict(keys, category=category, **ranking(group, questions, readings))
             for category, group in sorted(by_category(ids, questions).items())]
    tables["binary-rank-by-category"].extend(ranks)
    summary = dict(keys, **ranking(ids, questions, readings))
    attach_macro(summary, ranks, ("auroc", "ap"))
    tables["binary-rank"].append(summary)


def compare_arms(tables, label, ref, candidate, expected, questions, threshold, band):
    expected_slices = matched_slices(expected, questions)
    ref_slices, candidate_slices = matched_slices(ref, questions), matched_slices(candidate, questions)
    for (kind, slice_name), ids in matched_slices(ref.keys() & candidate.keys(), questions).items():
        expected_ids = expected_slices[kind, slice_name]
        keys = dict(label, kind=kind, slice=slice_name)
        expected_groups = by_category(expected_ids, questions)
        for rule in MAIN_RULES if kind == "binary" else ("generated",):
            before = lambda key: getattr(ref[key], rule) == questions[key].truth
            after = lambda key: getattr(candidate[key], rule) == questions[key].truth
            stats = paired_transition(ids, questions, before, after)
            tables["paired"].append(dict(keys, rule=rule, expected=len(expected_ids),
                                         ref_available=len(ref_slices[kind, slice_name]),
                                         candidate_available=len(candidate_slices[kind, slice_name]),
                                         **stats))
            for category, group in sorted(by_category(ids, questions).items()):
                tables["paired-by-category"].append(dict(keys, rule=rule, category=category,
                                                          expected=len(expected_groups[category]),
                                                          **paired_transition(group, questions, before, after)))
            if kind == "binary" and slice_name in VISIBILITY:
                alarm_before = lambda key: getattr(ref[key], rule) == "Yes"
                alarm_after = lambda key: getattr(candidate[key], rule) == "Yes"
                alarm = paired_transition(ids, questions, alarm_before, alarm_after)
                alarm["new_yes"] = alarm.pop("wrong_to_right")
                alarm["removed_yes"] = alarm.pop("right_to_wrong")
                alarm["both_yes"] = alarm.pop("both_right")
                alarm["both_other"] = alarm.pop("both_wrong")
                if rule == "common":
                    changed = [key for key in ids if alarm_before(key) != alarm_after(key)]
                    alarm["changed_in_band"] = sum(
                        min(abs(ref[key].row["s"]-threshold), abs(candidate[key].row["s"]-threshold)) <= band
                        for key in changed
                    )
                    alarm["changed_outside_band"] = len(changed) - alarm["changed_in_band"]
                tables["paired-alerts"].append(dict(keys, rule=rule, **alarm))


def check_agreement(tables, label, left, right, questions, threshold, band, *, projection):
    for (kind, slice_name), ids in matched_slices(left.keys() & right.keys(), questions).items():
        rows = [(left[q].row, right[q].row) for q in ids]
        keys = dict(label, kind=kind, slice=slice_name)
        fields = (*IDENTITY_FIELDS, "first_hash", "first_id", "option_logits", "generated_ids", "stop")
        counts = {key + "_changes": sum(a[key] != b[key] for a, b in rows) for key in fields}
        same_prefix = sum(all(a[key] == b[key] for key in IDENTITY_FIELDS) for a, b in rows)
        peak_logit = max(abs(x-y) for a, b in rows for x, y in zip(a["option_logits"], b["option_logits"], strict=True))
        top_changed = sum(
            [i for i, x in enumerate(a["option_logits"]) if x == max(a["option_logits"])]
            != [i for i, x in enumerate(b["option_logits"]) if x == max(b["option_logits"])]
            for a, b in rows
        )
        summary = dict(keys, n=len(ids), same_prefix=same_prefix, max_option_logit_delta=peak_logit,
                       option_winner_set_changes=top_changed,
                       strict_changes=sum(left[q].generated != right[q].generated for q in ids),
                       selection_order_changes=sum(a["trace"].get("selection_order") != b["trace"].get("selection_order")
                                                   for a, b in rows), **counts)
        summary["max_margin_delta"] = max(abs(margin(questions[q], left[q])-margin(questions[q], right[q]))
                                          for q in ids)
        if kind == "binary":
            summary.update(
                max_s_delta=max(abs(a["s"]-b["s"]) for a, b in rows),
                common_changes=sum(left[q].common != right[q].common for q in ids),
                zero_changes=sum(left[q].zero != right[q].zero for q in ids),
                common_changes_in_band=sum(left[q].common != right[q].common
                                           and min(abs(left[q].row["s"]-threshold),
                                                   abs(right[q].row["s"]-threshold)) <= band for q in ids),
            )
        if not projection:
            overlap = [len(set(a["selected"]) & set(b["selected"])) / len(set(a["selected"]) | set(b["selected"]))
                       for a, b in rows]
            summary.update(mean_selected_jaccard=mean(overlap), min_selected_jaccard=min(overlap))
        tables["projections" if projection else "selector-agreement"].append(summary)


def control_tables(tables, label, variant, readings, original, expected, controls, questions):
    expected_slices = matched_slices(expected, questions)
    all_ids = readings.keys() & original.keys()
    for (kind, slice_name), ids in matched_slices(all_ids, questions).items():
        opts = {key: controls[key, variant] for key in ids}
        expected_ids = expected_slices[kind, slice_name]
        keys = dict(label, kind=kind, slice=slice_name, variant=variant)
        for rule in MAIN_RULES if kind == "binary" else ("generated",):
            initial = lambda key: getattr(original[key], rule)
            tested = lambda key: getattr(readings[key], rule)
            base_right = lambda key: initial(key) == questions[key].truth
            target_right = lambda key: tested(key) == opts[key].truth
            original_right = lambda key: tested(key) == questions[key].truth
            movement = paired_transition(ids, questions, base_right, target_right, swap=variant == "swapped-image")
            initial_good = movement["before"]
            original_truth_hits = sum(map(original_right, ids))
            summary = dict(keys, rule=rule, expected=len(expected_ids), **movement,
                           truth_follow_rate=rate(movement["after"], len(ids)),
                           original_truth_correct=original_truth_hits,
                           original_truth_rate=rate(original_truth_hits, len(ids)),
                           invalid=sum(tested(key) is None for key in ids),
                           changed_output=sum(initial(key) != tested(key) for key in ids),
                           same_valid_letter=sum(initial(key) is not None and initial(key) == tested(key) for key in ids),
                           same_valid_concept=sum(initial(key) is not None and tested(key) is not None
                                                  and questions[key].options[initial(key)] == opts[key].options[tested(key)]
                                                  for key in ids),
                           follows_given_baseline_correct=rate(movement["both_right"], initial_good),
                           original_given_baseline_correct=rate(
                               sum(base_right(key) and original_right(key) for key in ids), initial_good),
                           input_visible=sum(ctl.input_visibility == "visible" for ctl in opts.values()),
                           input_normal=sum(ctl.input_visibility == "normal" for ctl in opts.values()),
                           input_no_image=sum(ctl.input_visibility == "no-image" for ctl in opts.values()))
            if kind == "binary":
                summary["mean_score_delta"] = mean(readings[key].row["s"]-original[key].row["s"] for key in ids)
            tables["controls"].append(summary)
            for category, group in sorted(by_category(ids, questions).items()):
                per = paired_transition(group, questions, base_right, target_right, swap=variant == "swapped-image")
                tables["controls-by-category"].append(dict(keys, rule=rule, category=category,
                                                           original_truth_correct=sum(map(original_right, group)),
                                                           invalid=sum(tested(key) is None for key in group), **per))


def report(answers, cohort, receipts, threshold, band, calibration_sha, output):
    questions, controls, scopes = roster(cohort)
    predictions = {key: Reading.from_row(row, threshold) for key, row in answers.items()}
    original, control_readings = arrangements(predictions, questions)
    tables = defaultdict(list)
    planned = {(672, arm, projection) for arm in CORE_ARMS for projection in ("last", "all")}
    configs = sorted(planned | original.keys(), key=lambda k: (k[0], ARMS.index(k[1]), k[2] != "last"))
    for scope in SCOPES:
        ids = scopes[scope]
        active = {}
        for config in configs:
            edge, arm, projection = config
            observed = {qid: reading for qid, reading in original.get(config, {}).items() if qid in ids}
            if config not in planned and not observed:
                continue
            label = dict(cohort=scope, edge=edge, arm=arm, projection=projection)
            status = coverage_status(len(observed), len(ids))
            tables["coverage"].append(dict(label, variant="original", n=len(observed),
                                           expected=len(ids), status=status))
            if observed and (scope != "design" or status == "complete"):
                active[config] = observed
                quality_tables(tables, label, observed, ids, questions, threshold, band)
        for (edge, arm, projection), candidate in active.items():
            if arm == "full":
                references = ()
            elif arm.startswith("resize-"):
                references = ("full", "div-3", "div-8")
            else:
                divisor = arm.rsplit("-", 1)[1]
                references = ("full", f"div-{divisor}")
                if arm.startswith(("vs_fast-", "vs_mean-")):
                    references += (f"vs-{divisor}",)
            for ref in references:
                reference = active.get((edge, ref, projection))
                if reference and ref != arm:
                    label = dict(cohort=scope, edge=edge, ref=ref, arm=arm, projection=projection)
                    compare_arms(tables, label, reference, candidate, ids, questions, threshold, band)
                    if arm.startswith(("vs_fast-", "vs_mean-")) and ref.startswith("vs-"):
                        check_agreement(tables, label, reference, candidate, questions, threshold, band,
                                        projection=False)
            if projection == "last" and (edge, arm, "all") in active:
                label = dict(cohort=scope, edge=edge, arm=arm, projection="last/all")
                other = active[edge, arm, "all"]
                check_agreement(tables, label, candidate, other, questions, threshold, band, projection=True)
                label.update(ref=arm, ref_projection="last", projection="all")
                compare_arms(tables, label, candidate, other, ids, questions, threshold, band)
        for variant in CTRL_VARIANTS:
            expected = {qid for qid in ids if (qid, variant) in controls}
            observed = {qid: reading for qid, reading in control_readings.get(variant, {}).items() if qid in expected}
            status = coverage_status(len(observed), len(expected))
            label = dict(cohort=scope, edge=672, arm="full", projection="last")
            baseline = original.get((672, "full", "last"), {})
            overlap = len(observed.keys() & baseline.keys())
            tables["coverage"].append(dict(label, variant=variant, n=len(observed), expected=len(expected),
                                           paired_baseline=overlap, status=status))
            if overlap and (scope != "design" or overlap == len(expected)):
                control_tables(tables, label, variant, observed, baseline, expected, controls, questions)
        for kind in ("relation", "structure", "joint-defect-structure", "all-applicable"):
            tables["manual-missing"].append(dict(cohort=scope, kind=kind, scored=0,
                                                 status=cohort.lock["joint_metric_status"],
                                                 reason="manual ground truth pending"))

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".real-iad-score-", dir=output.parent) as tmp:
        directory = Path(tmp) / "report"
        directory.mkdir()
        files = []
        for name, rows in sorted(tables.items()):
            files.extend(write_table(directory, name, rows))
        put(directory / "provenance.json", dict(schema="E001.Real-IAD.auto-score.v1",
            cohort_sha256=cohort.sha, calibration_sha256=calibration_sha, threshold=threshold, noise_band=band,
            bootstrap_draws=BOOTSTRAPS, bootstrap_seed=42, cohort_outputs="Quick is nested in design",
            scorer_sha256=sha(Path(scoring.__file__)), aggregate_code_sha256=sha(Path(__file__)),
            joint_status=cohort.lock["joint_metric_status"], source_runs=receipts, tables=files))
        require(not output.exists(), "Use a new output directory")
        directory.rename(output)
