"""Validate E002 host readouts and audit within-path replay stability."""
from collections import Counter
from dataclasses import dataclass
import math

import numpy as np

from .analysis import REPLAYS, _binary_values
from .panel import replay_flags


RULES = ("strict", "tolerant", "tau", "zero")
SCORE_COLUMNS = ("margin", "s", "s_minus_tau", "option_tie", "option_near_tie",
                 "tau_equal", "zero_equal", "tau_band", "zero_band")
IDENTITY = ("option_ids", "selected", "selected_sha", "n", "k", "grid", "length",
            "text_n", "reference_n", "visual_hash", "input_hash", "position_hash",
            "pre_position_hash", "projection")
PREFIX = ("option_ids", "grid", "n", "visual_hash", "input_hash", "pre_position_hash", "text_n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identified(value):
    return isinstance(value, str) and bool(value.strip())


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def parsed(result, labels, tolerant=False):
    binary = labels == ("Yes", "No")
    if result["nt"] > (32 if binary else 8):
        return None
    text = result["raw_response"].strip()
    if tolerant:
        text = text.removesuffix(".")
    if binary:
        return {"yes": "Yes", "no": "No"}.get(text.casefold())
    return text if text in labels else None


@dataclass(frozen=True, slots=True)
class Reading:
    scores: tuple
    answers: tuple
    winners: tuple
    ids: tuple
    raw: str

    def vector(self, truth):
        return np.array((
            *self.scores,
            *(float(a == truth) for a in self.answers),
            *(float(a is not None) for a in self.answers),
            *(float(a == "Yes") for a in self.answers),
        ))


def read_result(result, labels, truth, selected, shape, threshold, band):
    h, w = shape
    size = h * w
    k = size if selected is None else len(selected)
    require(
        result["selected"] == selected and (result["n"], result["k"], result["reference_n"]) == (size, k, 0)
        and result["grid"] == [[1, 2 * h, 2 * w]] and result["length"] == k + result["text_n"]
        and result["projection"] == "last",
        "Initial result does not match the planned raster rows, grid or projection",
    )
    ids = tuple(result["generated_ids"])
    option_ids, logits = result["option_ids"], result["option_logits"]
    require(
        ids and all(type(v) is int and v >= 0 for v in ids)
        and result["nt"] == len(ids) and result["first_id"] == ids[0]
        and result["stop"] in {"eos", "limit"} and isinstance(result["raw_response"], str)
        and len(option_ids) == len(set(option_ids)) == len(logits) == len(labels)
        and all(type(v) is int and v >= 0 for v in option_ids) and all(map(finite, logits)),
        "Expected an original E001 result with ordered option logits and full generation",
    )
    expected = labels.index(truth)
    margin = logits[expected] - max(v for i, v in enumerate(logits) if i != expected)
    best, second = sorted(logits, reverse=True)[:2]
    winners = tuple(i for i, value in enumerate(logits) if value == best)
    scores = (margin, 0., 0., len(winners) > 1, best - second <= .0001, 0., 0., 0., 0.)
    options = (parsed(result, labels), parsed(result, labels, tolerant=True), None, None)
    if labels == ("Yes", "No"):
        _, s = _binary_values(result)
        centered = s - threshold
        scores = (margin, s, centered, len(winners) > 1, best - second <= .0001,
                  centered == 0, s == 0, abs(centered) <= band, abs(s) <= band)
        options = options[:2] + ("Yes" if s > threshold else "No", "Yes" if s > 0 else "No")
    return Reading(scores, options, winners, ids, result["raw_response"])


@dataclass(frozen=True, slots=True)
class PathScore:
    vector: np.ndarray
    unstable: tuple[str, ...]
    missing_replay: bool


def replay_changes(original, repeats, binary):
    all_readings = (original, *repeats)
    fields = [("output-ids-change", [r.ids for r in all_readings]),
              ("raw-text-change", [r.raw for r in all_readings]),
              ("winner-set-change", [r.winners for r in all_readings])]
    fields.extend((name + "-change", [r.answers[i] for r in all_readings])
                  for i, name in enumerate(RULES if binary else RULES[:2]))
    return tuple(name for name, values in fields if len(set(values)) > 1)


def expected_replays(answers, groups, labels, threshold, band):
    required = set()
    for paths in groups:
        if paths <= answers.keys() and replay_flags([answers[p] for p in paths], labels, threshold, band):
            required.update(paths)
    return required


def question_scores(question, plan, groups, threshold, band, audit):
    """Compress each available path and preserve replay evidence separately."""
    qid, kind, truth = (question[key] for key in ("question_id", "kind", "truth"))
    labels = tuple(question["labels"])
    binary = kind == "binary"
    require(identified(qid) and kind in {"binary", "type", "location", "structure", "relation"},
            "Unknown frozen question identity or kind")
    require(len(labels) == len(set(labels)) >= 2 and truth in labels,
            "Question truth must identify one of the ordered options")
    if binary:
        require(labels == ("Yes", "No") and truth == ("Yes" if plan["case"]["visibility"] == "visible" else "No"),
                "Binary options or truth disagree with frozen visibility")
    else:
        require(all(isinstance(label, str) and len(label) == 1 and label in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                    for label in labels), "Expected single ASCII option letters")
    answers, replays = question["answers"], question["replays"]
    paths = plan["unique"]
    require(answers.keys() <= paths.keys() and replays.keys() <= answers.keys(),
            "Unknown initial path or replay without an initial result")
    required = expected_replays(answers, groups, labels, threshold, band)
    shape = plan["case"]["grid"]["shape"]
    counts = Counter(planned_paths=len(paths), initial_paths=len(answers), required_paths=len(required),
                     replayed_paths=len(replays), missing_required_paths=len(required - replays.keys()),
                     additional_replayed_paths=len(replays.keys() - required))
    by_path, prefix = {}, None
    for path, result in sorted(answers.items()):
        first = read_result(result, labels, truth, paths[path], shape, threshold, band)
        signature = tuple(result[key] for key in PREFIX)
        if prefix is None:
            prefix = signature
        require(signature == prefix, "The original visual tensor, prompt or option order changed across paths")
        repeats = replays.get(path, ())
        absent = path in required and path not in replays
        require(path not in replays or len(repeats) == REPLAYS, "Expected three fresh results for a replayed path")
        validated = []
        for other in repeats:
            require(all(result[key] == other[key] for key in IDENTITY),
                    "A replay changed its option IDs, visual input, prompt identity or projection")
            validated.append(read_result(other, labels, truth, paths[path], shape, threshold, band))
        changes = replay_changes(first, validated, binary)
        counts.update(changes)
        counts["unstable_paths"] += bool(changes)
        for field, value in zip(SCORE_COLUMNS[3:], first.scores[3:], strict=True):
            counts[field] += int(value)
        if validated or absent:
            readings = (first, *validated)
            audit(dict(view_id=plan["view_id"], question_id=qid, kind=kind, path_id=path,
                       requested=path in required, missing=absent, changes=changes,
                       strict=[x.answers[0] for x in readings], tolerant=[x.answers[1] for x in readings],
                       margin=[x.scores[0] for x in readings],
                       s=[x.scores[1] for x in readings] if binary else None,
                       s_minus_tau=[x.scores[2] for x in readings] if binary else None,
                       tau=[x.answers[2] for x in readings] if binary else None,
                       zero=[x.answers[3] for x in readings] if binary else None,
                       option_winner_indices=[x.winners for x in readings]))
        by_path[path] = PathScore(first.vector(truth), changes, absent)
    return by_path, counts
