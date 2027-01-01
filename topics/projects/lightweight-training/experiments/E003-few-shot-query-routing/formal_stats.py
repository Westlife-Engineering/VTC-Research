"""E003 paired development metrics using complete and checked three-question evidence."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from math import isfinite

import numpy as np

from lt.score import classify, interval, specific
from lt.score_io import NONE, check


_FIELDS = ("vis", "type", "loc")
_STATES = ("visible", "normal", "invisible")
_SEED = 42
_METRICS = {
    "visible_joint": "visible",
    "visible_recall": "visible",
    "visible_type": "visible",
    "visible_loc": "visible",
    "visible_type_without_none": "visible",
    "visible_loc_without_none": "visible",
    "normal_fpr": "normal",
    "invisible_fpr": "invisible",
    "threshold_visible_recall": "visible",
    "threshold_normal_fpr": "normal",
    "threshold_invisible_fpr": "invisible",
    "invalid_any": None,
    "invalid_vis": None,
    "invalid_type": None,
    "invalid_loc": None,
}
_ACCURACY = {
    "visible_joint", "visible_recall", "visible_type", "visible_loc",
    "visible_type_without_none", "visible_loc_without_none", "threshold_visible_recall",
}


@dataclass
class _Arm:
    k: int
    metrics: dict
    margins: np.ndarray
    states: np.ndarray


def _questions(rows):
    groups, views, questions = set(), set(), {}
    for row in rows:
        gid, vid = row["group_id"], row["view_id"]
        check(gid not in groups and vid not in views, f"duplicate workpiece or view {gid} {vid}")
        check(row["visibility"] in _STATES, f"unknown visibility {gid}")
        pixels = row["mask_pixels"]
        visible = row["visibility"] == "visible"
        check(type(pixels) is int and 0 <= pixels <= 1024**2 and (pixels > 0) == visible, f"mask {gid}")
        groups.add(gid)
        views.add(vid)
        for field in _FIELDS:
            q = row["questions"][field]
            qid = q["question_id"]
            letters, options, target = q["letters"], q["option_ids"], q["target"]
            check(qid not in questions, f"duplicate question {qid}")
            check(len(letters) == len(options) == len(set(letters)) == len(set(options.values()))
                  and set(letters) == set(options), f"ambiguous options {qid}")
            check(type(target) is int and 0 <= target < len(letters)
                  and q["answer"] == letters[target] and q["semantic_answer"] == options[letters[target]],
                  f"invalid target {qid}")
            if field == "vis":
                check(set(options.values()) == {"Yes", "No"}, f"visibility options {qid}")
                expected = "Yes" if visible else "No"
            else:
                check(NONE in options.values() and len(options) >= 2, f"missing no-defect option {qid}")
                expected = row["code" if field == "type" else "loc"] if visible else NONE
            check(q["semantic_answer"] == expected and (field == "vis" or (expected != NONE) == visible),
                  f"visibility or task truth mismatch {qid}")
            questions[qid] = row, field, q
    return questions


def _validate_predictions(per_arm, questions):
    tokens_by_question, budgets = {}, {}
    for arm, predictions in per_arm.items():
        missing = questions.keys() - predictions.keys()
        extra = predictions.keys() - questions.keys()
        check(not missing and not extra, f"{arm}: missing {sorted(missing)[:3]}, extra {sorted(extra)[:3]}")
        ks = set()
        for qid, (row, field, q) in questions.items():
            p = predictions[qid]
            label = f"{arm} {qid}"
            check(p["question_id"] == qid and p["route"] == arm and p["field"] == field,
                  f"wrong prediction identity {label}")
            for key in ("group_id", "view_id", "support_view_ids"):
                check(p[key] == row[key], f"wrong {key} {label}")
            check(type(p["target"]) is int and p["target"] == q["target"], f"wrong target {label}")
            letters = q["letters"]
            order = [q["option_ids"][letter] for letter in letters]
            check(p["option_order"] == order and p["prompt_sha256"] == sha256(q["prompt"].encode()).hexdigest(),
                  f"option or prompt drift {label}")
            logits = p["logits"]
            check(isinstance(logits, list) and len(logits) == len(letters)
                  and all(type(value) in (int, float) and isfinite(value) for value in logits),
                  f"malformed logits {label}")
            option_tokens = p["option_token_ids"]
            check(isinstance(option_tokens, list) and len(option_tokens) == len(letters)
                  and all(type(token) is int and token >= 0 for token in option_tokens)
                  and len(set(option_tokens)) == len(option_tokens), f"invalid option tokens {label}")
            check(tokens_by_question.setdefault(qid, option_tokens) == option_tokens,
                  f"option tokens drifted {label}")
            first, pred = p["first_id"], p["pred"]
            check(type(first) is int and first >= 0 and isinstance(pred, str), f"invalid first answer {label}")
            if pred in letters:
                slot = letters.index(pred)
                check(first == option_tokens[slot] and logits[slot] == max(logits),
                      f"first answer disagrees with candidate logits {label}")
            else:
                check(first not in option_tokens, f"illegal answer has a candidate token ID {label}")
            k = p["kq"]
            check(type(k) is int and k in (16, 64, 256) and p["kr"] == [16]
                  and p["kextra"] == 0 and p["generated"] == 1, f"wrong budget {label}")
            ks.add(k)
        check(len(ks) == 1, f"mixed query budgets {arm}")
        budgets[arm] = ks.pop()
    return budgets


def _threshold(margins, normal, groups):
    normal_scores = sorted(margins[normal], reverse=True)
    n = len(normal_scores)
    check(n > 0, "a dev1 threshold requires normal workpieces")
    cap = n // 10
    threshold = float(normal_scores[cap])
    return dict(value=threshold, operator=">", target_fpr=0.1, calibration_n=n,
                max_calibration_alarms=cap, calibration_alarms=int(sum(v > threshold for v in normal_scores)),
                boundary_ties=int(sum(v == threshold for v in normal_scores)),
                calibration_ids_sha256=sha256("\n".join(sorted(groups[normal])).encode()).hexdigest())


def _observations(rows, predictions, k, normal, groups, prior_threshold):
    count = len(rows)
    values = {key: np.zeros(count, dtype=bool) for key in _METRICS}
    margins = np.empty(count, dtype=float)
    states = np.empty((count, len(_FIELDS)), dtype=object)
    for i, row in enumerate(rows):
        qs = row["questions"]
        ps = {field: predictions[qs[field]["question_id"]] for field in _FIELDS}
        answers = {field: qs[field]["option_ids"].get(ps[field]["pred"]) for field in _FIELDS}
        vis = qs["vis"]
        options = [vis["option_ids"][letter] for letter in vis["letters"]]
        scores = ps["vis"]["logits"]
        margins[i] = float(scores[options.index("Yes")]) - float(scores[options.index("No")])
        check(isfinite(margins[i]), f"nonfinite Yes-No margin {row['group_id']}")
        alarm = answers["vis"] == "Yes"
        correct_type, correct_loc = (answers[field] == qs[field]["semantic_answer"]
                                     for field in ("type", "loc"))
        values["visible_joint"][i] = alarm and correct_type and correct_loc
        values["visible_recall"][i] = values["normal_fpr"][i] = values["invisible_fpr"][i] = alarm
        values["visible_type"][i] = correct_type
        values["visible_loc"][i] = correct_loc
        if row["visibility"] == "visible":
            for field in ("type", "loc"):
                values[f"visible_{field}_without_none"][i] = specific(qs[field], ps[field]["logits"])["specific_top1"]
        for j, field in enumerate(_FIELDS):
            states[i, j] = classify(qs[field], ps[field]["pred"])
            values[f"invalid_{field}"][i] = answers[field] is None
        values["invalid_any"][i] = any(answer is None for answer in answers.values())

    if prior_threshold is None:
        threshold = _threshold(margins, normal, groups)
    else:
        threshold = prior_threshold
        cutoff = threshold["value"]
        check(type(cutoff) in (int, float) and isfinite(cutoff) and threshold["operator"] == ">"
              and threshold["target_fpr"] == 0.1, "expected a locked dev1 10% threshold")
    alarms = margins > threshold["value"]
    for key in ("threshold_visible_recall", "threshold_normal_fpr", "threshold_invisible_fpr"):
        values[key] = alarms
    return _Arm(k, values, margins, states), threshold


def _rate(values):
    numerator, n = int(values.sum()), len(values)
    return dict(numerator=numerator, n=n, rate=numerator / n if n else None)


def _eligible(indices, visibility, metric):
    state = _METRICS[metric]
    return indices[visibility[indices] == state] if state is not None else indices


def _auc_wins(positive, negative):
    return (positive[:, None] > negative[None, :]).astype(float) + 0.5 * (positive[:, None] == negative[None, :])


def _auc(arm, pos, neg):
    n_pos, n_neg = len(pos), len(neg)
    rate = float(_auc_wins(arm.margins[pos], arm.margins[neg]).mean()) if n_pos and n_neg else None
    return dict(value=rate, n_visible=n_pos, n_normal=n_neg)


def _arm_summary(arm, indices, visibility):
    metrics = {key: _rate(array[_eligible(indices, visibility, key)]) for key, array in arm.metrics.items()}
    invalid = sum(metrics[f"invalid_{field}"]["numerator"] for field in _FIELDS)
    n_answers = len(_FIELDS) * len(indices)
    metrics["invalid_answers"] = dict(numerator=invalid, n=n_answers, rate=invalid / n_answers if n_answers else None)
    state = visibility[indices]
    metrics["visible_vs_normal_auroc"] = _auc(arm, indices[state == "visible"], indices[state == "normal"])
    return metrics


@lru_cache(maxsize=32)
def _counts(n, draws, seed):
    """Reuse the E001 multinomial draws, not the outcomes, within a CPU scoring process."""
    rng=np.random.default_rng(seed)
    counts=np.concatenate([rng.multinomial(n, np.full(n,1/n),min(draws-i,128))
                           for i in range(0,draws,128)])
    counts.setflags(write=False)
    return counts


def _resampled_delta(delta, products, draws):
    labels, mapping, sizes=np.unique(products, return_inverse=True, return_counts=True)
    n=len(labels)
    if n<2 or draws==0:
        return None
    counts=_counts(n,draws,_SEED)
    totals=np.bincount(mapping,weights=delta,minlength=n)
    return (counts@totals)/(counts@sizes)


def _paired_rates(base, other, ids, products, draws, accuracy, include_ids):
    increase = ~base & other
    decrease = base & ~other
    kept = base & other
    original = int(base.sum())
    retained = int(kept.sum())
    n = len(base)
    delta = other.astype(np.int8) - base.astype(np.int8)
    reps = _resampled_delta(delta, products, draws) if n else None
    report = dict(
        n=n, products=len(set(products)), base=_rate(base), other=_rate(other),
        delta=float(delta.mean()) if n else None,
        increased=int(increase.sum()), decreased=int(decrease.sum()),
        retained=retained, initial_positive=original,
        retention_rate=retained / original if original else None,
        ci95=interval(reps),
    )
    if accuracy:
        report.update(rescued=report["increased"], lost=report["decreased"],
                      rescue_denominator=n - original, loss_denominator=original)
    if include_ids:
        report.update(increased_group_ids=ids[increase].tolist(), decreased_group_ids=ids[decrease].tolist())
    return report


def _paired_auc(base, other, pos, neg, products, draws):
    before, after = _auc(base, pos, neg), _auc(other, pos, neg)
    result = dict(base=before, other=after, delta=None, ci95=interval(None), valid_draws=0)
    if before["value"] is None:
        return result
    result["delta"] = after["value"] - before["value"]
    labels, mapping = np.unique(products[np.concatenate((pos, neg))], return_inverse=True)
    n = len(labels)
    if n < 2 or not draws:
        return result

    pos_product, neg_product = mapping[:len(pos)], mapping[len(pos):]
    wins = (_auc_wins(other.margins[pos], other.margins[neg])
            - _auc_wins(base.margins[pos], base.margins[neg]))
    totals = np.zeros((n, n))
    np.add.at(totals, (pos_product[:, None], neg_product[None, :]), wins)
    rng = np.random.default_rng(_SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    pairs = ((weights @ np.bincount(pos_product, minlength=n))
             * (weights @ np.bincount(neg_product, minlength=n)))
    valid = pairs != 0
    result["valid_draws"] = int(valid.sum())
    if valid.any():
        weighted = np.einsum("bi,bi->b", weights @ totals, weights)
        result["ci95"] = interval(weighted[valid] / pairs[valid])
    return result


def _paired_summary(left, right, indices, visibility, groups, products, draws, *, include_ids=False):
    result = {}
    for key in _METRICS:
        ix = _eligible(indices, visibility, key)
        result[key] = _paired_rates(left.metrics[key][ix], right.metrics[key][ix],
                                    groups[ix], products[ix], draws, key in _ACCURACY, include_ids)
    state = visibility[indices]
    result["visible_vs_normal_auroc"] = _paired_auc(
        left, right, indices[state == "visible"], indices[state == "normal"], products, draws,
    )
    return result


def _semantic_transitions(left, right, visibility, groups):
    result = {}
    for state in _STATES:
        mask = visibility == state
        fields = {}
        for j, field in enumerate(_FIELDS):
            before, after = left.states[mask, j], right.states[mask, j]
            counts = Counter(zip(before, after))
            fields[field] = [dict(before=a, after=b, n=n) for (a, b), n in sorted(counts.items())]
        result[state] = dict(n=int(mask.sum()), fields=fields)
    changed = np.flatnonzero((left.states != right.states).any(axis=1))
    details = [dict(group_id=groups[i], visibility=visibility[i], **{
        field: dict(before=left.states[i, j], after=right.states[i, j])
        for j, field in enumerate(_FIELDS) if left.states[i, j] != right.states[i, j]
    }) for i in changed]
    return dict(by_visibility=result, changed_workpieces=details)


def _selection_sets(selections, arms, groups):
    if selections is None:
        return {}
    result = {}
    for arm, mapping in selections.items():
        if arm not in arms:
            continue
        check(set(mapping) == set(groups), f"incomplete selection evidence {arm}")
        ordered = []
        for gid in groups:
            cells = mapping[gid]
            check(len(cells) == arms[arm].k and cells == sorted(set(cells))
                  and all(type(i) is int and 0 <= i < 256 for i in cells),
                  f"invalid raster indices {arm} {gid}")
            ordered.append(set(cells))
        result[arm] = ordered
    return result


def _selection_report(base, other, sets, summarize):
    if base not in sets or other not in sets:
        return dict(status="missing", scopes={})
    left, right = sets[base], sets[other]
    changes = [len(a ^ b) for a, b in zip(left, right, strict=True)]
    changed = np.asarray(changes) > 0
    return dict(status="available", changed=int(changed.sum()), n=len(changed),
                mean_symmetric_difference=float(np.mean(changes)),
                scopes={name: summarize(np.flatnonzero(mask)) for name, mask in (
                    ("unchanged", ~changed), ("changed", changed),
                )})


def score(rows, per_arm, contrasts, *, thresholds=None, draws=2000, selections=None):
    """Score one locked development panel and paired contrasts using product resampling."""
    rows = list(rows)
    check(rows and per_arm, "expected nonempty workpieces and prediction arms")
    check(type(draws) is int and draws >= 0, "draws must be a nonnegative integer")
    contrasts = [tuple(pair) for pair in contrasts]
    check(len(set(contrasts)) == len(contrasts), "duplicate paired contrasts")
    check(all(base in per_arm and other in per_arm and base != other for base, other in contrasts),
          "contrasts must name distinct available arms")
    if thresholds is not None:
        check(all(isinstance(thresholds.get(arm), dict) for arm in per_arm), "missing dev1 thresholds")

    questions = _questions(rows)
    budgets = _validate_predictions(per_arm, questions)
    groups = np.asarray([row["group_id"] for row in rows])
    products = np.asarray([row["category"] for row in rows])
    cameras = np.asarray([row["camera"] for row in rows])
    visibility = np.asarray([row["visibility"] for row in rows])
    pixels = np.asarray([row["mask_pixels"] for row in rows])
    tiny = (visibility == "visible") & (pixels * 400 < 1024**2)
    defects = np.asarray([row["code"] if row["visibility"] == "visible" else "" for row in rows])
    scopes = dict(
        by_product={key: np.flatnonzero(products == key) for key in sorted(set(products))},
        by_camera={key: np.flatnonzero(cameras == key) for key in sorted(set(cameras))},
        by_defect={key: np.flatnonzero(defects == key) for key in sorted(set(defects)-{""})},
        by_mask_size={"tiny": np.flatnonzero(tiny),
                      "larger_visible": np.flatnonzero((visibility == "visible") & ~tiny)},
    )
    all_rows = np.arange(len(rows))
    arms, locked = {}, {}
    for name, predictions in per_arm.items():
        arms[name], locked[name] = _observations(
            rows, predictions, budgets[name], visibility == "normal", groups,
            None if thresholds is None else thresholds[name],
        )
    sets = _selection_sets(selections, arms, groups)

    def subsummaries(summarize):
        return {dimension: {str(name): summarize(indices) for name, indices in subsets.items()}
                for dimension, subsets in scopes.items()}

    result = dict(
        n_workpieces=len(rows), threshold_source="fitted_dev1" if thresholds is None else "locked_dev1",
        thresholds=locked, arms={}, contrasts=[],
        bootstrap=dict(unit="category", seed=_SEED, draws=draws, percentiles=[2.5, 97.5]),
    )
    for name, arm in arms.items():
        def summarize(indices):
            return _arm_summary(arm, indices, visibility)

        result["arms"][name] = dict(k=arm.k, overall=summarize(all_rows), **subsummaries(summarize))
    for base, other in contrasts:
        left, right = arms[base], arms[other]

        def summarize(indices):
            return _paired_summary(left, right, indices, visibility, groups, products, draws)

        overall = _paired_summary(left, right, all_rows, visibility, groups, products, draws, include_ids=True)
        result["contrasts"].append(dict(
            base=base, other=other, same_budget=left.k == right.k, overall=overall,
            by_selection=_selection_report(base, other, sets, summarize),
            semantic_transitions=_semantic_transitions(left, right, visibility, groups),
            **subsummaries(summarize),
        ))
    return result
