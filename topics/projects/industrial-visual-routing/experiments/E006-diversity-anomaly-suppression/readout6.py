"""Descriptive E006 alarm diagnostics on frozen Qwen Yes-minus-No log-probabilities.

The two threshold substitutions are arithmetic counterfactuals. Their symmetric
average decomposes the observed alarm-count change without identifying an effect
of token selection or calibration in isolation. All observed alarms retain the
product- and arm-specific thresholds derived from independent normal calibration.
"""

from collections import Counter
from itertools import product

import numpy as np

from statistics6 import INDUSTRIAL, MATRIX, _calibration, _prepare
from stats_bootstrap6 import aggregate, product_estimates
from stats_tables6 import EPSILON, screening_rows


REFERENCES = ("ST", "AN")
OFFSETS = (-EPSILON, 0., EPSILON)
ANCHORS = {row["id"] for row in MATRIX if row["role"] == "anchor"}
QWEN_ARMS = {row["id"] for row in MATRIX} | {
    row["id"] for row in INDUSTRIAL if row["readout"] == "yes_minus_no"
}
ATTRIBUTION_FIELDS = (
    "left_threshold", "right_threshold", "left_alarms", "right_alarms",
    "left_only_alarm", "right_only_alarm", "alarm_delta", "rescued", "lost", "net_correct",
    "equal_score_n", "equal_threshold_n", "left_only_equal_score", "right_only_equal_score",
    "left_only_equal_threshold", "right_only_equal_threshold",
    "left_only_left_score_higher", "left_only_left_score_lower",
    "right_only_left_score_higher", "right_only_left_score_lower",
    "left_only_epsilon_sensitive", "right_only_epsilon_sensitive",
    "left_score_right_cut_alarms", "right_score_left_cut_alarms",
    "score_step_at_right_cut", "score_step_at_left_cut",
    "threshold_step_at_right_score", "threshold_step_at_left_score",
    "score_term", "threshold_term", "interpolation_n", "expected_alarm_delta_at_05",
    "alarm_rate_delta_at_05",
)
EPSILON_FIELDS = (
    "micro_rescued", "micro_lost", "micro_tp_delta", "normal_new_fp", "normal_removed_fp", "fp_delta",
    "passes_reference_gate",
)


def _validate(calibration, cal_samples, cal_scores, test_samples, test_scores):
    dataset, arms = calibration.dataset, calibration.arm_ids
    cal = _prepare(dataset, "cal", cal_samples, cal_scores, arms, calibration.missing)
    if calibration.digest != _calibration(dataset, cal).digest:
        raise ValueError("calibration inputs or frozen thresholds changed")
    # A cal-success/test-failure arm can be represented by an entirely absent test column.
    # _prepare rejects a column with only some of its scores absent.
    test_missing = {}
    if (isinstance(test_scores, np.ndarray) and test_scores.dtype == np.float64
            and test_scores.ndim == 2 and test_scores.shape[1] == len(arms)):
        test_missing = {arm: "test score column absent" for arm, column in zip(arms, test_scores.T)
                        if np.isnan(column).all()}
    missing = {**test_missing, **calibration.missing}
    test = _prepare(dataset, "test", test_samples, test_scores, arms, missing)
    if cal.ids & test.ids or cal.groups & test.groups:
        raise ValueError("calibration and test share an ID or group")
    if cal.products.keys() != test.products.keys():
        raise ValueError("calibration and test product sets differ")
    return cal, test


def _observed(calibration, cal, test, eligible):
    arms = tuple(arm for arm in eligible if arm not in test.missing)
    columns = [test.arm_ids.index(arm) for arm in arms]
    scores = test.scores[:, columns]
    cuts = np.empty_like(scores)
    points = {}
    # No bootstrap draws are made for these diagnostics.
    cal_rng, test_rng = map(np.random.default_rng, np.random.SeedSequence(42).spawn(2))
    raw_cal = cal.scores[:, columns]
    for category, ti in test.products.items():
        ci = cal.products[category]
        product_cuts = np.array([calibration.cuts[category][arm] for arm in arms])
        cuts[ti] = product_cuts
        points[category] = product_estimates(
            raw_cal[ci], scores[ti], test.labels[ti],
            [cal.samples[i]["group_id"] for i in ci], [test.samples[i]["group_id"] for i in ti],
            product_cuts, 0, cal_rng, test_rng,
        )
    alarms = {offset: scores > cuts + offset for offset in OFFSETS}
    return arms, scores, cuts, points, alarms


def _attribution(left_score, right_score, left_cut, right_cut, left_sensitive, right_sensitive,
                 subset):
    left = left_score > left_cut
    right = right_score > right_cut
    left_only = left & ~right
    right_only = right & ~left
    threshold_equal = left_cut == right_cut
    score_equal = left_score == right_score
    score_higher = left_score > right_score
    score_lower = left_score < right_score
    unstable = left_sensitive | right_sensitive
    ll, rr, lr, rl = map(np.count_nonzero, (left, right, left_score > right_cut, right_score > left_cut))
    l_only, r_only = map(np.count_nonzero, (left_only, right_only))
    rescued, lost = (r_only, l_only) if subset == "normal" else (l_only, r_only)
    return dict(
        left_alarms=ll, right_alarms=rr, left_only_alarm=l_only, right_only_alarm=r_only,
        alarm_delta=ll-rr, rescued=rescued, lost=lost, net_correct=rescued-lost,
        equal_score_n=np.count_nonzero(score_equal), equal_threshold_n=np.count_nonzero(threshold_equal),
        left_only_equal_score=np.count_nonzero(left_only & score_equal),
        right_only_equal_score=np.count_nonzero(right_only & score_equal),
        left_only_equal_threshold=np.count_nonzero(left_only & threshold_equal),
        right_only_equal_threshold=np.count_nonzero(right_only & threshold_equal),
        left_only_left_score_higher=np.count_nonzero(left_only & score_higher),
        left_only_left_score_lower=np.count_nonzero(left_only & score_lower),
        right_only_left_score_higher=np.count_nonzero(right_only & score_higher),
        right_only_left_score_lower=np.count_nonzero(right_only & score_lower),
        left_only_epsilon_sensitive=np.count_nonzero(left_only & unstable),
        right_only_epsilon_sensitive=np.count_nonzero(right_only & unstable),
        left_score_right_cut_alarms=lr, right_score_left_cut_alarms=rl,
        score_step_at_right_cut=lr-rr, score_step_at_left_cut=ll-rl,
        threshold_step_at_right_score=rl-rr, threshold_step_at_left_score=ll-lr,
        score_term=(lr-rr + ll-rl)/2, threshold_term=(rl-rr + ll-lr)/2,
    )


def _delta(values, left, right):
    if left is None or right is None:
        return None
    delta = values[left] - values[right]
    return float(delta) if np.isfinite(delta) else None


def _operating_points(points):
    # E005 puts the descriptive 5% FPR interpolation at the test-normal boundary independently
    # within each product. Products without test normals cannot contribute to these denominators.
    eligible = [point for point in points if point.totals[0, 1] > 0]
    if not eligible:
        return {}
    expected = np.sum([point.counts[0, :, 3:] for point in eligible], axis=0)
    totals = np.sum([point.totals[0] for point in eligible], axis=0)
    return {"micro": (expected[:, 0], int(totals[0])),
            "normal": (np.full(expected.shape[0], .05 * totals[1]), int(totals[1])),
            "positive": (expected[:, 1], int(totals[2]))}


def _interpolated(operating, subset, left, right):
    if subset not in operating:
        return 0, None, None
    expected, n = operating[subset]
    delta = _delta(expected, left, right) if n else None
    return n, delta, delta / n if delta is not None else None


def _count_alarms(alarms, labels):
    return {offset: dict(
        micro_tp=values[labels == 1].sum(axis=0, keepdims=True),
        fp=values[labels == 0].sum(axis=0, keepdims=True),
    ) for offset, values in alarms.items()}


def _scenario_gates(dataset, arms, missing, points, alarms, labels):
    if dataset != "VisA":
        return {}, {}, {}
    total = aggregate(list(points.values()))
    counts = _count_alarms(alarms, labels)
    baselines = [arms.index(arm) if arm in arms else None for arm in REFERENCES]
    scenarios = {}
    for left, st, an in product(OFFSETS, repeat=3):
        estimate = {name: counts[left][name].copy() for name in ("micro_tp", "fp")}
        estimate["auroc"] = total["auroc"]
        for index, offset in zip(baselines, (st, an), strict=True):
            if index is not None:
                for metric in ("micro_tp", "fp"):
                    estimate[metric][0, index] = counts[offset][metric][0, index]
        rows = screening_rows(dataset, "ALL", estimate, arms, MATRIX, missing,
                              has_micro=bool(np.any(labels == 1)), has_normals=bool(np.any(labels == 0)))
        scenarios[left, st, an] = {row["arm"]: row for row in rows}

    omissions = {}
    for omitted in points:
        kept = [point for category, point in points.items() if category != omitted]
        if not kept:
            rows = screening_rows(dataset, omitted, {}, (), MATRIX,
                                  {arm: "no products remain" for arm in (*arms, *missing)})
        else:
            den = np.sum([point.totals[0] for point in kept], axis=0)
            rows = screening_rows(dataset, omitted, aggregate(kept), arms, MATRIX, missing,
                                  has_micro=bool(den[0]), has_normals=bool(den[1]))
        omissions[omitted] = {row["arm"]: row for row in rows}
    return scenarios, omissions, _operating_points(points.values())


def _pair_reference_gate(scenarios, arm, right, left_offset, right_offset):
    offsets = (left_offset, right_offset, 0.) if right == "ST" else (left_offset, 0., right_offset)
    evaluated = scenarios.get(offsets, {}).get(arm)
    if evaluated is None:
        return None
    value = evaluated.get(f"{right.lower()}_pass")
    return bool(value) if value is not None else None


def _sensitivity(left, right, labels):
    left_only, right_only = left & ~right, right & ~left
    micro, normal = labels == 1, labels == 0
    rescued, lost = map(np.count_nonzero, (left_only & micro, right_only & micro))
    added_fp, removed_fp = map(np.count_nonzero, (left_only & normal, right_only & normal))
    return dict(micro_rescued=rescued, micro_lost=lost, micro_tp_delta=rescued-lost,
                normal_new_fp=added_fp, normal_removed_fp=removed_fp, fp_delta=added_fp-removed_fp)


def _robustness(dataset, active, scenarios, omissions, operating):
    exact = scenarios.get((0., 0., 0.), {})
    active_index = {arm: i for i, arm in enumerate(active)}
    for arm, gate in exact.items():
        omit_status = {cat: entries[arm]["status"] for cat, entries in omissions.items()}
        omit_counts = Counter(omit_status.values())
        synchronized = Counter(scenarios[offset, offset, offset][arm]["status"] for offset in OFFSETS)
        independent = Counter(rows[arm]["status"] for rows in scenarios.values())
        row = dict(
            dataset=dataset, arm=arm, family=gate["family"], role=gate["role"],
            frozen_status=gate["status"], frozen_reason=gate["reason"],
            omit_total=len(omissions), omit_evaluated=len(omissions)-omit_counts["blocked"],
            omit_pass=omit_counts["pass"], omit_st_only=omit_counts["st_only"],
            omit_fail=omit_counts["fail"], omit_blocked=omit_counts["blocked"],
            omit_pass_products="|".join(cat for cat, status in omit_status.items() if status == "pass"),
            omit_loses_pass_products="|".join(
                cat for cat, status in omit_status.items()
                if gate["status"] == "pass" and status in ("fail", "st_only")
            ),
            omit_blocked_products="|".join(cat for cat, status in omit_status.items() if status == "blocked"),
            epsilon=EPSILON,
            synchronized_total=len(OFFSETS), synchronized_evaluated=len(OFFSETS)-synchronized["blocked"],
            synchronized_pass=synchronized["pass"],
            loose_status=scenarios[-EPSILON, -EPSILON, -EPSILON][arm]["status"],
            tight_status=scenarios[EPSILON, EPSILON, EPSILON][arm]["status"],
            adverse_status=scenarios[EPSILON, -EPSILON, -EPSILON][arm]["status"],
            favorable_status=scenarios[-EPSILON, EPSILON, EPSILON][arm]["status"],
            independent_total=len(scenarios), independent_evaluated=len(scenarios)-independent["blocked"],
            independent_pass=independent["pass"],
        )
        for baseline in REFERENCES:
            prefix = baseline.lower()
            left, right = active_index.get(arm), active_index.get(baseline)
            _, expected, recall = _interpolated(operating, "micro", left, right)
            _, _, full_recall = _interpolated(operating, "positive", left, right)
            row.update({
                f"{prefix}_micro_tp_delta": gate.get(f"{prefix}_micro_tp_delta"),
                f"{prefix}_fp_delta": gate.get(f"{prefix}_fp_delta"),
                f"{prefix}_macro_auroc_delta": gate.get(f"{prefix}_auroc_delta"),
                f"{prefix}_micro_tp_delta_at_05": expected,
                f"{prefix}_micro_recall_delta_at_05": recall,
                f"{prefix}_recall_delta_at_05": full_recall,
            })
        yield row


def tables(calibration, cal_samples, cal_scores, test_samples, test_scores, focus_arms=()):
    """Return column-stable English rows for attribution, threshold shifts and VisA stability.

    All Qwen arms are compared to ST and AN on each dataset. The anchors and
    focus_arms also receive product detail. Positive alarm increases count as
    rescues, while normal alarm increases count as newly introduced false positives.
    """
    cal, test = _validate(calibration, cal_samples, cal_scores, test_samples, test_scores)
    focus = set(focus_arms)
    if not focus <= set(test.arm_ids):
        raise ValueError("focus arms must be on the score table")
    dataset = calibration.dataset
    eligible = tuple(arm for arm in test.arm_ids if arm in QWEN_ARMS)
    missing = {arm: test.missing[arm] for arm in eligible if arm in test.missing}
    active, scores, cuts, points, alarms = _observed(calibration, cal, test, eligible)
    scenario, omissions, operating = _scenario_gates(dataset, active, missing, points, alarms, test.labels)
    result = {"readout_attribution": [], "readout_epsilon": [],
              "readout_stability": list(_robustness(dataset, active, scenario, omissions, operating))}
    requested = ANCHORS | focus
    indices = {arm: col for col, arm in enumerate(active)}
    sensitive = alarms[-EPSILON] != alarms[EPSILON]
    scopes = {"ALL": np.arange(len(test.samples)), **test.products}
    all_operating = _operating_points(points.values())
    for category, selected in scopes.items():
        operating = all_operating if category == "ALL" else _operating_points([points[category]])
        labels = test.labels[selected]
        masks = {"micro": labels == 1, "normal": labels == 0, "positive": labels > 0}
        memberships = {subset: np.asarray(selected)[mask] for subset, mask in masks.items()}
        pairs = ((arm, ref) for arm in eligible for ref in REFERENCES
                 if arm != ref and ref in eligible and (category == "ALL" or arm in requested))
        for arm, ref in pairs:
            left, right = indices.get(arm), indices.get(ref)
            absent = [item for item in (arm, ref) if item in missing]
            base = dict(dataset=dataset, category=category, left=arm, right=ref,
                        status="missing" if absent else "available",
                        reason="; ".join(f"{item}: {missing[item]}" for item in absent))
            for subset, members in memberships.items():
                data = dict.fromkeys(ATTRIBUTION_FIELDS)
                if not absent:
                    data.update(_attribution(
                        scores[members, left], scores[members, right],
                        cuts[members, left], cuts[members, right],
                        sensitive[members, left], sensitive[members, right], subset,
                    ))
                    if category != "ALL":
                        data.update(left_threshold=float(cuts[selected[0], left]),
                                    right_threshold=float(cuts[selected[0], right]))
                    n, expected, rate = _interpolated(operating, subset, left, right)
                    data.update(interpolation_n=n, expected_alarm_delta_at_05=expected,
                                alarm_rate_delta_at_05=rate)
                result["readout_attribution"].append(dict(base, subset=subset, n=len(members), **data))
            for l_shift, r_shift in product(OFFSETS, repeat=2):
                data = dict.fromkeys(EPSILON_FIELDS)
                if not absent:
                    data.update(_sensitivity(alarms[l_shift][selected, left],
                                             alarms[r_shift][selected, right], labels))
                    if category == "ALL":
                        data["passes_reference_gate"] = _pair_reference_gate(
                            scenario, arm, ref, l_shift, r_shift
                        )
                result["readout_epsilon"].append(dict(
                    base, left_offset=l_shift, right_offset=r_shift,
                    n_micro=len(memberships["micro"]), n_normal=len(memberships["normal"]), **data,
                ))
    return result
