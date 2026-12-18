"""CPU statistics for additional E006 arms under the original scoring protocol."""

import numpy as np

import statistics6
import stats_tables6
from stats_bootstrap6 import REPS, SEED, ProductEstimates, aggregate, product_estimates


REFERENCES = ("ST", "AN", "AP192")
FAMILY_METRICS = ("micro_tp", "auroc")


def calibrate(ds, samples, scores, arms):
    """Return normal-calibration cutoffs as a plain category-to-arm dictionary."""
    return statistics6.calibrate(ds, samples, scores, arm_ids=arms).cuts


def _checked_pairs(pairs, arms):
    available = set(arms)
    checked = []
    seen = set()
    for pair in pairs:
        left, right = pair
        if left == right or left not in available or right not in available:
            raise ValueError(f"contrast requires two distinct supplied arms: {pair!r}")
        contrast = (left, right)
        if contrast in seen:
            raise ValueError(f"duplicate contrast: {contrast!r}")
        seen.add(contrast)
        checked.append(contrast)
    return checked


def _familywise(ds, estimates, arms, pairs, *, has_micro):
    """Return separate 95% simultaneous bands for counts and macro AUROC.

    Each family contains the supplied contrasts with ST, AN, or AP192 at right
    in one dataset. For draw b and contrast j use d[b,j] = left[b,j] - right[b,j].
    The radius is the linear empirical .95 quantile over complete draws b of
    max_j |d[b,j] - d[0,j]|, where row 0 is observed. Each interval is
    d[0,j] ± radius in the original units, without clipping or rounding.
    Rows with no observed endpoint or no complete draws have no bounds.
    Coverage is an exploratory bootstrap diagnostic within each metric family.
    """
    family = [(left, right) for left, right in pairs if right in REFERENCES]
    if not family:
        return
    columns = {arm: index for index, arm in enumerate(arms)}
    left = [columns[a] for a, _ in family]
    right = [columns[b] for _, b in family]
    for metric in FAMILY_METRICS:
        diffs = estimates[metric][:, left] - estimates[metric][:, right]
        observed = diffs[0]
        endpoint_defined = np.isfinite(observed).all() and (metric != "micro_tp" or has_micro)
        complete = np.isfinite(diffs[1:]).all(axis=1)
        valid = int(complete.sum()) if endpoint_defined else 0
        radius = None
        if valid:
            deviation = np.max(np.abs(diffs[1:][complete] - observed), axis=1)
            radius = float(np.quantile(deviation, .95, method="linear"))
        for (a, b), point in zip(family, observed, strict=True):
            defined = np.isfinite(point) and (metric != "micro_tp" or has_micro)
            yield dict(
                dataset=ds, category="ALL", left=a, right=b, metric=metric,
                point=float(point) if defined else None,
                low=float(point - radius) if radius is not None else None,
                high=float(point + radius) if radius is not None else None,
                radius=radius, confidence=.95, family_size=len(family), valid=valid,
            )


def _observed_product(product):
    return ProductEstimates(product.counts[:1], product.totals[:1],
                            product.auroc[:1], product.ap[:1])


def _gate_with_leaveouts(tables, ds, arms, products, total, test):
    registered = set(statistics6.ARM_IDS)
    screening_matrix = [
        *statistics6.MATRIX,
        *(dict(id=arm, family="extension", role="sensitivity") for arm in arms
          if arm not in registered),
    ]
    gate = stats_tables6.screening_rows(
        ds, "ALL", total, arms, screening_matrix, {},
        has_micro=bool(np.any(test.labels == 1)), has_normals=bool(np.any(test.labels == 0)),
    )
    tables["screening"].extend(gate)
    tables["stability"].extend(stats_tables6.stability_rows(ds, gate, statistics6.MATRIX))
    observed = {cat: _observed_product(part) for cat, part in products.items()}
    for omitted in products:
        kept = [part for cat, part in observed.items() if cat != omitted]
        if not kept:
            tables["leave_one_product"].extend(
                dict(dataset=ds, omitted=omitted, arm=arm, micro=0, normal=0, positive=0)
                for arm in arms
            )
            tables["screening"].extend(stats_tables6.screening_rows(
                ds, omitted, {}, (), screening_matrix, {arm: "no products remain" for arm in arms},
            ))
            continue
        estimate = aggregate(kept)
        micro, normal, positive = np.sum([part.totals[0] for part in kept], axis=0)
        for i, arm in enumerate(arms):
            tables["leave_one_product"].append(dict(
                dataset=ds, omitted=omitted, arm=arm, micro=int(micro),
                normal=int(normal), positive=int(positive),
                **{metric: statistics6._finite(values[0, i]) for metric, values in estimate.items()},
            ))
        tables["screening"].extend(stats_tables6.screening_rows(
            ds, omitted, estimate, arms, screening_matrix, {},
            has_micro=bool(micro), has_normals=bool(normal),
        ))


def analyze(ds, cal_samples, cal_scores, test_samples, test_scores, arms, cuts, pairs):
    """Return E006 tables for complete score columns and explicitly ordered pairs.

    Scores must be numpy.float64, sample-aligned and finite in both splits. Cuts
    are the frozen output of calibrate. The caller can bind the input SHA-256s
    in the analysis row to its pre-test calibration receipt. Bootstrap uses
    the frozen E006 defaults of 2,000 draws and seed 42. Registered settings
    retain their original VisA screening roles. New IDs receive the same
    ST/AN screen without assuming any ordering between new settings.
    """
    arms = tuple(arms)
    cal = statistics6._prepare(ds, "cal", cal_samples, cal_scores, arms, None)
    calibration = statistics6._calibration(ds, cal)
    if calibration.cuts != cuts:
        raise ValueError("frozen cutoffs disagree with calibration input")
    test = statistics6._prepare(ds, "test", test_samples, test_scores, arms, None)
    if cal.ids & test.ids or cal.groups & test.groups:
        raise ValueError("calibration and test share an ID or group")
    if cal.products.keys() != test.products.keys():
        raise ValueError("calibration and test product sets differ")
    pairs = _checked_pairs(pairs, arms)
    primary = {row["id"]: row["compare_to"] for row in (*statistics6.MATRIX, *statistics6.INDUSTRIAL)}
    product_pairs = [(a, b) for a, b in pairs if a not in primary or b in ("ST", "AN", primary[a])]

    tables = stats_tables6.table_rows()
    tables["thresholds"].extend(calibration.rows)
    tables["analysis"].append(dict(
        dataset=ds, calibration_sha256=calibration.digest, cal_input_sha256=calibration.input_sha256,
        test_input_sha256=test.sha256, repetitions=REPS, seed=SEED, confidence=.95,
        n_cal=len(cal.samples), n_test=len(test.samples), products=len(test.products),
        arms=len(arms), available_arms=len(arms), comparison_direction="left minus right",
    ))
    tables["availability"].extend(
        dict(dataset=ds, arm=arm, status="available", reason="", missing_phase="") for arm in arms
    )
    cal_rng, test_rng = map(np.random.default_rng, np.random.SeedSequence(SEED).spawn(2))
    alarms = np.empty(test.scores.shape, dtype=bool)
    textured = np.array([row.get("texture") == "high" for row in test.samples]) & (test.labels == 0)
    products = {}
    for category, ti in test.products.items():
        ci = cal.products[category]
        thresholds = np.array([calibration.cuts[category][arm] for arm in arms])
        labels = test.labels[ti]
        c_groups = [cal.samples[i]["group_id"] for i in ci]
        t_groups = [test.samples[i]["group_id"] for i in ti]
        c_scores, t_scores = cal.scores[ci], test.scores[ti]
        local_alarms = t_scores > thresholds
        alarms[ti] = local_alarms
        result = product_estimates(
            c_scores, t_scores, labels, c_groups, t_groups, thresholds, REPS, cal_rng, test_rng,
        )
        products[category] = result
        values = result.values
        stats_tables6.append_quality(tables, ds, category, arms, values, [result],
                                     local_alarms, textured[ti])
        stats_tables6.append_uncertainty(tables["arm_intervals"], ds, category, arms, values)
        stats_tables6.append_sensitivity(tables["threshold_sensitivity"], ds, category, "cal",
                                        arms, c_scores, cal.labels[ci], thresholds)
        stats_tables6.append_sensitivity(tables["threshold_sensitivity"], ds, category, "test",
                                        arms, t_scores, labels, thresholds)
        tables["interpolation"].extend(stats_tables6.interpolation_rows(
            ds, category, arms, t_scores, labels,
        ))
        statistics6._paired(tables["product_paired_intervals"], ds, values, arms,
                            product_pairs, {}, category=category)

    stats_tables6.append_sensitivity_totals(tables["threshold_sensitivity"])
    stats_tables6.append_interpolation_totals(tables["interpolation"])
    tables["by_product"], tables["quality"] = tables["quality"], []
    total = aggregate(list(products.values()))
    stats_tables6.append_quality(tables, ds, "ALL", arms, total, list(products.values()), alarms, textured)
    stats_tables6.append_uncertainty(tables["arm_intervals"], ds, "ALL", arms, total)
    statistics6._paired(tables["paired_intervals"], ds, total, arms, pairs, {})
    stats_tables6.append_transitions(tables["transitions"], ds, arms, pairs, {}, alarms, test.labels)
    _gate_with_leaveouts(tables, ds, arms, products, total, test)
    tables["familywise_intervals"] = list(_familywise(
        ds, total, arms, pairs, has_micro=bool(np.any(test.labels == 1)),
    ))
    return tables
