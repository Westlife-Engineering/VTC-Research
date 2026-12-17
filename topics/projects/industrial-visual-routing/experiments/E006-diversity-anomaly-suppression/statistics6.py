"""E006 calibration, point estimates, paired uncertainty and screening.

A score matrix is aligned to an E005 sample sequence (or the insertion order
of an ID-to-sample mapping) and to the supplied arm IDs. Both axes are verified
against the calibration artifact when reading back the calibration input.
"""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from stats_bootstrap6 import (
    METRICS, REPS, SEED, ProductEstimates, aggregate, intervals, product_estimates,
)
from stats_tables6 import (
    TABLE_COLUMNS, append_interpolation_totals, append_quality, append_sensitivity,
    append_sensitivity_totals,
    append_transitions, append_uncertainty,
    comparisons, interpolation_rows, screening_rows, stability_rows, table_rows,
    write_csv_atomic, write_json_atomic,
)


HERE = Path(__file__).resolve().parent
DATASETS = ("VisA", "MVTec", "KSDD2")
CALIBRATION_VERSION = "E006-normal-calibration-v1"


def _registered_arms():
    with (HERE / "matrix.csv").open(encoding="utf-8", newline="") as stream:
        main = list(csv.DictReader(stream))
    with (HERE / "industrial.csv").open(encoding="utf-8", newline="") as stream:
        external = list(csv.DictReader(stream))
    ids = tuple(row["id"] for row in main + external)
    roles = [row["role"] for row in main]
    if (len(ids), len(set(ids)), len(main), roles.count("anchor"),
        roles.count("sensitivity"), roles.count("control")) != (64, 64, 59, 11, 35, 13):
        raise ValueError("registered E006 arm inventory has drifted")
    return ids, main, external


ARM_IDS, MATRIX, INDUSTRIAL = _registered_arms()


@dataclass(frozen=True)
class Calibration:
    dataset: str
    arm_ids: tuple
    missing: dict
    input_sha256: str
    cuts: dict
    rows: tuple

    @property
    def digest(self):
        payload = _canonical_bytes(asdict(self))
        return hashlib.sha256(CALIBRATION_VERSION.encode() + b"\n" + payload).hexdigest()


@dataclass
class ScoreInput:
    samples: list
    scores: np.ndarray
    ids: set
    groups: set
    products: dict
    labels: np.ndarray
    arm_ids: tuple
    missing: dict

    @property
    def active(self):
        return tuple(arm for arm in self.arm_ids if arm not in self.missing)

    @property
    def sha256(self):
        metadata = [
            [s.get(field) for field in ("id", "category", "group_id", "source", "split",
                                       "sha256", "pixel_sha", "revision", "prompt", "texture")]
            + [int(label)] for s, label in zip(self.samples, self.labels, strict=True)
        ]
        digest = hashlib.sha256(_canonical_bytes((self.arm_ids, self.missing, metadata)))
        # An absent arm is canonical regardless of the particular NaN bit pattern.
        cols = [i for i, arm in enumerate(self.arm_ids) if arm not in self.missing]
        digest.update(np.asarray(self.scores[:, cols], dtype="<f8", order="C").tobytes())
        return digest.hexdigest()

    @property
    def active_scores(self):
        cols = [index for index, arm in enumerate(self.arm_ids) if arm not in self.missing]
        return self.scores[:, cols]


def _canonical_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def _prepare(dataset, split, samples, scores, arm_ids, missing):
    if dataset not in DATASETS:
        raise ValueError(f"unsupported dataset {dataset!r}")
    arm_ids = tuple(arm_ids)
    missing = dict(missing or {})
    if not arm_ids or not all(map(_nonempty_string, arm_ids)) or len(set(arm_ids)) != len(arm_ids):
        raise ValueError("arm IDs must be unique nonempty strings")
    if set(missing) - set(arm_ids) or not all(map(_nonempty_string, missing.values())):
        raise ValueError("each missing arm must have an explicit reason and a score column")
    if isinstance(samples, Mapping):
        if any(key != sample.get("id") for key, sample in samples.items()):
            raise ValueError("sample mapping key disagrees with the E005 sample ID")
        samples = list(samples.values())
    else:
        samples = list(samples)
    if not samples or not isinstance(scores, np.ndarray) or scores.dtype != np.float64:
        raise ValueError("a nonempty sample input and numpy.float64 score matrix are required")
    if scores.shape != (len(samples), len(arm_ids)):
        raise ValueError("score matrix shape does not match samples × arms")
    labels, groups, ids = [], {}, set()
    for sample in samples:
        sid, cat, group = (sample.get(key) for key in ("id", "category", "group_id"))
        if not all(map(_nonempty_string, (sid, cat, group))) or cat == "ALL":
            raise ValueError("invalid sample ID, product category or group ID")
        if sid in ids:
            raise ValueError(f"duplicate sample ID {sid}")
        ids.add(sid)
        if groups.setdefault(group, cat) != cat:
            raise ValueError(f"group {group} spans product categories")
        if sample.get("source", dataset) != dataset or sample.get("split", split) != split:
            raise ValueError(f"wrong dataset or split for {sid}")
        gold = sample.get("gold")
        micro = sample.get("micro", False if not gold else None)
        if gold not in (0, 1) or micro not in (0, 1) or (micro and not gold):
            raise ValueError(f"invalid gold or micro label for {sid}")
        if split == "cal" and gold:
            raise ValueError(f"calibration must be normal ({sid})")
        labels.append(0 if not gold else (1 if micro else 2))

    for index, arm in enumerate(arm_ids):
        column = scores[:, index]
        if arm in missing:
            if not np.isnan(column).all():
                raise ValueError(f"missing arm {arm} must be all NaN")
        elif not np.isfinite(column).all():
            raise ValueError(f"nonfinite or incomplete score column for {arm}")

    # Use the same ID order as E005 intervals, regardless of score producer order.
    order = sorted(range(len(samples)), key=lambda i: samples[i]["id"])
    samples = [samples[i] for i in order]
    products = defaultdict(list)
    for index, sample in enumerate(samples):
        products[sample["category"]].append(index)
    return ScoreInput(samples, scores[order], ids, set(groups), dict(sorted(products.items())),
                      np.asarray(labels, dtype=np.int8)[order], arm_ids, missing)


def _calibration(dataset, data):
    rows, cuts = [], {}
    for category, indices in data.products.items():
        part = data.scores[indices]
        n = len(indices)
        rank = (95 * n + 99) // 100
        cuts[category] = {}
        for index, arm in enumerate(data.arm_ids):
            row = dict(dataset=dataset, category=category, arm=arm, n=n, rank=rank)
            if arm in data.missing:
                rows.append(dict(row, status="missing", reason=data.missing[arm], cutoff=None,
                                 ties=None, ties_rate=None, false_positives=None, fpr=None))
                continue
            score = part[:, index]
            threshold = float(np.partition(score, rank - 1)[rank - 1])
            ties = int(np.count_nonzero(score == threshold))
            fp = int(np.count_nonzero(score > threshold))
            if not 0 < ties <= n or fp > n // 20:
                raise ValueError("invalid strict calibration operating point")
            cuts[category][arm] = threshold
            rows.append(dict(row, status="available", reason="", cutoff=threshold,
                             ties=ties, ties_rate=ties/n, false_positives=fp, fpr=fp/n))
    return Calibration(dataset, data.arm_ids, data.missing, data.sha256, cuts, tuple(rows))


def calibrate(dataset, cal_samples, cal_scores, *, arm_ids=ARM_IDS, missing=None):
    """Freeze a category × arm calibration using the normal calibration split alone."""
    return _calibration(dataset, _prepare(dataset, "cal", cal_samples, cal_scores, arm_ids, missing))


def write_calibration(path, calibration):
    """Export the frozen thresholds as JSON and return the canonical content digest."""
    write_json_atomic(
        Path(path), dict(version=CALIBRATION_VERSION, calibration_sha256=calibration.digest,
                         **asdict(calibration)), immutable=True
    )
    return calibration.digest


def read_calibration(path):
    """Read a calibration artifact and verify its recorded content digest."""
    payload = json.loads(Path(path).read_bytes())
    if payload.pop("version") != CALIBRATION_VERSION:
        raise ValueError("unsupported calibration artifact version")
    expected = payload.pop("calibration_sha256")
    payload["arm_ids"] = tuple(payload["arm_ids"])
    payload["rows"] = tuple(payload["rows"])
    calibration = Calibration(**payload)
    if calibration.digest != expected:
        raise ValueError("calibration artifact digest mismatch")
    return calibration


def analyze(calibration, cal_samples, cal_scores, test_samples, test_scores, *,
            reps=REPS, seed=SEED, focus_arms=(), all_pairs=False, test_missing=None):
    """Analyze one library with frozen cuts. All differences are left minus right.

    focus_arms specifies additional variants for new-control comparisons, for
    example the VisA screening passes when analyzing the transfer datasets.
    all_pairs adds an optional global all-pairs table to the returned tables.
    test_missing records arms whose calibration succeeded but whose test score
    column is now entirely absent. Their frozen calibration remains available.
    """
    if not isinstance(reps, int) or reps < 0 or not isinstance(seed, int) or seed < 0:
        raise ValueError("repetitions and seed must be nonnegative integers")
    dataset, arms = calibration.dataset, calibration.arm_ids
    cal = _prepare(dataset, "cal", cal_samples, cal_scores, arms, calibration.missing)
    missing = dict(test_missing or {}) | calibration.missing
    test = _prepare(dataset, "test", test_samples, test_scores, arms, missing)
    if calibration.digest != _calibration(dataset, cal).digest:
        raise ValueError("calibration inputs or frozen thresholds changed")
    if cal.ids & test.ids or cal.groups & test.groups:
        raise ValueError("calibration and test share an ID or group")
    if cal.products.keys() != test.products.keys():
        raise ValueError("calibration and test product sets differ")
    focus_arms = set(focus_arms)
    if not focus_arms <= set(arms):
        raise ValueError("focus arms must be on the score table")

    tables = table_rows()
    tables["thresholds"].extend(calibration.rows)
    tables["analysis"].append(dict(
        dataset=dataset, calibration_sha256=calibration.digest, cal_input_sha256=cal.sha256,
        test_input_sha256=test.sha256, repetitions=reps, seed=seed, confidence=.95,
        n_cal=len(cal.samples), n_test=len(test.samples), products=len(test.products),
        arms=len(arms), available_arms=len(test.active), comparison_direction="left minus right",
    ))
    for arm in arms:
        tables["availability"].append(dict(
            dataset=dataset, arm=arm, status="missing" if arm in missing else "available",
            reason=missing.get(arm, ""),
            missing_phase="cal" if arm in calibration.missing else ("test" if arm in missing else ""),
        ))
    if not test.active:
        tables["screening"].extend(screening_rows(dataset, "ALL", {}, (), MATRIX, missing))
        return tables

    cal_rng, test_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    raw_cal = cal.scores[:, [i for i, arm in enumerate(arms) if arm not in missing]]
    raw_test = test.active_scores
    alarms = np.empty(raw_test.shape, dtype=bool)
    products = {}
    for category, ti in test.products.items():
        ci = cal.products[category]
        thresholds = np.array([calibration.cuts[category][arm] for arm in test.active])
        y = test.labels[ti]
        c_groups = [cal.samples[i]["group_id"] for i in ci]
        t_groups = [test.samples[i]["group_id"] for i in ti]
        c_scores, t_scores = raw_cal[ci], raw_test[ti]
        local_alarms = t_scores > thresholds
        alarms[ti] = local_alarms
        result = product_estimates(
            c_scores, t_scores, y, c_groups, t_groups, thresholds, reps, cal_rng, test_rng
        )
        products[category] = result
        textured = np.array([test.samples[i].get("texture") == "high" for i in ti]) & (y == 0)
        product_values = result.values
        append_quality(tables, dataset, category, test.active, product_values, [result],
                       local_alarms, textured)
        append_uncertainty(tables["arm_intervals"], dataset, category, test.active, product_values)
        append_sensitivity(tables["threshold_sensitivity"], dataset, category, "cal",
                           test.active, c_scores, cal.labels[ci], thresholds)
        append_sensitivity(tables["threshold_sensitivity"], dataset, category, "test",
                           test.active, t_scores, y, thresholds)
        tables["interpolation"].extend(interpolation_rows(dataset, category, test.active, t_scores, y))

    append_sensitivity_totals(tables["threshold_sensitivity"])
    append_interpolation_totals(tables["interpolation"])
    total = aggregate(list(products.values()))
    textured = np.array([row.get("texture") == "high" for row in test.samples]) & (test.labels == 0)
    append_quality(tables, dataset, "ALL", test.active, total, list(products.values()), alarms, textured)
    append_uncertainty(tables["arm_intervals"], dataset, "ALL", test.active, total)

    gate = screening_rows(dataset, "ALL", total, test.active, MATRIX, missing,
                          has_micro=bool(np.any(test.labels == 1)),
                          has_normals=bool(np.any(test.labels == 0)))
    tables["screening"].extend(gate)
    tables["stability"].extend(stability_rows(dataset, gate, MATRIX))
    passing = {r["arm"] for r in gate if r["status"] == "pass"}
    scheduled = comparisons(MATRIX, INDUSTRIAL, arms, focus_arms | passing)
    _paired(tables["paired_intervals"], dataset, total, test.active, scheduled, missing)
    primary = {row["id"]: row["compare_to"] for row in (*MATRIX, *INDUSTRIAL)}
    product_pairs = [(a, b) for a, b in scheduled if b in ("ST", "AN", primary.get(a))]
    for category, result in products.items():
        _paired(tables["product_paired_intervals"], dataset, result.values, test.active,
                product_pairs, missing, category=category)
    append_transitions(tables["transitions"], dataset, test.active, scheduled, missing,
                       alarms, test.labels)
    for omitted in products:
        kept = [item for product, item in products.items() if product != omitted]
        if not kept:
            tables["leave_one_product"].extend(
                dict(dataset=dataset, omitted=omitted, arm=arm, micro=0, normal=0, positive=0)
                for arm in test.active
            )
            tables["screening"].extend(screening_rows(
                dataset, omitted, {}, (), MATRIX, {arm: "no products remain" for arm in arms}
            ))
            continue
        # Leave-one-product estimates keep the original thresholds for retained products.
        observed = [ProductEstimates(item.counts[:1], item.totals[:1], item.auroc[:1], item.ap[:1])
                    for item in kept]
        estimate = aggregate(observed)
        totals = np.sum([item.totals[0] for item in kept], axis=0)
        for index, arm in enumerate(test.active):
            tables["leave_one_product"].append(dict(
                dataset=dataset, omitted=omitted, arm=arm, micro=int(totals[0]),
                normal=int(totals[1]), positive=int(totals[2]), **{
                    metric: _finite(values[0, index]) for metric, values in estimate.items()
                }
            ))
        tables["screening"].extend(screening_rows(
            dataset, omitted, estimate, test.active, MATRIX, missing,
            has_micro=bool(totals[0]), has_normals=bool(totals[1]),
        ))
    if all_pairs:
        pairs = [(left, right) for i, left in enumerate(arms) for right in arms[:i]]
        _paired(tables["all_pair_intervals"], dataset, total, test.active, pairs, missing)
    return tables


def _finite(value):
    return float(value) if np.isfinite(value) else None


def _paired(out, dataset, estimates, arms, pairs, missing, *, category=None):
    available = {arm: index for index, arm in enumerate(arms)}
    left = np.array([available[a] for a, b in pairs if a in available and b in available], dtype=int)
    right = np.array([available[b] for a, b in pairs if a in available and b in available], dtype=int)
    estimates_by_metric = {}
    for metric in METRICS:
        diff = estimates[metric][:, left] - estimates[metric][:, right]
        lo, hi, valid = intervals(diff)
        estimates_by_metric[metric] = diff[0], lo, hi, valid

    active_index = 0
    for a, b in pairs:
        scope = {} if category is None else {"category": category}
        reason = "; ".join(f"{arm}: {missing[arm]}" for arm in (a, b) if arm in missing)
        if reason:
            out.append(dict(dataset=dataset, left=a, right=b, status="missing", reason=reason, **scope))
            continue
        row = dict(dataset=dataset, left=a, right=b, status="available", reason="", **scope)
        for metric, arrays in estimates_by_metric.items():
            point, low, high, valid = (column[active_index] for column in arrays)
            row.update({f"{metric}_delta": _finite(point), f"{metric}_low": _finite(low),
                        f"{metric}_high": _finite(high), f"{metric}_valid": int(valid)})
        out.append(row)
        active_index += 1


def write_tables(out_dir, tables):
    """Write reproducible, fixed-schema UTF-8 CSVs for one analyzed library."""
    if set(tables) != set(TABLE_COLUMNS):
        raise ValueError("unexpected analysis table inventory")
    written = {}
    for name, rows in tables.items():
        if name == "all_pair_intervals" and not rows:
            continue
        path = Path(out_dir) / f"{name}.csv"
        write_csv_atomic(path, rows, TABLE_COLUMNS[name])
        written[name] = path
    return written


def write_thresholds(path, calibration):
    """Write the independent calibration table without reading test predictions."""
    write_csv_atomic(Path(path), calibration.rows, TABLE_COLUMNS["thresholds"], immutable=True)
    return Path(path)
