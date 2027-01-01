"""Replay visibility and forced-specific-answer diagnostics from sealed E003 predictions.

Supply --route T1 T3_P0 T4 [POSITION_VARIANTS ...] for each fixed route/budget.
Supply --overlap LEFT_T1 RIGHT_T1 to compare the two routes' T1→T3 P0 rescues.
"""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

import engine as e
import formal_stats as stats
from lt.score_io import NONE
import quality
import utilization
from utilization import Pair, _check_layouts, collect_receipts


_DETAILS = ("type", "loc")
_EMPTY_STATES = ("both_empty", "type_empty_only", "loc_empty_only", "neither_empty")


@dataclass(frozen=True)
class Route:
    t1: str
    t3_p0: str
    t4: str
    variants: tuple = ()

    def anchors(self):
        return self.t1, self.t3_p0, self.t4

    def arms(self):
        return (*self.anchors(), *self.variants)


@dataclass(frozen=True)
class Answers:
    alarm: np.ndarray
    joint: np.ndarray
    threshold_alarm: np.ndarray
    threshold_joint: np.ndarray
    specifics: np.ndarray
    without_none: np.ndarray


def _count(mask):
    return int(np.count_nonzero(mask))


def _answers(observed):
    m = observed.metrics
    alarm, threshold_alarm = m["visible_recall"], m["threshold_visible_recall"]
    details = m["visible_type"] & m["visible_loc"]
    specifics = np.column_stack([m[f"visible_{f}_without_none"] for f in _DETAILS])
    return Answers(alarm, alarm & details, threshold_alarm, threshold_alarm & details,
                   specifics, specifics.all(axis=1))


def gate_counts(answers, states):
    """Original scoring and offline counterfactuals on the same visibility strata."""
    visible = states == "visible"
    both = answers.without_none
    silent_both = visible & ~answers.alarm & both
    record = dict(n_visible=_count(visible), both_without_none_correct=_count(visible & both),
                  raw_no_alarm_both_without_none=_count(silent_both),
                  threshold_covers_raw_silent_both=_count(silent_both & answers.threshold_alarm))
    for name, alarm, joint in (("raw", answers.alarm, answers.joint),
                               ("threshold", answers.threshold_alarm, answers.threshold_joint)):
        forced = alarm & both
        record.update({
            f"{name}_joint": _count(visible & joint),
            f"{name}_detected": _count(visible & alarm),
            f"{name}_alarm_raw_details_wrong": _count(visible & alarm & ~joint),
            f"{name}_forced_specific_joint": _count(visible & forced),
            f"{name}_alarm_specific_wrong": _count(visible & alarm & ~both),
            f"{name}_forced_rescued": _count(visible & ~joint & forced),
            f"{name}_forced_lost": _count(visible & joint & ~forced),
        })
        for stratum in ("normal", "invisible"):
            members = states == stratum
            record[f"n_{stratum}"] = _count(members)
            record[f"{name}_{stratum}_fp"] = _count(members & alarm)
    return record


def candidate_margins(question, logits):
    """Target minus no-defect and target minus strongest wrong specific candidate."""
    semantics = [question["option_ids"][letter] for letter in question["letters"]]
    target = question["target"]
    correct = float(logits[target])
    competition = [float(value) for j, value in enumerate(logits) if j != target and semantics[j] != NONE]
    return dict(vs_none=correct - float(logits[semantics.index(NONE)]),
                vs_wrong_specific=correct - max(competition) if competition else None)


def _outcome(answers, i):
    return dict(
        raw_alarm=int(answers.alarm[i]), raw_joint=int(answers.joint[i]),
        type_without_none_correct=int(answers.specifics[i, 0]),
        loc_without_none_correct=int(answers.specifics[i, 1]),
        both_without_none_correct=int(answers.without_none[i]),
        threshold_alarm=int(answers.threshold_alarm[i]), threshold_joint=int(answers.threshold_joint[i]),
    )


def _focus_case(panel, arm, row, observed, index):
    empty = [observed.states[index, column] == "negative" for column in (1, 2)]
    empty_state = _EMPTY_STATES[2 * int(not empty[0]) + int(not empty[1])]
    focus = dict(workpiece=row["group_id"], empty_state=empty_state, vis_state=observed.states[index, 0])
    for j, field in enumerate(_DETAILS, 1):
        question = row["questions"][field]
        pred = panel.pred[arm][question["question_id"]]
        focus[f"{field}_state"] = observed.states[index, j]
        for name, margin in candidate_margins(question, pred["logits"]).items():
            focus[f"{field}_{name}"] = margin
    return focus


def _margin_record(values):
    finite = [v for v in values if v is not None]
    return dict(lower=sum(v < 0 for v in finite), tied=sum(v == 0 for v in finite),
                higher=sum(v > 0 for v in finite), no_candidate=len(values) - len(finite),
                min=min(finite) if finite else None,
                median=float(np.median(finite)) if finite else None,
                max=max(finite) if finite else None)


def silent_cohorts(panel, route, scored, answers, visible):
    """Trace an arm's raw silent, both-specific-correct cases to its same-route anchors."""
    cases, traces, margins = [], [], []
    for arm in route.arms():
        view = answers[arm]
        indices = np.flatnonzero(visible & ~view.alarm & view.without_none)
        arm_cases = []
        for index in indices:
            detail = _focus_case(panel, arm, panel.rows[index], scored[arm], index)
            detail.update(focus_arm=arm, route=route.t1, threshold_alarm=int(view.threshold_alarm[index]))
            for role, anchor in zip(("t1", "t3_p0", "t4"), route.anchors(), strict=True):
                detail.update({f"{role}_{k}": v for k, v in _outcome(answers[anchor], index).items()})
            arm_cases.append((index, detail))
            cases.append(detail)

        for subset in ("all", *_EMPTY_STATES):
            cohort = [(i, d) for i, d in arm_cases if subset == "all" or d["empty_state"] == subset]
            keys = dict(route=route.t1, focus_arm=arm, empty_state=subset, n=len(cohort))
            indices = np.asarray([i for i, _ in cohort], dtype=int)
            for role, anchor in zip(("t1", "t3_p0", "t4"), route.anchors(), strict=True):
                counts = Counter()
                for i in indices:
                    counts.update(_outcome(answers[anchor], i))
                traces.append(dict(
                    **keys, anchor_role=role, anchor=anchor,
                    raw_alarm=counts["raw_alarm"], raw_joint=counts["raw_joint"],
                    type_without_none_correct=counts["type_without_none_correct"],
                    loc_without_none_correct=counts["loc_without_none_correct"],
                    both_without_none_correct=counts["both_without_none_correct"],
                    threshold_alarm=counts["threshold_alarm"], threshold_joint=counts["threshold_joint"],
                ))
            for field in _DETAILS:
                for opponent in ("none", "wrong_specific"):
                    values = [item[f"{field}_vs_{opponent}"] for _, item in cohort]
                    margins.append(dict(**keys, field=field, opponent=opponent, **_margin_record(values)))
    return cases, traces, margins


def rescue_overlap(left, right, answers, visible, workpieces):
    """Partition paired T1→T3 P0 rescue sets and recover each cohort's T1 values."""
    left_t1, right_t1 = answers[left.t1], answers[right.t1]
    left_rescue = visible & ~left_t1.joint & answers[left.t3_p0].joint
    right_rescue = visible & ~right_t1.joint & answers[right.t3_p0].joint
    both, either = left_rescue & right_rescue, left_rescue | right_rescue
    keys = dict(left_t1=left.t1, left_t3_p0=left.t3_p0, right_t1=right.t1, right_t3_p0=right.t3_p0)
    summary = dict(
        **keys, n_visible=_count(visible),
        left_rescue_denominator=_count(visible & ~left_t1.joint),
        right_rescue_denominator=_count(visible & ~right_t1.joint),
        left_rescued=_count(left_rescue), right_rescued=_count(right_rescue),
        both_rescued=_count(both), either_rescued=_count(either),
        left_only=_count(left_rescue & ~right_rescue), right_only=_count(right_rescue & ~left_rescue),
    )
    cohorts = (
        ("left_rescued", left_rescue), ("right_rescued", right_rescue), ("both", both),
        ("left_only", left_rescue & ~right_rescue), ("right_only", right_rescue & ~left_rescue),
    )
    strata = []
    for label, members in cohorts:
        for anchor, baseline in ((left.t1, left_t1), (right.t1, right_t1)):
            alarm, specific = baseline.alarm, baseline.without_none
            strata.append(dict(
                **keys, cohort=label, anchor=anchor, n=_count(members),
                raw_joint=_count(members & baseline.joint), raw_alarm=_count(members & alarm),
                type_without_none_correct=_count(members & baseline.specifics[:, 0]),
                loc_without_none_correct=_count(members & baseline.specifics[:, 1]),
                both_without_none_correct=_count(members & specific),
                alarm_and_both_correct=_count(members & alarm & specific),
                alarm_and_not_both_correct=_count(members & alarm & ~specific),
                silent_and_both_correct=_count(members & ~alarm & specific),
                silent_and_not_both_correct=_count(members & ~alarm & ~specific),
            ))
    cases = []
    for i in np.flatnonzero(either):
        case = dict(**keys, workpiece=workpieces[i], left_rescued=int(left_rescue[i]),
                    right_rescued=int(right_rescue[i]))
        for label, values in (("left", left_t1), ("right", right_t1)):
            case.update({f"{label}_baseline_{k}": v for k, v in _outcome(values, i).items()})
        cases.append(case)
    return summary, strata, cases


def analyze(panel, routes, overlaps=(), *, expected_dev1_thresholds=None):
    """Aggregate fixed comparisons over one verified panel and its matching thresholds."""
    routes, overlaps = tuple(routes), tuple(overlaps)
    names = [name for route in routes for name in route.arms()]
    e.check(panel.split in ("dev1", "dev2") and names and len(set(names)) == len(names)
            and set(names) <= panel.specs.keys(), "invalid split or unknown/duplicate route arms")
    by_t1 = {route.t1: route for route in routes}
    e.check(len(set(overlaps)) == len(overlaps) and all(
        a != b and a in by_t1 and b in by_t1 and panel.specs[a]["k"] == panel.specs[b]["k"]
        and panel.specs[a]["which"] == panel.specs[b]["which"] for a, b in overlaps
    ), "overlaps require distinct T1 anchors with matched K and reference routing support")
    questions = stats._questions(panel.rows)
    budgets = stats._validate_predictions({name: panel.pred[name] for name in names}, questions)
    coords = []
    for route in routes:
        for name in route.anchors():
            spec = panel.specs[name]
            e.check(spec.get("position", "p0") == "p0" and not spec["model"].get("head"),
                    f"trace anchor must use P0 without a position head: {name}")
        for name in route.arms()[1:]:
            spec = panel.specs[name]
            allow_position = spec.get("position", "p0") != "p0" or spec["model"].get("head") == "p4"
            pair = Pair(route.t1, name, allow_position)
            checked = _check_layouts(panel, pair, budgets)
            coords.append(dict(**asdict(pair), packed_changes_by_question=checked))

    states = np.asarray([row["visibility"] for row in panel.rows])
    workpieces = np.asarray([row["group_id"] for row in panel.rows])
    visible = states == "visible"
    scored, thresholds = {}, {}
    for arm in names:
        locked = None if panel.split == "dev1" else panel.thresholds.get(arm)
        e.check(panel.split == "dev1" or isinstance(locked, dict), f"missing locked dev1 threshold for {arm}")
        scored[arm], thresholds[arm] = stats._observations(
            panel.rows, panel.pred[arm], budgets[arm], states == "normal", workpieces, locked,
        )
    if expected_dev1_thresholds is not None:
        e.check(panel.split == "dev1" and thresholds == expected_dev1_thresholds, "sealed dev1 threshold drift")

    answers = {name: _answers(scored[name]) for name in names}
    tables = dict(
        gates=[dict(route=route.t1, arm=arm, k=budgets[arm], **gate_counts(answers[arm], states))
               for route in routes for arm in route.arms()],
        silent_cases=[], silent_trace=[], silent_margins=[], overlap=[], rescue_baselines=[], rescue_cases=[],
    )
    for route in routes:
        case, trace, margins = silent_cohorts(panel, route, scored, answers, visible)
        tables["silent_cases"].extend(case)
        tables["silent_trace"].extend(trace)
        tables["silent_margins"].extend(margins)
    for a, b in overlaps:
        summary, strata, cases = rescue_overlap(by_t1[a], by_t1[b], answers, visible, workpieces)
        tables["overlap"].append(summary)
        tables["rescue_baselines"].extend(strata)
        tables["rescue_cases"].extend(cases)
    return tables, dict(thresholds=thresholds, coordinate_changes=coords,
                        threshold_source="sealed_dev1_reverified" if expected_dev1_thresholds is not None
                        else "fitted_dev1" if panel.split == "dev1" else "locked_dev1")


def sealed_dev1_thresholds(receipts, names):
    """Reverify the thresholds recorded alongside the accepted dev1 score receipts."""
    locks = {}
    for entry in receipts:
        path = Path(entry["path"])
        raw = path.read_bytes()
        e.check(sha256(raw).hexdigest() == entry["sha256"], f"changed source receipt {path}")
        receipt = json.loads(raw)
        threshold_path = path.with_name("thresholds.json")
        raw = threshold_path.read_bytes()
        e.check(receipt["split"] == "dev1" and sha256(raw).hexdigest() == receipt["outputs"]["thresholds.json"],
                f"changed dev1 threshold evidence {threshold_path}")
        values = json.loads(raw)
        locks.update({n: values[n] for n in names.intersection(receipt["arms"])})
    e.check(locks.keys() == names, "source receipts do not cover all dev1 thresholds")
    return locks


def verify_outputs(out):
    """Verify every persisted table against the new analysis receipt."""
    out = Path(out)
    receipt = e.read(out / "receipt.json")
    e.check(bool(receipt["outputs"]), "empty gate audit outputs")
    for name, digest in receipt["outputs"].items():
        e.check(Path(name).name == name and e.digest(out / name) == digest, f"changed gate audit output {name}")
    return receipt


def report(panel, routes, overlaps, out, parents, argv):
    names = {name for route in routes for name in route.arms()}
    locked = sealed_dev1_thresholds(parents, names) if panel.split == "dev1" else None
    tables, summary = analyze(panel, routes, overlaps, expected_dev1_thresholds=locked)
    out.mkdir(exist_ok=False)
    for name, rows in tables.items():
        quality.csv_table(out / f"{name}.csv", rows)
    e.write(out / "receipt.json", dict(
        **summary, split=panel.split, seed=panel.seed, reorder=panel.reorder, batch=panel.batch,
        n_workpieces=len(panel.rows), routes=[asdict(r) for r in routes], overlaps=overlaps,
        argv=["bash", "with-e001.sh", "-m", "gate_audit", *argv], cuda_visible_devices="",
        parent_receipts=parents, sources=panel.sources,
        arms={n: panel.specs[n] for n in sorted(names)},
        prediction_input_hash_counts={n: sum("input_sha256" in p for p in panel.pred[n].values())
                                      for n in sorted(names)},
        code={Path(p).name: e.digest(p) for p in (__file__, quality.__file__, stats.__file__,
                                                  utilization.__file__)},
        row_counts={name: len(rows) for name, rows in tables.items()},
        outputs={p.name: e.digest(p) for p in sorted(out.glob("*.csv"))},
        definitions=dict(
            raw_joint="greedy first-token visibility, type and location all correct on visible workpieces",
            threshold_joint="dev1-normal 10% visibility threshold with original greedy type and location",
            forced_specific="diagnostic only; preserve each visibility gate and select type and location "
                            "by highest saved non-empty candidate logit; ties choose the first candidate",
            margins="correct specific logit minus no-defect logit or highest wrong specific logit; "
                    "ties are zero and blank means no wrong specific candidate",
            silent_cohort="visible; original visibility does not alarm, and both forced specifics are correct",
            baselines="fixed T1, T3 P0 and T4 with matching supports, raster selection and raw features",
        ),
    ))
    verify_outputs(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--receipt", type=Path, action="append", required=True)
    parser.add_argument("--route", nargs="+", action="append", required=True)
    parser.add_argument("--overlap", nargs=2, action="append", default=[], metavar=("LEFT_T1", "RIGHT_T1"))
    parser.add_argument("--split", choices=("dev1", "dev2"), default="dev1")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if any(len(r) < 3 for r in args.route):
        parser.error("--route requires T1 T3_P0 T4 and optional extra arms")
    e.check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run with CUDA_VISIBLE_DEVICES='' via with-e001.sh")
    routes = [Route(*r[:3], tuple(r[3:])) for r in args.route]
    names = {name for route in routes for name in route.arms()}
    panel, parents = collect_receipts(args.receipt, names, args.split)
    report(panel, routes, tuple(map(tuple, args.overlap)), args.out, parents, argv)
    print(panel.split, len(names), "arms verified", args.out)


if __name__ == "__main__":
    main()
