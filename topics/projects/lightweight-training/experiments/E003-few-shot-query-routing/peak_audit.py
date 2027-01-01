"""Read out P5 from accepted dev1 attempts on CPU, with one explicit P0 per peak arm."""
import argparse
from collections import Counter
from dataclasses import dataclass
from math import fsum
import os
from pathlib import Path
import re
import sys

import engine as e
import formal_stats as stats
from diagnostics import _QUADRANTS as QUADRANTS
from gpu_guard import gate
from lt.score_io import NONE
import quality
import utilization
from utilization import Pair, _check_layouts, _sha256


_RULES = ("peak", "zero", "opposite", "random", "p0")
_CONTRASTS = (
    ("zero", "peak"), ("zero", "opposite"), ("zero", "random"),
    ("peak", "opposite"), ("peak", "random"), ("p0", "peak"), ("p0", "zero"),
)
_NORM_ATOL = 1e-6
_STRATA = {"visible": 96, "normal": 48, "invisible": 48}


@dataclass(frozen=True)
class Group:
    peak: str
    p0: str

    @property
    def arms(self):
        return {rule: self.peak + "_" + rule if rule not in ("peak", "p0")
                else getattr(self, rule) for rule in _RULES}

    def design(self):
        match = re.fullmatch(r"k(16|64)\.(t2|t3)_(wide|r2)_p5_peak", self.peak)
        e.check(match is not None, f"invalid P5 peak arm: {self.peak}")
        k, stage, route = match.groups()
        expected = f"k{k}." + (f"{route}_ab" if stage == "t2" else f"t3_{route}_p0")
        e.check(self.p0 == expected, f"{self.peak} requires the explicit baseline {expected}")
        return dict(k=int(k), stage=stage, route=route)


def _check_ops():
    if os.environ.get("E003_OPS"):
        gate()


def _validate_group(panel, group, budgets):
    design = group.design()
    arms = group.arms
    peak = panel.specs[group.peak]
    p0 = panel.specs[group.p0]
    model = peak["model"]
    baseline = p0["model"]
    for rule, name in arms.items():
        spec = panel.specs[name]
        fit = spec["model"]
        weights = fit["weights"]
        control = {} if rule in ("peak", "p0") else {"output_mode": rule}
        e.check(spec["k"] == design["k"] and spec["mode"] == design["route"]
                and spec["which"] == "AB" and spec.get("position", "p0") == "p0"
                and spec.get("controls", {}) == control and spec.get("router_head") is None
                and fit["seed"] == 42 and not fit.get("native")
                and _sha256(weights["sha256"]) and _sha256(weights["weights"])
                and weights["step"] == (384 if rule == "p0" and design["stage"] == "t2" else 96),
                f"wrong locked P5 condition: {name}")
        if rule != "p0":
            e.check(fit == model and model.get("head") == "p5" and model.get("input_mode") == "peak",
                    f"unmatched peak checkpoint: {name}")
        if rule != "peak":
            _check_layouts(panel, Pair(group.peak, name), budgets)
    e.check(baseline.get("head") is None and baseline.get("input_mode") is None
            and baseline["weights"]["weights"] != model["weights"]["weights"], "wrong independent P0")

    proof = {rule: dict(adapted_matches_peak=0, final_matches_peak=0, input_matches_peak=0,
                        full_logits_match_peak=0, bf16_writes=0, max_hint_rel=None,
                        max_abs_hint_rel_delta_vs_peak=None) for rule in arms}
    for row in panel.rows:
        gid = row["group_id"]
        normal = panel.layout[group.peak][gid]
        cue = normal["hint_direction"]
        e.check(type(cue) is int and 0 <= cue < 4, f"invalid peak quadrant: {gid}")
        for rule, name in arms.items():
            item = panel.layout[name][gid]
            tag = f"{name}/{gid}"
            e.check(all(_sha256(item.get(key)) for key in ("adapted", "final", "logits_sha256")),
                    f"missing feature or logits hashes: {tag}")
            same_adapted = normal["adapted"] == item["adapted"]
            same_final = normal["final"] == item["final"]
            e.check(same_adapted or (rule == "p0" and design["stage"] == "t3"),
                    f"adapter input to the head changed: {tag}")
            for field in e.SINGLES:
                qid = row["questions"][field]["question_id"]
                a, b = (panel.pred[n][qid].get("input_sha256") for n in (group.peak, name))
                e.check(_sha256(a) and _sha256(b) and (a == b) == same_final,
                        f"packed input mismatch: {tag}/{field}")
            if rule == "p0":
                e.check(item.get("hint_rel") is None and item.get("hint_direction") is None
                        and item["final"] == item["adapted"], f"P0 applied a hint: {tag}")
            else:
                ratio = item["hint_rel"]
                e.check(item["hint_direction"] == cue and type(ratio) in (float, int)
                        and 0 <= ratio <= .100001, f"invalid recorded cue or norm: {tag}")
                if rule == "zero":
                    e.check(ratio == 0 and item["final"] == item["adapted"], f"nonzero zero replay: {tag}")
                if rule in ("opposite", "random"):
                    delta = abs(ratio - normal["hint_rel"])
                    e.check(delta <= _NORM_ATOL, f"unequal pre-rounding norm: {tag}, delta={delta:.8g}")
                    key = "max_abs_hint_rel_delta_vs_peak"
                    proof[rule][key] = max(proof[rule][key] or 0, delta)
                proof[rule]["max_hint_rel"] = max(proof[rule]["max_hint_rel"] or 0, ratio)
            proof[rule]["adapted_matches_peak"] += same_adapted
            proof[rule]["final_matches_peak"] += same_final
            proof[rule]["input_matches_peak"] += len(e.SINGLES) * same_final
            proof[rule]["full_logits_match_peak"] += normal["logits_sha256"] == item["logits_sha256"]
            proof[rule]["bf16_writes"] += item["final"] != item["adapted"]

        # The T2 adapter was frozen, so its zero replay should have the exact T1 inputs.
        if design["stage"] == "t2":
            zero, base = (panel.layout[arms[r]][gid] for r in ("zero", "p0"))
            e.check(zero["final"] == base["final"], f"frozen T2 zero and T1 inputs differ: {gid}")
    return proof


def _read(row, predictions):
    question = row["questions"]
    pred = {f: predictions[question[f]["question_id"]] for f in e.SINGLES}
    answer = {f: question[f]["option_ids"].get(pred[f]["pred"]) for f in e.SINGLES}
    alarm = answer["vis"] == "Yes"
    type_ok = answer["type"] == question["type"]["semantic_answer"]
    result = dict(alarm=alarm, type_correct=type_ok, gate=alarm and type_ok)
    if row["visibility"] == "visible":
        loc = pred["loc"]
        values = dict(zip(loc["option_order"], loc["logits"], strict=True))
        e.check(values.keys() == {*QUADRANTS, NONE}, "location options must be the four quadrants and no defect")
        specific = {direction: value for direction, value in values.items() if direction != NONE}
        winner = max(specific, key=specific.__getitem__)
        raw_correct = answer["loc"] == row["loc"]
        result.update(raw_answer=answer["loc"], first_id=loc["first_id"], raw_loc=raw_correct,
                      without_none_answer=winner, without_none_loc=winner == row["loc"],
                      raw_joint=result["gate"] and raw_correct, direction_logits=specific,
                      none_logit=values[NONE], top_tied=sum(v == specific[winner] for v in specific.values()) > 1)
    return result


def _gap(result, direction):
    logits = result["direction_logits"]
    return logits[direction] - max(logits[q] for q in QUADRANTS if q != direction)


def _cue(rule, peak, opposite):
    return {"peak": peak, "opposite": opposite}.get(rule)


def _following(items, rule):
    outputs = [case["arms"][rule] for case in items]
    result = dict(n=len(items), raw_loc=sum(x["raw_loc"] for x in outputs),
                  without_none_loc=sum(x["without_none_loc"] for x in outputs),
                  raw_joint=sum(x["raw_joint"] for x in outputs), gate=sum(x["gate"] for x in outputs),
                  raw_none=sum(x["raw_answer"] == NONE for x in outputs),
                  raw_illegal=sum(x["raw_answer"] is None for x in outputs),
                  without_none_tied=sum(x["top_tied"] for x in outputs))
    for kind in ("peak", "opposite"):
        directions = [case[kind] for case in items]
        gaps = [_gap(x, q) for x, q in zip(outputs, directions, strict=True)]
        result.update({
            kind + "_raw": sum(x["raw_answer"] == q for x, q in zip(outputs, directions, strict=True)),
            kind + "_without_none": sum(x["without_none_answer"] == q for x, q in zip(outputs, directions, strict=True)),
            kind + "_strict_top": sum(gap > 0 for gap in gaps),
            kind + "_tied_top": gaps.count(0),
            kind + "_mean_margin": fsum(gaps) / len(gaps) if gaps else None,
        })
    return result


def _transitions(items, left, right):
    pairs = [(c, c["arms"][left], c["arms"][right]) for c in items]
    for metric in ("raw_loc", "without_none_loc", "raw_joint", "gate"):
        loc = metric in ("raw_loc", "without_none_loc")
        answer = "raw_answer" if metric == "raw_loc" else "without_none_answer"
        # Treat the opposite cue as the target only when that replay is the destination.
        focus = "opposite" if right == "opposite" else "peak"
        rescued = [(a, b) for _, a, b in pairs if not a[metric] and b[metric]]
        lost = [(a, b) for _, a, b in pairs if a[metric] and not b[metric]]
        to_focus = [(a, b) for c, a, b in pairs if a[answer] != c[focus] == b[answer]] if loc else []
        from_focus = [(a, b) for c, a, b in pairs if a[answer] == c[focus] != b[answer]] if loc else []
        joint = metric == "raw_joint"
        yield dict(
            metric=metric, n=len(items), before=sum(a[metric] for _, a, _ in pairs),
            after=sum(b[metric] for _, _, b in pairs),
            rescued=len(rescued), lost=len(lost),
            retained=sum(a[metric] and b[metric] for _, a, b in pairs),
            focus=focus if loc else None,
            to_focus=len(to_focus) if loc else None, from_focus=len(from_focus) if loc else None,
            to_focus_gate_open=sum(a["gate"] and b["gate"] for a, b in to_focus) if loc else None,
            from_focus_gate_open=sum(a["gate"] and b["gate"] for a, b in from_focus) if loc else None,
            peak_to_opposite=sum(a[answer] == c["peak"] and b[answer] == c["opposite"]
                                 for c, a, b in pairs) if loc else None,
            opposite_to_peak=sum(a[answer] == c["opposite"] and b[answer] == c["peak"]
                                 for c, a, b in pairs) if loc else None,
            rescued_gate_open=sum(a["gate"] and b["gate"] for a, b in rescued) if loc else None,
            lost_gate_open=sum(a["gate"] and b["gate"] for a, b in lost) if loc else None,
            rescued_gate_only=sum(a["raw_loc"] for a, _ in rescued) if joint else None,
            lost_gate_only=sum(b["raw_loc"] for _, b in lost) if joint else None,
            rescued_loc_only=sum(a["gate"] for a, _ in rescued) if joint else None,
            lost_loc_only=sum(b["gate"] for _, b in lost) if joint else None,
            rescued_both=sum(not a["gate"] and not a["raw_loc"] for a, _ in rescued) if joint else None,
            lost_both=sum(not b["gate"] and not b["raw_loc"] for _, b in lost) if joint else None,
        )


def analyze(panel, groups):
    """Use the locked scorer's raw answers and add directional diagnostics."""
    groups = tuple(groups)
    e.check((panel.split, panel.seed, panel.reorder, panel.batch) == ("dev1", 42, False, 3)
            and Counter(r["visibility"] for r in panel.rows) == _STRATA, "requires the locked dev1 B3 strata")
    names = {name for group in groups for name in group.arms.values()}
    e.check(groups and names <= panel.specs.keys() and len({g.peak for g in groups}) == len(groups),
            "missing or duplicate P5 group")
    questions = stats._questions(panel.rows)
    budgets = stats._validate_predictions({name: panel.pred[name] for name in sorted(names)}, questions)
    tables = {"following": [], "transitions": [], "alarms": []}
    cases, checks = [], {}
    for group in groups:
        _check_ops()
        identity = dict(**group.design(), peak_arm=group.peak, p0_arm=group.p0)
        checks[group.peak] = _validate_group(panel, group, budgets)
        visible = []
        alarms = Counter()
        for row in panel.rows:
            gid = row["group_id"]
            outputs = {rule: _read(row, panel.pred[name]) for rule, name in group.arms.items()}
            for rule, result in outputs.items():
                alarms[rule, row["visibility"]] += result["alarm"]
            if row["visibility"] == "visible":
                source = panel.layout[group.peak][gid]["hint_direction"]
                peak, opposite = QUADRANTS[source], QUADRANTS[3 - source]
                for rule, result in outputs.items():
                    result.update(hint_rel=panel.layout[group.arms[rule]][gid]["hint_rel"],
                                  cue=_cue(rule, peak, opposite),
                                  peak_margin=_gap(result, peak), opposite_margin=_gap(result, opposite))
                visible.append(dict(**identity, group_id=gid, view_id=row["view_id"], category=row["category"],
                                    truth=row["loc"], peak=peak, opposite=opposite, arms=outputs))
        cases.extend(visible)
        for rule, arm in group.arms.items():
            tables["alarms"].extend(dict(**identity, rule=rule, arm=arm, stratum=s, n=n, alarms=alarms[rule, s])
                                    for s, n in _STRATA.items())
        cohorts = {"all": visible,
                   "peak_correct": [c for c in visible if c["peak"] == c["truth"]],
                   "peak_wrong": [c for c in visible if c["peak"] != c["truth"]]}
        for cohort, items in cohorts.items():
            keys = dict(**identity, cohort=cohort)
            for rule, arm in group.arms.items():
                tables["following"].append(dict(**keys, rule=rule, arm=arm,
                                                written_semantic_cue=_cue(rule, "peak", "opposite"),
                                                **_following(items, rule)))
            for left, right in _CONTRASTS:
                for row in _transitions(items, left, right):
                    tables["transitions"].append(dict(**keys, before_rule=left, after_rule=right, **row))
    return tables, cases, checks


def _report(panel, groups, out, cases_out, argv):
    tables, cases, checks = analyze(panel, groups)
    _check_ops()
    out.mkdir()
    for name, rows in tables.items():
        quality.csv_table(out / (name + ".csv"), rows)
    quality.gzwrite(cases_out, cases)
    e.write(out / "receipt.json", dict(
        split=panel.split, seed=panel.seed, reorder=panel.reorder, batch=panel.batch, strata=_STRATA,
        argv=["CUDA_VISIBLE_DEVICES=", "bash", "with-e001.sh", "-m", "peak_audit", *argv],
        group_arms={g.peak: g.arms for g in groups},
        arms={n: panel.specs[n] for g in groups for n in g.arms.values()},
        sources=panel.sources, layout_checks=checks,
        code={Path(p).name: e.digest(p) for p in (
            __file__, quality.__file__, stats.__file__, utilization.__file__, e.pos.__file__,
        )},
        outputs={p.name: e.digest(p) for p in sorted(out.glob("*.csv"))},
        per_workpiece=dict(path=str(cases_out), sha256=e.digest(cases_out), n=len(cases)),
        definitions=dict(
            raw="recorded full-vocabulary greedy answer",
            without_none="highest of four semantic quadrant logits; locked option order breaks exact ties",
            margin="quadrant logit minus highest other quadrant logit; zero is a tie for best",
            peak_correct="cohort defined by the original routed peak versus annotated quadrant",
            written_semantic_cue="peak writes the original cue; opposite writes its diagonal; random is Gaussian in feature space",
            gate="raw Yes and correct raw type on a visible workpiece",
            focus="opposite on transitions into opposite replay; original peak for other transitions",
            norm="mean per-cell FP32 hint/pre-hint norm ratio before BF16 rounding",
            equal_amplitude_atol=_NORM_ATOL,
            controls_verified="accepted checkpoint and control config, routed peak and realized FP32 hint norm",
            controls_semantics="the opposite row and Gaussian random vector are defined by the locked forward path",
            p0="independent no-head model: T1 for T2 and matched T3 P0 for T3",
            zero="same fitted P5 checkpoint with zero hint",
        ),
    ))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cases-out", type=Path, required=True, help="new external per-workpiece .json.gz file")
    parser.add_argument("--attempt", type=Path, action="append", required=True)
    parser.add_argument("--pair", nargs=2, action="append", required=True, metavar=("PEAK", "P0"))
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    e.check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run with CUDA_VISIBLE_DEVICES='' via with-e001.sh")
    groups = [Group(*pair) for pair in args.pair]
    for group in groups:
        group.design()
    _check_ops()
    cases_out = args.cases_out.resolve()
    e.check(cases_out.is_relative_to(e.ROOT.resolve()) and cases_out.name.endswith(".json.gz")
            and cases_out.parent.is_dir() and not cases_out.exists() and not args.out.exists(),
            "provide a new output directory and a new external .json.gz under the E003 run root")
    attempts = list(dict.fromkeys(path.resolve() for path in args.attempt))
    for path in attempts:
        _check_ops()
        jobs = e.read(path / "config.json")["spec"]["jobs"]
        e.check(jobs and all(j.get("module") == "study" and j.get("split") == "dev1" for j in jobs),
                f"expected an exclusively dev1 quality attempt: {path}")
    names = {name for g in groups for name in g.arms.values()}
    panel = quality.collect(attempts, names)
    _report(panel, groups, args.out, cases_out, argv)
    print(f"dev1 P5 readout for {len(groups)} group(s) written to {args.out}")


if __name__ == "__main__":
    main()
