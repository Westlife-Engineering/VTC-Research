"""Summarize strict same-view type and location correctness in verified E002 receipts."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
from io import TextIOWrapper
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from ivt import estimates
from ivt.spec import digest, put, sha

from . import receipts
from .effects import (Analysis, COMPARISONS, CONTEXT, EXACT_ONLY, Eligibility, Scope, _arms, _contrast_specs,
                      _scope, _writer)
from .effects_reads import require
from .effects_stats import CORRECT, View, _changes, _intervals, pair, stability
from .editplan import DIVISORS, SELECTORS
from .geometry import INTERVENTION_SPLITS
from .operators import SEEDS


SCHEMA = "e002-automatic-type-location-joint-v1"
KINDS = ("type", "location")
METRIC = "same-view-type-and-location"
STATES = ("both_wrong", "location_only", "type_only", "both_correct")
FULL_REMOVE = "background-full-remove"
QUESTION_GAPS = {
    "same-view-defect-and-structure": "missing-structure-ground-truth",
    "relation": "missing-manual-reference-and-truth",
    "structure": "missing-structure-ground-truth",
}


@dataclass(frozen=True, slots=True)
class JointOutcome:
    view: View
    means: np.ndarray
    transitions: np.ndarray | None
    replay_missing: bool
    gaps: tuple[str, ...]

    @property
    def unstable(self):
        return bool(self.gaps)

    @property
    def stable(self):
        return not (self.replay_missing or self.unstable)


def _joint_outcome(view, spec, arms_by_seed, scored):
    paths = [[arms[arm] for arm, _ in spec.terms] for arms in arms_by_seed]
    by_kind = [scored[kind] for kind in KINDS]
    if any(path not in scores for scores in by_kind for row in paths for path in row):
        return None
    reads = [[[scores[path] for scores in by_kind] for path in row] for row in paths]
    states = np.array([[2 * int(type_read.vector[CORRECT.start]) + int(location_read.vector[CORRECT.start])
                        for type_read, location_read in row] for row in reads])
    means = (states[..., None] == np.arange(len(STATES))).mean(axis=0)
    transitions = None
    if spec.paired:
        before, after = (states == 3).T
        bins = 2 * before + after
        transitions = (bins[:, None] == np.arange(4)).mean(axis=0)
    gaps = set()
    replay_missing = False
    for row in reads:
        for path in row:
            for kind, read in zip(KINDS, path, strict=True):
                gaps.update(f"{kind}/{flag}" for flag in read.unstable)
                replay_missing |= read.missing_replay
    return JointOutcome(view, means, transitions, replay_missing, tuple(sorted(gaps)))


def _arm_rates(values):
    rates = dict(zip(STATES, map(float, values), strict=True))
    rates["only_one_correct"] = rates["type_only"] + rates["location_only"]
    return rates


def _joint_summary(outcomes, spec, *, categories=False):
    if not outcomes:
        return dict(n=0, pieces=0, bootstrap_draws=0)
    ordered = sorted(outcomes, key=lambda o: o.view.view)
    means = np.stack([o.means for o in ordered])
    coefficients = [weight for _, weight in spec.terms]
    deltas = np.asarray(coefficients) @ means
    joint_delta = deltas[:, -1]
    cluster, bounds = _intervals(joint_delta[:, None], ordered, True)
    arms = [arm for arm, _ in spec.terms]
    by_category = defaultdict(list)
    for i, outcome in enumerate(ordered):
        by_category[outcome.view.category].append(i)
    report = dict(n=len(ordered), **cluster,
                  arms={arm: _arm_rates(values) for arm, values in zip(arms, means.mean(axis=0), strict=True)},
                  both_correct_effect=dict(mean=float(joint_delta.mean()), ci95=bounds[0],
                                           class_macro=float(np.mean([joint_delta[indices].mean()
                                                                     for indices in by_category.values()]))))
    if categories:
        report["by_category"] = {
            category: dict(n=len(indices), both_correct_effect=float(joint_delta[indices].mean()),
                           arms={arm: _arm_rates(values) for arm, values
                                 in zip(arms, means[indices].mean(axis=0), strict=True)})
            for category, indices in sorted(by_category.items())
        }
    if spec.paired:
        report["transitions"] = _changes(np.stack([o.transitions for o in ordered]).sum(axis=0))
    return report


def _exact_scope_varies(name, scope):
    return name in EXACT_ONLY and len(set(scope)) != 1


def _specs(name, scope):
    specs = _contrast_specs(name, scope)
    if name == FULL_REMOVE:
        return (*specs, *(pair("original", arm, "original-reference") for arm in ("high-similarity", "ordinary")))
    return specs


class JointAnalysis(Analysis):
    """Reuse Effects view validation and subset rules while publishing only joint aggregates."""

    def __init__(self, threshold, band, output):
        super().__init__(threshold, band, output | {"replay-details": lambda _: None, "replays": lambda _: None})
        self.question_kinds = {}

    def add(self, item):
        plan = item["plan"]
        case = plan["case"]
        require(case["split"] in INTERVENTION_SPLITS and case["annotation"] == "automatic-proxy",
                "Expected the frozen automatic design or review intervention panel")
        questions = {q["kind"]: q for q in item["questions"]}
        require(questions.keys() <= {"binary", *KINDS}, "Expected the frozen automatic question kinds")
        if set(KINDS) <= questions.keys():
            visual = {row["visual_hash"] for kind in KINDS for row in questions[kind]["answers"].values()}
            require(len(visual) <= 1, "The type and location questions used different original visual tensors")
        super().add(item)
        self.question_kinds[plan["view_id"]] = frozenset(questions)

    def _record(self, view, plan, ident, rows, scored, qids, path_coverage):
        _, _, name = ident
        scope = tuple(Scope.from_row(row) for row in rows)
        arms = [_arms(row) for row in rows]
        require(name in CONTEXT or all(row.keys() == arms[0].keys() for row in arms),
                "Intervention arm labels changed across seeds")
        both_questions = set(KINDS) <= scored.keys()
        all_paths = set().union(*(row.values() for row in arms))
        observed = both_questions and all(all_paths <= scored[kind].keys() for kind in KINDS)
        self.coverage[ident][view.view] = Eligibility(scope, set(), observed, {})
        if both_questions and not _exact_scope_varies(name, scope):
            for spec in _specs(name, scope):
                self.effects[ident, spec, METRIC][view.view] = (scope, _joint_outcome(view, spec, arms, scored))

    def _coverage(self, slices, planned, full_count):
        for selector in sorted(self.selectors):
            for divisor in DIVISORS:
                for name in COMPARISONS:
                    options = self.coverage[selector, divisor, name]
                    for (visibility, area), roster in sorted(slices.items()):
                        records = {v: options[v] for v in roster}
                        with_questions = {v for v in roster if set(KINDS) <= self.question_kinds[v]}
                        eligible = {v for v in records if records[v].scope is not None}
                        joint_eligible = with_questions & eligible
                        exact_excluded = sum(_exact_scope_varies(name, records[v].scope) for v in joint_eligible)
                        self.output["coverage"](dict(
                            selector=selector, divisor=divisor, comparison=name, visibility=visibility, area=area,
                            views=len(roster), frozen_views=full_count if area == "all" else None,
                            type_present=sum("type" in self.question_kinds[v] for v in roster),
                            location_present=sum("location" in self.question_kinds[v] for v in roster),
                            missing_type=sum("type" not in self.question_kinds[v] for v in roster),
                            missing_location=sum("location" not in self.question_kinds[v] for v in roster),
                            both_questions=len(with_questions), edit_eligible=len(eligible),
                            edit_excluded=len(roster) - len(eligible),
                            edit_excluded_reasons=dict(Counter(reason for row in records.values()
                                                               for reason in row.reasons)),
                            joint_edit_eligible=len(joint_eligible), varying_seed_exact_scope=exact_excluded,
                            joint_scope_eligible=len(joint_eligible) - exact_excluded,
                            joint_scope_fraction_of_frozen=(len(joint_eligible) - exact_excluded) / full_count
                            if area == "all" else None,
                            observed_all_arms=sum(records[v].observed and not _exact_scope_varies(name, records[v].scope)
                                                  for v in joint_eligible),
                        ))

    def _stat(self, key, candidates, subset, visibility, area, scope, *, stable_ids=None):
        (selector, divisor, comparison), spec, _ = key
        first = [o for _, o in candidates.values() if o is not None]
        stable = [o for o in first if o.stable and (stable_ids is None or o.view.view in stable_ids)]
        report = _joint_summary(first, spec, categories=area == "all" and subset == "available")
        sensitivity = None if len(first) == len(stable) else _joint_summary(stable, spec)
        self.output["effects"](dict(selector=selector, divisor=divisor, comparison=comparison, visibility=visibility,
                                    area=area, subset=subset, scope=_scope(scope), contrast=spec.name,
                                    contrast_role=spec.role, terms=spec.terms, eligible=len(candidates),
                                    missing_initial=len(candidates) - len(first), **stability(first),
                                    sensitivity_n=len(stable), first=report, stable=sensitivity))

    def _direction_tables(self, slices):
        # The primary Effects direction tables use the individual question and alarm readouts.
        return


def _parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--e001-runs", type=Path)
    p.add_argument("--panel", type=Path, default=receipts.DESIGN)
    p.add_argument("--panel-sha256", default=receipts.DESIGN_SHA)
    p.add_argument("--calibration-sha256", required=True)
    p.add_argument("--final-sha256")
    p.add_argument("--prelock-sha256")
    p.add_argument("--scope", choices=("quick", "all"), required=True)
    p.add_argument("--selectors", choices=SELECTORS, nargs="+", default=list(SELECTORS))
    p.add_argument("--receipts-evidence", type=Path)
    p.add_argument("--receipts-evidence-sha256")
    return p


def _source_proof(args, runs_sha):
    if args.receipts_evidence is None:
        return None
    payload = args.receipts_evidence.read_bytes()

    require(sha256(payload).hexdigest() == args.receipts_evidence_sha256,
            "The source Effects evidence SHA-256 changed")
    proof = json.loads(payload)
    require(isinstance(proof, dict) and proof.get("analysis") == "effects" and proof.get("scope") == args.scope
            and proof.get("cohort") == args.panel_sha256 and proof.get("selectors") == args.selectors
            and proof.get("calibration") == args.calibration_sha256 and proof.get("runs_sha256") == runs_sha,
            "The source Effects evidence is for a different scope, cohort, calibration or run list")
    return proof


def _launch(args):
    require(__debug__, "Run with Python assertions enabled for full receipt verification")
    methods = tuple(args.selectors)
    require(methods == tuple(s for s in SELECTORS if s in methods) and ("s0" in methods) == bool(args.final_sha256),
            "Use the frozen selector order and provide the S0 endpoint exactly when S0 is selected")
    for fingerprint in (args.panel_sha256, args.calibration_sha256, args.final_sha256, args.prelock_sha256,
                        args.receipts_evidence_sha256):
        require(fingerprint is None or re.fullmatch(r"[0-9a-f]{64}", fingerprint),
                "Expected a lowercase SHA-256 for each locked input")
    sealed = args.panel_sha256 != receipts.DESIGN_SHA
    require((args.e001_runs is None) == sealed and bool(args.prelock_sha256) == sealed
            and (not sealed or args.scope == "all"),
            "Development requires E001 rereads, and sealed review requires a prelock and full scope")
    require(bool(args.receipts_evidence) == bool(args.receipts_evidence_sha256),
            "Provide both the source Effects evidence and its SHA-256")
    output = args.output
    require(not output.exists() and not output.is_symlink(), "Use a new joint diagnostic output directory")
    run_list = args.runs.read_bytes()
    runs_sha = sha256(run_list).hexdigest()
    proof = _source_proof(args, runs_sha)
    jobs = [s.strip() for s in run_list.decode().splitlines() if s.strip()]
    require(jobs and len(jobs) == len(set(jobs)), "Expected a list of unique E002 run IDs")
    panel, threshold, band = receipts.reviewed_panel(args.panel, args.panel_sha256, methods, args.final_sha256,
                                                     args.calibration_sha256, args.prelock_sha256)
    require(panel.sealed == sealed, "The verified cohort role changed")
    e001_runs_sha = None if sealed else sha(args.e001_runs)
    ref, original_runs = (None, []) if sealed else receipts.originals(args.e001_runs)
    require(sealed or sha(args.e001_runs) == e001_runs_sha, "The E001 run listing changed during verification")
    names = panel.selected(args.scope, 0, 1)
    ledger, evidence = {}, []
    rows = receipts.collect(jobs, panel, methods, threshold, band, args.calibration_sha256, args.final_sha256,
                            ref, ledger, evidence, names)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".e002-auto-joint-", dir=output.parent) as staging:
        root = Path(staging) / "auto-joint"
        root.mkdir()
        effects, coverage = root / "contrasts.jsonl.gz", root / "coverage.jsonl"
        with (effects.open("xb") as target,
              gzip.GzipFile(filename="", fileobj=target, mode="wb", mtime=0) as compressed,
              TextIOWrapper(compressed, encoding="utf-8") as contrasts,
              coverage.open("x", encoding="utf-8") as coverage_stream):
            analysis = JointAnalysis(threshold, band,
                                     {"effects": _writer(contrasts), "coverage": _writer(coverage_stream)})
            for item in rows:
                analysis.add(item)
            summary = analysis.finish()
        if proof is not None:
            observed = dict(jobs=evidence, e001=original_runs, comparisons=ledger, images=len(names))
            require(all(digest(value) == digest(proof.get(key)) for key, value in observed.items()),
                    "The fully reverified raw inputs disagree with the source Effects evidence")
        require(summary["views"] == len(names) and summary["split"] == ("sealed-review" if sealed else "design"),
                "The analyzed views must belong to the verified cohort and split")
        summary.update(schema=SCHEMA, metric=METRIC, question_kinds=KINDS, generation_rule="strict",
                       scope=args.scope, missing_manual_metrics=QUESTION_GAPS,
                       data_unit="view with both frozen truths; resample physical objects within category",
                       scope_gaps={name: "varying seed scope counted in coverage only" for name in EXACT_ONLY},
                       analysis_code_sha256={
                           **{name: sha(Path(__file__).with_name(name)) for name in
                              ("auto_joint.py", "receipts.py", "analysis.py", "effects.py",
                               "effects_reads.py", "effects_stats.py")},
                           "ivt/estimates.py": sha(Path(estimates.__file__)),
                       },
                       files={f.name: dict(bytes=f.stat().st_size, sha256=sha(f)) for f in (effects, coverage)})
        put(root / "summary.json", summary)
        proof_data = dict(scope=args.scope, cohort=panel.sha, sealed=sealed, images=len(names), selectors=methods,
                          calibration=args.calibration_sha256, final=args.final_sha256, prelock=args.prelock_sha256,
                          runs_sha256=runs_sha, e001_runs_sha256=e001_runs_sha,
                          e001_receipts_sha256=digest(original_runs), e001_comparisons=ledger,
                          effects_evidence_sha256=args.receipts_evidence_sha256,
                          jobs=[{key: row[key] for key in ("run_id", "launcher_sha256", "protocol", "summary")}
                                for row in evidence],
                          wrapper_sha256=sha(Path(receipts.__file__)), summary_sha256=sha(root / "summary.json"))
        put(root / "evidence.json", proof_data)
        require(not output.exists() and not output.is_symlink(), "Joint diagnostic output directory appeared")
        root.rename(output)
    return sha(output / "evidence.json")


def main(argv=None):
    print("evidence", _launch(_parser().parse_args(argv)), flush=True)


if __name__ == "__main__":
    main()
