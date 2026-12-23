"""Reduce paired E002 contrasts by view and bootstrap physical objects by class."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ivt.estimates import ci, cluster_counts

from .analysis import BOOTSTRAPS
from .effects_reads import RULES, SCORE_COLUMNS


BOOTSTRAP_SEED = 42
CORRECT = slice(len(SCORE_COLUMNS), len(SCORE_COLUMNS) + len(RULES))
VALID = slice(CORRECT.stop, CORRECT.stop + len(RULES))
ALARM = slice(VALID.stop, VALID.stop + len(RULES))


@dataclass(frozen=True, slots=True)
class View:
    view: str
    piece: str
    pair: str
    category: str
    camera: str
    visibility: str
    area: str | None


@dataclass(frozen=True, slots=True)
class Contrast:
    name: str
    role: str
    terms: tuple[tuple[str, int], ...]

    @property
    def paired(self):
        return len(self.terms) == 2


def pair(before, after, role):
    return Contrast(f"{after}-vs-{before}", role, ((before, -1), (after, 1)))


@dataclass(slots=True)
class Outcome:
    view: View
    means: np.ndarray
    transitions: np.ndarray | None
    replay_missing: bool
    unstable: bool
    gaps: tuple[str, ...]

    @property
    def stable(self):
        return not self.replay_missing and not self.unstable


def make_outcome(view, spec, paths_by_seed, readings):
    """Condition on the whole original seed schedule for each contrast."""
    paths = [[arms[arm] for arm, _ in spec.terms] for arms in paths_by_seed]
    if any(path not in readings for seed in paths for path in seed):
        return None
    scored = [[readings[path] for path in seed] for seed in paths]
    values = np.array([[result.vector for result in seed] for seed in scored])
    gaps = tuple(sorted({flag for seed in scored for result in seed for flag in result.unstable}))
    missing = any(result.missing_replay for seed in scored for result in seed)
    transitions = None
    if spec.paired:
        bins = np.stack([2 * values[:, 0, field] + values[:, 1, field]
                         for field in (CORRECT, ALARM)], axis=1)
        transitions = (bins[..., None] == np.arange(4)).mean(axis=0)
    return Outcome(view, values.mean(axis=0), transitions, missing, bool(gaps), gaps)


@lru_cache(maxsize=32)
def _bootstrap_weights(strata):
    return cluster_counts(strata, repeats=BOOTSTRAPS, seed=BOOTSTRAP_SEED)


def _intervals(values, outcomes, bootstrap):
    pieces = defaultdict(list)
    for i, outcome in enumerate(outcomes):
        pieces[outcome.view.category, outcome.view.piece].append(i)
    counts = Counter(category for category, _ in pieces)
    bounds = [None] * values.shape[1]
    if bootstrap and any(n >= 2 for n in counts.values()):
        parts = sorted(pieces.items())
        by_piece = np.array([values[indices].sum(axis=0) for _, indices in parts])
        weights = _bootstrap_weights(tuple(category for (category, _), _ in parts))
        expanded = weights @ by_piece
        lengths = weights @ np.array([len(indices) for _, indices in parts])
        bounds = [ci(expanded[:, j] / lengths) for j in range(expanded.shape[1])]
    return dict(pieces=len(pieces), pieces_by_category=dict(sorted(counts.items())),
                bootstrap_draws=BOOTSTRAPS if bounds and bounds[0] is not None else 0), bounds


def _prediction_means(scores, index, binary):
    result = {"correct": float(scores[CORRECT][index]), "valid": float(scores[VALID][index])}
    if binary:
        result["alarm"] = float(scores[ALARM][index])
    return result


def _changes(transitions):
    both_wrong, gain, loss, both_right = map(float, transitions)
    initially_correct, initially_wrong = loss + both_right, gain + both_wrong
    return dict(both_wrong=both_wrong, wrong_to_right=gain, right_to_wrong=loss, both_right=both_right,
                net=gain-loss, reference_correct=initially_correct, reference_wrong=initially_wrong,
                retention=both_right / initially_correct if initially_correct else None,
                recovery=gain / initially_wrong if initially_wrong else None)


def summarize(outcomes, spec, kind, *, bootstrap=True, categories=False):
    """Report seed-averaged view values with paired physical-object intervals."""
    if not outcomes:
        return {"n": 0, "pieces": 0, "bootstrap_draws": 0}
    outcomes = sorted(outcomes, key=lambda value: value.view.view)
    binary = kind == "binary"
    rules = RULES if binary else RULES[:2]
    coefficients = np.array([weight for _, weight in spec.terms])
    means = np.stack([value.means for value in outcomes])
    deltas = coefficients @ means
    columns = (
        [("margin", 0)] + ([("s", 1)] if binary else [])
        + [(f"correct_{rule}", CORRECT.start + i) for i, rule in enumerate(rules)]
        + ([(f"alarm_{rule}", ALARM.start + i) for i, rule in enumerate(rules)] if binary else [])
    )
    effects = deltas[:, [j for _, j in columns]]
    cluster, bounds = _intervals(effects, outcomes, bootstrap)
    by_category = defaultdict(list)
    for i, outcome in enumerate(outcomes):
        by_category[outcome.view.category].append(i)
    arms = {}
    for arm_index, ((label, _), vector) in enumerate(zip(spec.terms, means.mean(axis=0), strict=True)):
        report = {column: float(vector[j]) for j, column in enumerate(SCORE_COLUMNS)
                  if binary or column in {"margin", "option_tie", "option_near_tie"}}
        report["reads"] = {rule: _prediction_means(vector, j, binary)
                           for j, rule in enumerate(rules)}
        if categories:
            report["by_category"] = {
                key: {rule: _prediction_means(means[indices, arm_index].mean(axis=0), j, binary)
                      for j, rule in enumerate(rules)}
                for key, indices in sorted(by_category.items())
            }
        arms[label] = report
    estimates = {}
    for i, (name, _) in enumerate(columns):
        per_category = {key: dict(n=len(indices), mean=float(effects[indices, i].mean()))
                        for key, indices in sorted(by_category.items())}
        stats = dict(mean=float(effects[:, i].mean()), ci95=bounds[i],
                     class_macro=float(np.mean([v["mean"] for v in per_category.values()])))
        if categories:
            stats["by_category"] = per_category
        estimates[name] = stats
    report = dict(n=len(outcomes), **cluster, arms=arms, effects=estimates)
    if spec.paired:
        # Each seed contributes one transition for a view. The sum is in equivalent views.
        moves = np.stack([outcome.transitions for outcome in outcomes]).sum(axis=0)
        report["transitions"] = {rule: _changes(moves[0, j]) for j, rule in enumerate(rules)}
        if binary:
            report["alarm_transitions"] = {
                rule: dict(new_yes=float(moves[1, j, 1]), removed_yes=float(moves[1, j, 2]),
                           both_yes=float(moves[1, j, 3]), neither_yes=float(moves[1, j, 0]))
                for j, rule in enumerate(rules)
            }
    return report


def stability(outcomes):
    different = Counter(flag for outcome in outcomes for flag in outcome.gaps)
    return dict(stable_n=sum(o.stable for o in outcomes), unstable_n=sum(o.unstable for o in outcomes),
                missing_replay_n=sum(o.replay_missing for o in outcomes), changes=dict(sorted(different.items())))


def directional_stats(groups, signs, kind):
    """Check the prespecified signs within a view, using unrounded same-view means."""
    columns = [("margin", 0), ("strict", CORRECT.start)]
    if kind == "binary":
        columns.extend((("tau", CORRECT.start + 2), ("zero", CORRECT.start + 3)))
    aligned = np.stack([(out.means[1] - out.means[0]) * sign for out, sign in zip(groups, signs, strict=True)])
    return {name: (int(np.all(aligned[:, j] > 0)), int(np.any(aligned[:, j] < 0)))
            for name, j in columns}
