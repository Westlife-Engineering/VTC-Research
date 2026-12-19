"""Pair by frozen question IDs before averaging seeds or bootstrapping pieces."""
from collections import defaultdict
from dataclasses import asdict, dataclass
import math
from typing import Mapping

import numpy as np

from .geometry import Case, INTERVENTION_SPLITS
from .host_records import HostRecord, Request
from .operators import Comparison, SEEDS, Stratum


REPLAYS = 3
BOOTSTRAPS = 2000


def _image_registry(cases):
    by_image = {}
    for case in cases:
        if by_image.setdefault(case.image, case) != case:
            raise ValueError("One image cannot have multiple case or piece identities")
    return by_image


def inventory(cases: tuple[Case, ...], comparisons: Mapping, selectors: tuple[str, ...]) -> dict:
    """Report overall feasibility and exact per-stratum overlap for the frozen roster."""
    by_image = _image_registry(cases)
    if not cases or len(by_image) != len(cases) or not selectors or len(set(selectors)) != len(selectors):
        raise ValueError("Expected frozen unique image and selector inventories")
    if len({(c.split, c.annotation, c.revision, c.visibility, c.grid.shape) for c in cases}) != 1:
        raise ValueError("Keep splits, revisions, annotation, visibility and grid strata separate")
    expected = {(c.image, selector, seed) for c in cases for selector in selectors for seed in SEEDS}
    if set(comparisons) != expected:
        raise ValueError("Missing or unexpected eligibility records")
    for (image, selector, seed), row in comparisons.items():
        if (not isinstance(row, Comparison) or row.case != by_image[image]
                or row.seed != seed or row.selector != selector):
            raise ValueError("Eligibility record does not match its frozen case and seed")
    if len({(row.name, row.divisor, row.geometry_source) for row in comparisons.values()}) != 1:
        raise ValueError("Summarize one comparison, budget and geometry source at a time")
    out = {}
    strata = defaultdict(lambda: {selector: set() for selector in selectors})
    for selector in selectors:
        eligible = []
        excluded = {}
        for case in cases:
            rows = [comparisons[case.image, selector, seed] for seed in SEEDS]
            if len({row.original for row in rows}) != 1:
                raise ValueError("Intervention seeds must share the same original set")
            reasons = [row.reason for row in rows]
            if any(reasons):
                excluded[case.image] = dict(zip(SEEDS, reasons))
                continue
            scope = {row.stratum for row in rows}
            if len(scope) != 1:
                raise ValueError("One image and selector cannot change dose or intervention length across seeds")
            strata[scope.pop()][selector].add(case.image)
            eligible.append(case.image)
        out[selector] = {"eligible": sorted(eligible), "excluded": excluded,
                         "eligible_count": len(eligible), "total": len(cases)}
    overlap = set.intersection(*(set(row["eligible"]) for row in out.values()))
    by_stratum = []
    for scope, by_selector in sorted(strata.items(), key=lambda item: repr(item[0])):
        by_stratum.append({"scope": asdict(scope), "selectors": {s: sorted(ids) for s, ids in by_selector.items()},
                           "common": sorted(set.intersection(*by_selector.values()))})
    return {"selectors": out, "common_eligible": sorted(overlap), "strata": by_stratum, "total": len(cases)}


@dataclass(frozen=True)
class Question:
    id: str
    case: Case
    kind: str
    options: tuple[str, ...]
    option_ids: tuple[int, ...]
    truth: str
    request: Request

    def __post_init__(self):
        if (not isinstance(self.id, str) or not self.id.strip() or self.kind not in {"binary", "type", "location", "relation", "structure"}
                or len(self.options) < 2 or self.truth not in self.options
                or len(set(self.options)) != len(self.options) or len(self.option_ids) != len(self.options)
                or any(type(i) is not int or i < 0 for i in self.option_ids)
                or len(set(self.option_ids)) != len(self.option_ids)):
            raise ValueError("Require one frozen question, ordered options, unique option IDs, and truth")
        if (not isinstance(self.request, Request) or self.request.image_id != self.case.image
                or self.request.question_id != self.id or self.request.source_hw != self.case.grid.source_hw):
            raise ValueError("Question must match its frozen image, prompt and request ID")
        if self.kind in {"relation", "structure"} and self.case.annotation != "annotated":
            raise ValueError("Structure and relation questions require the annotated stratum")
        if self.kind == "binary":
            expected = "Yes" if self.case.visibility == "visible" else "No"
            if self.options != ("Yes", "No") or self.option_ids != (9454, 2753) or self.truth != expected:
                raise ValueError("Binary truth and token readout must match the verified current view")
        elif any(len(o) != 1 or o not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" for o in self.options):
            raise ValueError("Multiple-choice responses must be ASCII option letters")


@dataclass(frozen=True)
class Readout:
    parsed: str | None
    correct: bool
    option_logits: tuple[float, ...]
    margin: float
    option_tie: bool
    log_probabilities: tuple[float, float] | None = None
    s: float | None = None
    threshold: float | None = None

    @property
    def centered(self):
        return None if self.threshold is None else self.s - self.threshold

    @property
    def alarm(self):
        return None if self.threshold is None else self.s > self.threshold

    @property
    def zero_alarm(self):
        return None if self.s is None else self.s > 0

    def trace(self) -> dict:
        row = asdict(self)
        if self.threshold is not None:
            row.update(centered=self.centered, alarm=self.alarm, zero_alarm=self.zero_alarm,
                       threshold_equal=self.centered == 0, zero_equal=self.s == 0)
        return row


@dataclass(frozen=True)
class Observation:
    question: Question
    comparison: Comparison
    arm: str
    reading: Readout


def _check_selection(case: Case, selected: tuple[int, ...] | None, result: Mapping):
    n = case.grid.n
    expected_grid = [[1, 2 * case.grid.shape[0], 2 * case.grid.shape[1]]]
    expected_k = n if selected is None else len(selected)
    actual = result["selected"]
    if (result["grid"] != expected_grid or result["n"] != n or result["k"] != expected_k
            or result["reference_n"] != 0 or (actual is None) != (selected is None)
            or (selected is not None and tuple(actual) != selected)):
        raise ValueError("Recorded query grid, budget or selected rows differ from the frozen arm")


def _binary_values(result):
    if tuple(result["option_ids"]) != (9454, 2753):
        raise ValueError("Binary record must preserve the verified Yes/No option order")
    probs = float(result["yes"]), float(result["no"])
    s = float(result["s"])
    if not all(map(math.isfinite, (*probs, s))) or s != probs[0] - probs[1]:
        raise ValueError("Require the unrounded difference of finite Yes/No log-probabilities")
    return probs, s


def score(question: Question, record: HostRecord, *, comparison: Comparison, arm: str, threshold=None) -> Observation:
    """Bind a host generation record and its exact original-row subsequence to a question and arm."""
    if not isinstance(record, HostRecord):
        raise ValueError("Scoring requires a bound HostRecord")
    result = record.result_for(question.request, arm)
    if question.case != comparison.case:
        raise ValueError("Question case does not match the frozen intervention")
    if question.kind in {"structure", "relation"} and question.id not in comparison.protected_questions:
        raise ValueError("Structure and relation question must have a registered protected region")
    _check_selection(question.case, comparison.selected(arm), result)
    if (result["stop"] not in {"eos", "limit"} or result["nt"] != len(result["generated_ids"])
            or tuple(result["option_ids"]) != question.option_ids or not isinstance(result["raw_response"], str)
            or not isinstance(result["generated_ids"], (tuple, list)) or not result["generated_ids"]):
        raise ValueError("Require the full generation record and its verified option order")
    logits = tuple(map(float, result["option_logits"]))
    if len(logits) != len(question.options) or not all(map(math.isfinite, logits)):
        raise ValueError("Missing or invalid option logits")
    text = result["raw_response"].strip()
    limit = 32 if question.kind == "binary" else 8
    if len(result["generated_ids"]) > limit:
        text = ""
    best = max(logits)
    correct_index = question.options.index(question.truth)
    margin = logits[correct_index] - max(x for j, x in enumerate(logits) if j != correct_index)
    if question.kind != "binary":
        parsed = text if text in question.options else None
        reading = Readout(parsed, parsed == question.truth, logits, margin, logits.count(best) > 1)
    else:
        probs, s = _binary_values(result)
        if threshold is None or not math.isfinite(threshold):
            raise ValueError("Require the fixed finite binary threshold")
        parsed = {"yes": "Yes", "no": "No"}.get(text.casefold())
        reading = Readout(parsed, parsed == question.truth, logits, margin, logits.count(best) > 1,
                          probs, s, float(threshold))
    return Observation(question, comparison, arm, reading)


@dataclass(frozen=True)
class CalibrationView:
    case: Case
    request: Request
    full_results: tuple[HostRecord, ...]


def _nearest_rank_95(values):
    values = sorted(values)
    if not values or not all(map(math.isfinite, values)):
        raise ValueError("Require finite calibration values")
    return values[math.ceil(0.95 * len(values)) - 1]


def _calibration_scores(views, evaluated, count, *, normal_only):
    if not evaluated or any(c.split not in INTERVENTION_SPLITS for c in evaluated):
        raise ValueError("Require the complete evaluation case roster")
    eval_images = _image_registry(evaluated)
    eval_pieces = {case.piece for case in evaluated}
    revisions = {case.revision for case in evaluated}
    if len(revisions) != 1:
        raise ValueError("Calibration requires one evaluation dataset revision")
    seen_pieces, seen_images = set(), set()
    for row in views:
        if not isinstance(row, CalibrationView):
            raise ValueError("Require an identified calibration view and its Full records")
        case = row.case
        if (case.split != "calibration" or case.revision not in revisions
                or case.image in eval_images or case.image in seen_images
                or case.piece in eval_pieces or case.piece in seen_pieces
                or (normal_only and case.visibility != "normal")):
            raise ValueError("Require a distinct held-out calibration view and physical piece of the expected kind")
        if (not isinstance(row.request, Request) or row.request.image_id != case.image
                or row.request.source_hw != case.grid.source_hw):
            raise ValueError("Calibration view does not match its frozen request")
        if len(row.full_results) != count:
            raise ValueError("Unexpected number of calibration readings")
        seen_images.add(case.image)
        seen_pieces.add(case.piece)
        scores = []
        for record in row.full_results:
            if not isinstance(record, HostRecord):
                raise ValueError("Calibration requires bound Full HostRecords")
            result = record.result_for(row.request, "full")
            _check_selection(case, None, result)
            scores.append(_binary_values(result)[1])
        yield scores


def threshold(normal_full: tuple[CalibrationView, ...], evaluated: tuple[Case, ...]) -> float:
    return _nearest_rank_95(scores[0] for scores in _calibration_scores(normal_full, evaluated, 1, normal_only=True))


def repeat_band(repeats: tuple[CalibrationView, ...], evaluated: tuple[Case, ...]) -> float:
    return _nearest_rank_95(max(scores) - min(scores)
                            for scores in _calibration_scores(repeats, evaluated, REPLAYS, normal_only=False))


def cluster_interval(deltas: Mapping[str, float], units: Mapping[str, Case]) -> dict:
    """Bootstrap whole pieces within category for a question- or image-average effect."""
    if not deltas or set(deltas) != set(units):
        raise ValueError("Missing or extra paired delta units")
    if len({(c.split, c.annotation, c.revision) for c in units.values()}) != 1:
        raise ValueError("Keep splits, revisions and annotation strata separate")
    _image_registry(units.values())
    pieces = defaultdict(lambda: defaultdict(list))
    category_by_piece = {}
    for u, d in sorted(deltas.items()):
        case = units[u]
        if not math.isfinite(d) or category_by_piece.setdefault(case.piece, case.category) != case.category:
            raise ValueError("Each piece must have finite deltas in one category")
        pieces[case.category][case.piece].append(d)
    rng = np.random.default_rng(42)
    numer = np.zeros(BOOTSTRAPS)
    denom = np.zeros(BOOTSTRAPS)
    for category in sorted(pieces):
        clusters = [pieces[category][piece] for piece in sorted(pieces[category])]
        draw = rng.integers(len(clusters), size=(BOOTSTRAPS, len(clusters)))
        numer += np.array([sum(c) for c in clusters])[draw].sum(axis=1)
        denom += np.array([len(c) for c in clusters])[draw].sum(axis=1)
    low, high = np.quantile(numer / denom, [0.025, 0.975])
    return {"effect": float(np.mean(list(deltas.values()))), "ci95": (float(low), float(high)),
            "units": len(deltas), "pieces": len(category_by_piece),
            "images": len({case.image for case in units.values()}),
            "pieces_by_category": {category: len(items) for category, items in sorted(pieces.items())},
            "bootstrap_draws": BOOTSTRAPS}


class Paired:
    def __init__(self, questions: tuple[Question, ...], arms: Mapping[str, Mapping], seeds=SEEDS):
        self.questions = {q.id: q for q in questions}
        if (not questions or len(questions) != len(self.questions) or len(arms) < 2
                or not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(SEEDS)):
            raise ValueError("Require unique frozen questions, multiple arms and valid seeds")
        _image_registry(q.case for q in questions)
        image_hashes = {}
        for q in questions:
            if image_hashes.setdefault(q.case.image, q.request.rgb_sha256) != q.request.rgb_sha256:
                raise ValueError("One image cannot have multiple frozen RGB fingerprints")
        expected = {(qid, seed) for qid in self.questions for seed in seeds}
        if any(set(readings) != expected for readings in arms.values()):
            raise ValueError("Missing, extra or unpaired question/seed records")
        collections, originals = {}, {}
        cutoffs, scopes, selectors = set(), set(), set()
        for arm, observations in arms.items():
            for (qid, seed), record in observations.items():
                if (not isinstance(record, Observation) or record.arm != arm
                        or record.question != self.questions[qid] or record.comparison.seed != seed
                        or record.comparison.case != record.question.case):
                    raise ValueError("Readout does not match its frozen question, arm, case and seed")
                case = record.question.case
                comparison = record.comparison
                if collections.setdefault((case.image, seed), comparison) != comparison:
                    raise ValueError("All questions and arms for an image/seed must share frozen intervention rows")
                if originals.setdefault(case.image, comparison.original) != comparison.original:
                    raise ValueError("All seeds for an image must share the same original short set")
                scopes.add(comparison.stratum)
                selectors.add(comparison.selector)
                cutoff = record.reading.threshold
                if record.question.kind == "binary":
                    if cutoff is None or not math.isfinite(cutoff):
                        raise ValueError("Binary arm is missing its fixed threshold")
                    cutoffs.add(cutoff)
                elif cutoff is not None:
                    raise ValueError("Non-binary readouts cannot carry binary thresholds")
        if len(cutoffs) > 1:
            raise ValueError("All paired binary questions and arms must share one frozen threshold")
        if len(scopes) != 1 or len(selectors) != 1:
            raise ValueError("Keep selectors, cases, budgets, intervention lengths and dose strata separate")
        self.scope: Stratum = scopes.pop()
        self.selector = selectors.pop()
        self.observations, self.seeds = arms, seeds
        self.arms = {arm: {key: row.reading for key, row in rows.items()} for arm, rows in arms.items()}

    def _metric(self, arm, qid, seed, metric):
        reading = self.arms[arm][qid, seed]
        if metric in {"threshold_correct", "zero_threshold_correct"}:
            alarm = reading.alarm if metric == "threshold_correct" else reading.zero_alarm
            if alarm is None:
                raise ValueError("Threshold correctness requires a binary question")
            return alarm == (self.questions[qid].truth == "Yes")
        return getattr(reading, metric)

    def transitions(self, reference: str, treatment: str, *, metric="correct") -> dict:
        if reference == treatment or metric not in {"correct", "threshold_correct", "zero_threshold_correct"}:
            raise ValueError("Correctness transitions require two different arms and a labelled correctness metric")
        bins = np.zeros(4)
        for qid in self.questions:
            for seed in self.seeds:
                before = self._metric(reference, qid, seed, metric)
                after = self._metric(treatment, qid, seed, metric)
                if type(before) is not bool or type(after) is not bool:
                    raise ValueError("Transitions require boolean readouts in all arms")
                bins[2 * before + after] += 1
        wrong_wrong, gain, loss, right_right = bins / len(self.seeds)
        originally_right = loss + right_right
        return {"wrong_wrong": wrong_wrong, "gain": gain, "loss": loss, "right_right": right_right,
                "reference_positive": originally_right, "retention": right_right / originally_right
                if originally_right else None, "denominator": len(self.questions),
                **self.contrast({reference: -1, treatment: 1}, metric=metric)}

    def contrast(self, coefficients: Mapping[str, int], *, metric="margin") -> dict:
        if not coefficients or sum(coefficients.values()) != 0:
            raise ValueError("Arm effects require a nonempty, zero-sum contrast")
        means = {arm: {} for arm in coefficients}
        for arm in means:
            for qid in self.questions:
                values = [self._metric(arm, qid, seed, metric) for seed in self.seeds]
                if any(v is None for v in values):
                    raise ValueError("A contrast includes a missing readout")
                means[arm][qid] = float(np.mean(values))
        delta = {qid: sum(weight * means[arm][qid] for arm, weight in coefficients.items())
                 for qid in self.questions}
        return {"arm_means": {arm: float(np.mean(list(values.values()))) for arm, values in means.items()},
                "unit_deltas": delta, "scope": asdict(self.scope), "selector": self.selector, "metric": metric,
                **cluster_interval(delta, {qid: q.case for qid, q in self.questions.items()})}

    def alarm_change(self, reference: str, treatment: str, *, zero=False) -> dict:
        if reference == treatment or any(q.kind != "binary" for q in self.questions.values()):
            raise ValueError("Alarm rates require two different arms with binary questions")
        metric = "zero_alarm" if zero else "alarm"
        name = "recall" if self.scope.visibility == "visible" else "false_positive_rate"
        return {"rate": name, **self.contrast({reference: -1, treatment: 1}, metric=metric)}

    def factorial(self, *, metric="margin") -> dict:
        return self.contrast({"both": 1, "d": -1, "c": -1, "neither": 1}, metric=metric)

    def joint(self, reference: str, treatment: str, pairs: Mapping[str, tuple[str, str]]) -> dict:
        if reference == treatment or not pairs:
            raise ValueError("Joint denominator requires frozen per-image question pairs")
        per_arm = {arm: np.zeros(4) for arm in (reference, treatment)}
        units, delta = {}, {}
        for image, (defect, structure) in pairs.items():
            qd, qs = self.questions[defect], self.questions[structure]
            if (qd.case.image != image or qd.case != qs.case or qd.kind not in {"type", "location"}
                    or qs.kind != "structure" or qd.case.visibility != "visible"):
                raise ValueError("Each joint item must be one visible view with defect and structure questions")
            units[image] = qd.case
            delta[image] = 0.0
            for seed in self.seeds:
                for sign, arm in ((-1, reference), (1, treatment)):
                    group = 2 * self.arms[arm][defect, seed].correct + self.arms[arm][structure, seed].correct
                    per_arm[arm][group] += 1 / len(self.seeds)
                    delta[image] += sign * (group == 3) / len(self.seeds)
        return {"joint_counts": {a: dict(zip(("neither", "structure_only", "defect_only", "both"), v))
                                 for a, v in per_arm.items()}, "scope": asdict(self.scope), "selector": self.selector,
                **cluster_interval(delta, units)}

    def replay_requests(self, band: float) -> dict:
        if not math.isfinite(band) or band < 0:
            raise ValueError("Require a finite nonnegative calibrated repeat band")
        requests = {}
        for key in ((qid, seed) for qid in self.questions for seed in self.seeds):
            values = [rows[key] for rows in self.arms.values()]
            reasons = []
            if any(r.option_tie for r in values):
                reasons.append("option-tie")
            if len({r.parsed for r in values}) > 1:
                reasons.append("generated-answer-flip")
            if values[0].threshold is not None:
                for field, centered_field in (("alarm", "centered"), ("zero_alarm", "s")):
                    if len({getattr(r, field) for r in values}) > 1:
                        reasons.append(f"{field}-flip")
                    if any(abs(getattr(r, centered_field)) <= band for r in values):
                        reasons.append(f"{field}-boundary")
            if reasons:
                for arm in self.arms:
                    requests[(arm, *key)] = {"reasons": tuple(reasons), "fresh_repeats": REPLAYS}
        return requests

    def replay_audit(self, band: float, observed: Mapping) -> dict:
        required = self.replay_requests(band)
        if set(observed) != set(required):
            raise ValueError("Replay keys must match the complete prespecified schedule")
        flags = {}
        for key, readings in observed.items():
            arm, qid, seed = key
            initial = self.observations[arm][qid, seed]
            first = initial.reading
            if (len(readings) != REPLAYS or any(not isinstance(r, Observation)
                    or r.comparison != initial.comparison or r.question != initial.question or r.arm != arm
                    or r.reading.threshold != first.threshold for r in readings)):
                raise ValueError("Require three fresh readings bound to the initial arm and threshold")
            values = (first, *(r.reading for r in readings))
            flags[key] = {field: len({getattr(r, field) for r in values}) > 1
                          for field in ("parsed", "alarm", "zero_alarm")}
            flags[key]["unrounded_scores"] = tuple(r.s for r in values)
        unstable = sorted({(qid, seed) for (_, qid, seed), row in flags.items()
                           if any(row[field] for field in ("parsed", "alarm", "zero_alarm"))})
        return {"by_arm": flags, "unstable_question_seeds": unstable,
                "unstable_questions": sorted({qid for qid, _ in unstable})}
