"""Direct detection and matched-selection visual controls for E003's S0 head."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from itertools import groupby
import math

import torch

from .geometry import Grid, MERGE, WIDTH
from .head import budget_count, image_scores, rank_rows, select_rows
from .manifest import View, image_identity, is_digest
from .records import Sources, canonical, sha_bytes


QUADRANTS = frozenset(("top-left", "top-right", "bottom-left", "bottom-right"))


@dataclass(frozen=True)
class ViewKey:
    view_id: str
    object_id: str
    source_sha256: str
    metadata_sha256: str

    @classmethod
    def of(cls, view: View):
        return cls(view.view_id, view.object_id, view.source_sha256, sha_bytes(canonical(asdict(view))))


def _admit(manifest, expected_ids, records, role):
    ids, rows = tuple(expected_ids), tuple(records)
    if not ids or len(set(ids)) != len(ids) or tuple(row.key.view_id for row in rows) != ids:
        raise ValueError("records disagree with the unique, ordered cohort view IDs")
    views = tuple(manifest.require(view_id, role) for view_id in ids)
    if any(row.key != ViewKey.of(view) for row, view in zip(rows, views, strict=True)):
        raise ValueError("record object ID or source digest disagrees with manifest")
    if len({image_identity(view) for view in views}) != len(views) or (
        len({view.source_sha256 for view in views}) != len(views)
    ):
        raise ValueError("cohort repeats an original or decoded image")
    return rows, views


@dataclass(frozen=True)
class ReadoutRun:
    source_sha256: str
    host_sha256: str
    checkpoint_sha256: str
    grid: Grid

    def __post_init__(self):
        if not isinstance(self.grid, Grid) or not all(
            map(is_digest, (self.source_sha256, self.host_sha256, self.checkpoint_sha256))
        ):
            raise ValueError("source, host and checkpoint digests are required")

    def require(self, sources: Sources):
        if self.source_sha256 != sources.sha256:
            raise ValueError("readout run disagrees with the frozen source manifest")


@dataclass(frozen=True)
class DirectScores:
    key: ViewKey
    run: ReadoutRun
    max: float
    top_one_percent: float

    def __post_init__(self):
        if (
            not math.isfinite(self.max) or not math.isfinite(self.top_one_percent)
            or self.top_one_percent > self.max
        ):
            raise ValueError("invalid direct scores")


@torch.no_grad()
def direct_scores(sources: Sources, run: ReadoutRun, view: View, logits: torch.Tensor) -> DirectScores:
    """Compute both direct scores from one full row-major S0 logit vector."""
    run.require(sources)
    if not (
        view.role == "design" or (view.role == "calibration" and view.visibility == "normal")
    ) or sources.manifest.require(view.view_id, view.role) != view:
        raise ValueError("direct scores require a source-verified design or normal calibration view")
    if logits.shape != (run.grid.n,) or not logits.is_floating_point():
        raise ValueError("direct detection requires the full grid")
    maximum, top = image_scores(logits)
    return DirectScores(ViewKey.of(view), run, float(maximum), float(top))


@dataclass(frozen=True)
class Threshold:
    value: float
    equal: int
    above: int


@dataclass(frozen=True)
class Calibration:
    rows: tuple[DirectScores, ...]
    max: Threshold
    top_one_percent: Threshold


def _normal_threshold(scores):
    ordered = sorted(scores)
    cut = ordered[(95 * len(ordered) + 99) // 100 - 1]
    return Threshold(cut, ordered.count(cut), sum(score > cut for score in ordered))


def calibrate(sources: Sources, run: ReadoutRun, expected_ids, records) -> Calibration:
    """Lock independent cutoffs on the same reviewed normal calibration cohort."""
    run.require(sources)
    rows, views = _admit(sources.manifest, expected_ids, records, "calibration")
    if any(view.visibility != "normal" for view in views):
        raise ValueError("cutoffs require normal objects from the calibration split")
    if any(row.run != run for row in rows):
        raise ValueError("calibration scores disagree with the frozen readout run")
    return Calibration(
        rows,
        _normal_threshold(row.max for row in rows),
        _normal_threshold(row.top_one_percent for row in rows),
    )


@dataclass(frozen=True)
class Alarm:
    key: ViewKey
    group_id: str
    category: str
    visibility: str
    score: float
    predicted: bool
    equal: bool


@dataclass(frozen=True)
class Detection:
    threshold: float
    n_objects: int
    n_groups: int
    tp: int
    fp: int
    tn: int
    fn: int
    recall: float | None
    fpr: float | None
    normal_n: int
    normal_fp: int
    invisible_n: int
    invisible_fp: int
    ap: float | None
    auroc: float | None
    alarms: tuple[Alarm, ...]


def _ranking(alarms, positives, negatives):
    """Non-interpolated AP by score group and half-credit ROC ties."""
    if not positives:
        return None, None
    seen_pos = seen_neg = won_pairs_twice = 0
    ap = 0.0
    ordered = sorted(alarms, key=lambda alarm: alarm.score, reverse=True)
    for _, group in groupby(ordered, key=lambda alarm: alarm.score):
        counts = Counter(alarm.visibility == "visible" for alarm in group)
        pos, neg = counts[True], counts[False]
        seen_pos += pos
        seen_neg += neg
        ap += (pos / positives) * (seen_pos / (seen_pos + seen_neg))
        won_pairs_twice += pos * (2 * (negatives - seen_neg) + neg)
    auc = won_pairs_twice / (2 * positives * negatives) if negatives else None
    return ap, auc


def _detection(manifest, views, scores, cut):
    alarms = tuple(
        Alarm(ViewKey.of(view), manifest.groups[view.view_id], view.category, view.visibility,
              score, score > cut.value, score == cut.value)
        for view, score in zip(views, scores, strict=True)
    )
    counts = Counter((row.visibility, row.predicted) for row in alarms)
    tp, fn = counts["visible", True], counts["visible", False]
    normal_fp, normal_tn = counts["normal", True], counts["normal", False]
    invisible_fp, invisible_tn = counts["invisible", True], counts["invisible", False]
    fp, tn = normal_fp + invisible_fp, normal_tn + invisible_tn
    pos, neg = tp + fn, fp + tn
    ap, auroc = _ranking(alarms, pos, neg)
    return Detection(
        cut.value, len({view.object_id for view in views}), len({row.group_id for row in alarms}),
        tp, fp, tn, fn, tp / pos if pos else None, fp / neg if neg else None,
        normal_fp + normal_tn, normal_fp, invisible_fp + invisible_tn, invisible_fp,
        ap, auroc, alarms,
    )


@dataclass(frozen=True)
class DirectEvaluation:
    max: Detection
    top_one_percent: Detection


def direct_cohort_sha256(rows) -> str:
    return sha_bytes(canonical([asdict(row) for row in rows]))


def calibration_sha256(calibration: Calibration) -> str:
    return sha_bytes(canonical(asdict(calibration)))


def evaluate_direct(
    sources: Sources, run: ReadoutRun, expected_ids, records, calibration: Calibration, *,
    calibration_ids, expected_calibration_sha256: str, expected_design_sha256: str,
):
    """Apply two registered normal cutoffs to the independently registered design cohort."""
    manifest = sources.manifest
    rows, views = _admit(manifest, expected_ids, records, "design")
    if calibrate(sources, run, calibration_ids, calibration.rows) != calibration or (
        calibration_sha256(calibration) != expected_calibration_sha256
    ):
        raise ValueError("calibration record disagrees with the frozen scores and cutoffs")
    if any(row.run != run for row in rows) or direct_cohort_sha256(rows) != expected_design_sha256:
        raise ValueError("design scores disagree with the frozen readout run or archive")
    return DirectEvaluation(
        _detection(manifest, views, (row.max for row in rows), calibration.max),
        _detection(manifest, views, (row.top_one_percent for row in rows), calibration.top_one_percent),
    )


def host_tensor_sha256(tensor: torch.Tensor) -> str:
    """Byte representation used by E001 Host.result through E007 tensor_hash."""
    data = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return sha_bytes(data.tobytes())


@dataclass(frozen=True)
class SelectionArm:
    run: ReadoutRun
    divisor: int

    @property
    def k(self):
        return budget_count(self.run.grid.n, self.divisor)


@dataclass(frozen=True)
class HostSelection:
    key: ViewKey
    arm: SelectionArm
    visual_sha256: str
    selected: tuple[int, ...]
    quadrant: str | None = None

    def __post_init__(self):
        if (
            not is_digest(self.visual_sha256)
            or type(self.selected) is not tuple
            or len(self.selected) != self.arm.k
            or any(type(index) is not int or not 0 <= index < self.arm.run.grid.n for index in self.selected)
            or self.selected != tuple(sorted(set(self.selected)))
            or (self.quadrant is not None and self.quadrant not in QUADRANTS)
        ):
            raise ValueError("host selection must match the frozen budget and original grid order")

    @classmethod
    def from_result(cls, view: View, arm: SelectionArm, result):
        """Accept a detail row from s0.e001.answers_for_view after archive verification."""
        grid = arm.run.grid
        direct = result.get("direct_scores")
        if (
            view.role != "design" or not isinstance(direct, dict) or direct.get("quadrant") not in QUADRANTS
            or result.get("view_id") != view.view_id or result.get("divisor") != arm.divisor
            or result.get("reference_n") != 0 or result.get("n") != grid.n or result.get("k") != arm.k
            or result.get("grid") != [[1, grid.h * MERGE, grid.w * MERGE]]
            or not isinstance(result.get("selected"), list)
        ):
            raise ValueError("E001 detail row has a different view, grid or budget")
        expected = cls(ViewKey.of(view), arm, result.get("visual_hash"), tuple(result["selected"]), direct["quadrant"])
        selected = torch.tensor(expected.selected, dtype=torch.long)
        if host_tensor_sha256(selected) != result.get("selected_sha"):
            raise ValueError("E001 selection digest disagrees with ordered host indices")
        return expected


@dataclass(frozen=True)
class SelectedReadout:
    host: HostSelection
    quadrant: str
    mean: torch.Tensor

    @property
    def key(self):
        return self.host.key


@torch.no_grad()
def visual_readout(sources: Sources, expected: HostSelection, rows: torch.Tensor, logits: torch.Tensor):
    """Verify host selection and full features before reading the selected rows."""
    arm = expected.arm
    arm.run.require(sources)
    view = sources.manifest.views.get(expected.key.view_id)
    if view is None or view.role not in ("train", "design") or view.visibility == "excluded" or (
        expected.key != ViewKey.of(view)
    ):
        raise ValueError("visual readouts require a source-verified train or design view")
    if view.role == "design" and expected.quadrant is None:
        raise ValueError("design visual readouts require the registered host quadrant")
    grid = arm.run.grid
    if (
        rows.shape != (grid.n, WIDTH) or rows.dtype != torch.bfloat16
        or logits.shape != (grid.n,) or logits.device != rows.device
    ):
        raise ValueError("visual rows and scores disagree with the frozen grid")
    if host_tensor_sha256(rows) != expected.visual_sha256:
        raise ValueError("full visual features disagree with the registered host capture")
    keep = select_rows(rank_rows(logits), arm.k)
    if tuple(keep.tolist()) != expected.selected:
        raise ValueError("frozen rank and ordered host selection disagree")
    chosen = rows.index_select(0, keep)
    if not bool(torch.isfinite(chosen).all()):
        raise ValueError("nonfinite selected readout")
    row, col = divmod(int(keep[logits[keep].argmax()]), grid.w)
    vertical = "top" if 2 * row + 1 < grid.h else "bottom"
    horizontal = "left" if 2 * col + 1 < grid.w else "right"
    quadrant = f"{vertical}-{horizontal}"
    if expected.quadrant is not None and quadrant != expected.quadrant:
        raise ValueError("highest selected quadrant disagrees with the registered host result")
    mean = chosen.to(device="cpu", dtype=torch.float64).mean(dim=0)
    return SelectedReadout(expected, quadrant, mean)


def visual_cohort_sha256(rows) -> str:
    """Hash one ordered readout archive for use as an external trust anchor."""
    evidence = []
    for row in rows:
        if (
            row.quadrant not in QUADRANTS
            or row.mean.device.type != "cpu" or row.mean.dtype != torch.float64
            or row.mean.shape != (WIDTH,) or not bool(torch.isfinite(row.mean).all())
        ):
            raise ValueError("invalid visual readout quadrant or feature mean")
        evidence.append((asdict(row.host), row.quadrant, host_tensor_sha256(row.mean)))
    return sha_bytes(canonical(evidence))


def _visual_cohort(sources, arm, ids, selection, expected_sha256, role):
    arm.run.require(sources)
    rows, _ = _admit(sources.manifest, ids, selection, role)
    if any(row.host.arm != arm for row in rows) or visual_cohort_sha256(rows) != expected_sha256:
        raise ValueError("visual readouts disagree with the registered cohort or budget")
    if role == "design" and any(row.host.quadrant != row.quadrant for row in rows):
        raise ValueError("design readout quadrants disagree with the registered host quadrants")
    return rows


@dataclass(frozen=True)
class ProbeLabel:
    key: ViewKey
    label: str | None
    annotation_sha256: str | None

    def __post_init__(self):
        if not (
            (self.label is None and self.annotation_sha256 is None)
            or (isinstance(self.label, str) and is_digest(self.annotation_sha256))
        ):
            raise ValueError("a training label requires its annotation evidence digest")


def label_cohort_sha256(target: str, labels) -> str:
    return sha_bytes(canonical((target, [asdict(mark) for mark in labels])))


@dataclass(frozen=True)
class ProbePlan:
    arm: SelectionArm
    target: str
    vocabulary: tuple[str, ...]
    training_ids: tuple[str, ...]
    training_readouts_sha256: str
    training_labels_sha256: str

    def __post_init__(self):
        if (
            not isinstance(self.target, str) or not self.target.strip()
            or type(self.vocabulary) is not tuple or len(self.vocabulary) < 2
            or any(not isinstance(label, str) or not label or label.strip() != label for label in self.vocabulary)
            or len(set(self.vocabulary)) != len(self.vocabulary)
            or not all(map(is_digest, (self.training_readouts_sha256, self.training_labels_sha256)))
        ):
            raise ValueError("a target, fixed vocabulary and frozen training evidence are required")


@dataclass(frozen=True)
class ProbeFit:
    plan: ProbePlan
    label_counts: tuple[int, ...]
    unlabelled: int
    training_keys: tuple[ViewKey, ...]
    labelled_keys: tuple[ViewKey, ...]
    weights: torch.Tensor | None
    intercept: torch.Tensor | None


def probe_sha256(probe: ProbeFit) -> str:
    shape = (WIDTH, len(probe.plan.vocabulary))
    if (
        len(probe.label_counts) != shape[1]
        or any(type(count) is not int or count < 0 for count in probe.label_counts)
        or type(probe.unlabelled) is not int or probe.unlabelled < 0
        or tuple(key.view_id for key in probe.training_keys) != probe.plan.training_ids
        or len(set(probe.training_keys)) != len(probe.training_keys)
        or sum(probe.label_counts) != len(probe.labelled_keys)
        or len(probe.labelled_keys) + probe.unlabelled != len(probe.training_keys)
        or len(set(probe.labelled_keys)) != len(probe.labelled_keys)
        or not set(probe.labelled_keys).issubset(probe.training_keys)
    ):
        raise ValueError("probe label coverage disagrees with the registered training cohort")
    if all(probe.label_counts):
        for tensor, dims in ((probe.weights, shape), (probe.intercept, shape[1:])):
            if (
                not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                or tensor.dtype != torch.float64 or tensor.shape != dims or not bool(torch.isfinite(tensor).all())
            ):
                raise ValueError("invalid frozen probe coefficients")
    elif probe.weights is not None or probe.intercept is not None:
        raise ValueError("an incomplete vocabulary cannot provide probe coefficients")
    tensors = [host_tensor_sha256(tensor) if tensor is not None else None
               for tensor in (probe.weights, probe.intercept)]
    return sha_bytes(canonical((
        asdict(probe.plan), probe.label_counts, probe.unlabelled,
        [asdict(key) for key in probe.training_keys], [asdict(key) for key in probe.labelled_keys], tensors,
    )))


@torch.no_grad()
def fit_probe(sources: Sources, plan: ProbePlan, selection, labels) -> ProbeFit:
    """Fit one frozen vocabulary from registered training labels using affine ridge."""
    rows = _visual_cohort(sources, plan.arm, plan.training_ids, selection, plan.training_readouts_sha256, "train")
    gold, _ = _admit(sources.manifest, plan.training_ids, labels, "train")
    if label_cohort_sha256(plan.target, gold) != plan.training_labels_sha256 or (
        any(mark.label is not None and mark.label not in plan.vocabulary for mark in gold)
    ):
        raise ValueError("labels disagree with the frozen target, provenance or vocabulary")

    labelled = [(row, mark.label) for row, mark in zip(rows, gold, strict=True) if mark.label is not None]
    counts = Counter(label for _, label in labelled)
    weights = intercept = None
    if all(counts[label] for label in plan.vocabulary):
        x = torch.stack([row.mean for row, _ in labelled])
        y = torch.eye(len(plan.vocabulary), dtype=x.dtype)[[plan.vocabulary.index(label) for _, label in labelled]]
        x_mean, y_mean = x.mean(0), y.mean(0)
        x, y = x - x_mean, y - y_mean
        # Thin SVD keeps the unit L2 penalty on ill-conditioned features.
        u, singular, vh = torch.linalg.svd(x, full_matrices=False)
        shrink = singular / (singular.square() + 1)
        weights = vh.T @ (shrink[:, None] * (u.T @ y))
        intercept = y_mean - x_mean @ weights
        if not bool(torch.isfinite(weights).all() and torch.isfinite(intercept).all()):
            raise ValueError("nonfinite ridge probe")
    return ProbeFit(
        plan, tuple(counts[label] for label in plan.vocabulary), len(rows) - len(labelled),
        tuple(row.key for row in rows), tuple(row.key for row, _ in labelled), weights, intercept,
    )


@dataclass(frozen=True)
class ProbePrediction:
    key: ViewKey
    label: str | None
    scores: tuple[float, ...] | None


@torch.no_grad()
def predict_probe(
    sources: Sources, plan: ProbePlan, expected_ids, selection, probe: ProbeFit, *,
    expected_probe_sha256: str, expected_readouts_sha256: str,
):
    """Predict only on locked design views with the registered target and model."""
    rows = _visual_cohort(sources, plan.arm, expected_ids, selection, expected_readouts_sha256, "design")
    if probe.plan != plan or probe_sha256(probe) != expected_probe_sha256:
        raise ValueError("probe disagrees with the frozen plan or registered fit")
    if any(key != ViewKey.of(sources.manifest.require(key.view_id, "train")) for key in probe.training_keys):
        raise ValueError("probe training view disagrees with the frozen source manifest")
    if probe.weights is None:
        return tuple(ProbePrediction(row.key, None, None) for row in rows)
    scores = torch.stack([row.mean for row in rows]) @ probe.weights + probe.intercept
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("nonfinite probe prediction")
    return tuple(
        ProbePrediction(row.key, plan.vocabulary[int(score.argmax())], tuple(score.tolist()))
        for row, score in zip(rows, scores, strict=True)
    )
