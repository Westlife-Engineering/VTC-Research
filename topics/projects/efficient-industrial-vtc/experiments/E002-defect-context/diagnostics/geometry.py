from dataclasses import dataclass
from numbers import Integral
from typing import Iterable, Mapping

import numpy as np


INTERVENTION_SPLITS = frozenset({"design", "sealed-review"})


def indices(values: Iterable[int], n: int) -> tuple[int, ...]:
    """Validate flattened merger row IDs and return canonical raster order."""
    values = tuple(values)
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) or not 0 <= i < n for i in values):
        raise ValueError("Expected integer merger indices within the grid")
    if len(set(values)) != len(values):
        raise ValueError("Duplicate merger indices")
    return tuple(sorted(map(int, values)))


def _distance(shape, target):
    rows = np.indices(shape).reshape(2, -1).T
    anchors = rows[sorted(target)]
    return np.abs(rows[:, None] - anchors).max(axis=2).min(axis=1)


@dataclass(frozen=True)
class Grid:
    source_hw: tuple[int, int]
    model_hw: tuple[int, int]
    shape: tuple[int, int]

    def __post_init__(self):
        for hw in (self.source_hw, self.model_hw, self.shape):
            if len(hw) != 2 or any(type(x) is not int or x < 1 for x in hw):
                raise ValueError("Grid rectangles require two positive integer dimensions")
        if self.model_hw != tuple(28 * d for d in self.shape):
            raise ValueError("Expected the final processed image and Qwen's 28-pixel merger grid")

    @property
    def n(self) -> int:
        return self.shape[0] * self.shape[1]

    def coverage(self, mask: np.ndarray) -> np.ndarray:
        """Area of foreground per cell after the image's full-frame geometric resize."""
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != self.source_hw:
            raise ValueError("Require a registered binary mask on the original image grid")

        def overlap(source, target):
            # Coordinates in units of 1/target source pixels. Use exact integer
            # intersection lengths before dividing by the cell's total area.
            pixel = np.arange(source)[None, :] * target
            cell = np.arange(target)[:, None] * source
            return np.maximum(0, np.minimum(pixel + target, cell + source) - np.maximum(pixel, cell))

        rows = overlap(self.source_hw[0], self.shape[0])
        cols = overlap(self.source_hw[1], self.shape[1])
        areas = (rows.astype(np.float64) @ mask) @ cols.T
        return areas.ravel() / (self.source_hw[0] * self.source_hw[1])


@dataclass(frozen=True)
class Case:
    image: str
    piece: str
    category: str
    view: str
    split: str
    revision: str
    eligibility_ref: str
    visibility: str
    annotation: str
    grid: Grid

    def __post_init__(self):
        for value in (self.image, self.piece, self.category, self.view, self.revision, self.eligibility_ref):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Require an identified case and verified eligibility/mask locator")
        if self.split not in INTERVENTION_SPLITS | {"calibration"}:
            raise ValueError("Expected a frozen E002 design, review or calibration split")
        if self.visibility not in {"visible", "normal", "invisible"}:
            raise ValueError("Unknown visibility is ineligible")
        if self.annotation not in {"automatic-proxy", "annotated"}:
            raise ValueError("Require an explicit annotation tier")


@dataclass(frozen=True)
class Regions:
    case: Case
    coverage: tuple[float, ...]
    target: frozenset[int]
    near1: frozenset[int]
    near2: frozenset[int]
    far: frozenset[int]
    protected: frozenset[int]
    confirmed_normal: frozenset[int] | None
    protected_by_question: tuple[tuple[str, tuple[int, ...]], ...]
    geometry_ref: str | None = None
    geometry_source: str | None = None
    matched_image: str | None = None

    @property
    def context(self):
        return self.near1 | self.near2 | self.far

    @property
    def ordinary(self):
        return frozenset(range(self.case.grid.n)) - self.target - self.context - self.protected

    def distance(self) -> np.ndarray:
        return _distance(self.case.grid.shape, self.target)


def _build_regions(case, coverage, target, *, protected_questions, protected_by_question,
                   far, confirmed_normal, geometry_ref=None, geometry_source=None, matched_image=None):
    if case.split not in INTERVENTION_SPLITS:
        raise ValueError("Calibration cases are ineligible for intervention")
    n = case.grid.n
    if protected_questions is None:
        raise ValueError("An explicit structure/relation question inventory is required")
    question_ids = tuple(protected_questions)
    provided = {} if protected_by_question is None else protected_by_question
    if len(set(question_ids)) != len(question_ids) or set(provided) != set(question_ids):
        raise ValueError("Missing, duplicate, or unexpected protected question annotations")
    protected = set()
    annotated_rows = []
    for qid, rows in sorted(provided.items()):
        validated = indices(rows, n)
        if not validated:
            raise ValueError("A protected question has no verified region")
        protected.update(validated)
        annotated_rows.append((qid, validated))
    if case.annotation == "automatic-proxy" and (protected or far is not None or confirmed_normal is not None):
        raise ValueError("Keep automatic proxies separate from annotated interventions")
    if case.annotation == "annotated" and far is None:
        raise ValueError("Annotated cases require a far-part inventory, even when empty")
    far = frozenset(indices(() if far is None else far, n))
    normal = None if confirmed_normal is None else frozenset(indices(confirmed_normal, n))
    if normal is not None and normal.intersection(np.flatnonzero(coverage)):
        raise ValueError("The verified normal annotation overlaps actual defect pixels")
    distance = _distance(case.grid.shape, target)
    near1 = frozenset(map(int, np.where(distance == 1)[0]))
    near2 = frozenset(map(int, np.where(distance == 2)[0]))
    if far & (target | near1 | near2):
        raise ValueError("Far context must be outside the target and both local rings")
    return Regions(case, tuple(map(float, coverage)), target, near1, near2, far,
                   frozenset(protected), normal, tuple(annotated_rows), geometry_ref, geometry_source, matched_image)


def defect_regions(case: Case, mask: np.ndarray, *, protected_questions,
                   protected_by_question: Mapping | None = None, far=None, confirmed_normal=None) -> Regions:
    """Construct D/C/R before model answers. Require visible anomaly with positive mask area."""
    coverage = case.grid.coverage(mask)
    target = frozenset(map(int, np.flatnonzero(coverage)))
    if case.visibility != "visible" or not target:
        raise ValueError("Defect intervention requires a verified visible defect and positive mask")
    return _build_regions(case, coverage, target, protected_questions=protected_questions,
                          protected_by_question=protected_by_question, far=far,
                          confirmed_normal=confirmed_normal)


def normal_regions(case: Case, mask: np.ndarray, *, sham_cells, geometry_ref: str,
                   protected_questions, matched: Regions | None = None,
                   protected_by_question: Mapping | None = None, far=None, confirmed_normal=None) -> Regions:
    """Build a sham target on a verified normal image, using reviewed correspondence or a frozen geometry."""
    coverage = case.grid.coverage(mask)
    if case.visibility != "normal" or np.any(coverage):
        raise ValueError("Normal sham arms require a verified normal piece with a zero mask")
    target = frozenset(indices(sham_cells, case.grid.n))
    if not target or not isinstance(geometry_ref, str) or not geometry_ref.strip():
        raise ValueError("Normal interventions require a sham region and an evidence/rule locator")
    source = "frozen-geometry"
    if matched is not None:
        peer = matched.case
        if (peer.visibility != "visible" or peer.piece == case.piece or peer.image == case.image
                or (peer.category, peer.view, peer.split, peer.revision, peer.annotation)
                != (case.category, case.view, case.split, case.revision, case.annotation)):
            raise ValueError("A matched sham requires a distinct visible-defect peer in the same stratum")
        source = "matched-correspondence"
    return _build_regions(case, coverage, target, protected_questions=protected_questions,
                          protected_by_question=protected_by_question, far=far,
                          confirmed_normal=confirmed_normal, geometry_ref=geometry_ref,
                          geometry_source=source, matched_image=matched.case.image if matched else None)
