"""Frozen per-image comparisons. Construction never reads answers or question text."""
from collections import defaultdict
from dataclasses import asdict, dataclass
import random

import numpy as np

from .geometry import Case, INTERVENTION_SPLITS, Regions, indices


SEEDS = (42, 43, 44)
MAX_SWAP = 4


def budget(n: int, divisor: int) -> int:
    if type(divisor) is not int or divisor not in (3, 8):
        raise ValueError("Expected the frozen 1/3 or 1/8 budget")
    return (2 * n + divisor) // (2 * divisor)


@dataclass(frozen=True)
class Match:
    target: int
    ordinary: int
    row_delta: int
    column_delta: int
    edge_delta: int
    distance_delta: int
    norm_delta: float
    cosine_gap: float | None = None


@dataclass(frozen=True)
class Arm:
    name: str
    keep: tuple[int, ...]


@dataclass(frozen=True)
class Stratum:
    split: str
    revision: str
    annotation: str
    visibility: str
    geometry_source: str | None
    comparison: str
    divisor: int
    grid_shape: tuple[int, int]
    k: int
    intervention_rows: int
    dose_m: int | None
    actual_doses: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Comparison:
    case: Case
    divisor: int
    selector: str
    geometry_source: str | None
    name: str
    seed: int
    original: tuple[int, ...]
    anchor: tuple[int, ...]
    arms: tuple[Arm, ...]
    matches: tuple[Match, ...]
    reason: str | None
    actual_doses: tuple[tuple[str, int], ...] = ()
    protected_questions: tuple[str, ...] = ()

    def __post_init__(self):
        n = self.case.grid.n
        k = len(self.original)
        if (self.case.split not in INTERVENTION_SPLITS or self.case.visibility not in {"visible", "normal"}
                or (self.case.visibility == "normal") != (self.geometry_source is not None)
                or not isinstance(self.selector, str) or not self.selector.strip()
                or k != budget(n, self.divisor) or not 0 < k < n or self.seed not in SEEDS
                or self.original != indices(self.original, n)):
            raise ValueError("Comparison identity, visibility, seed or budget does not match its input")
        if bool(self.arms) == bool(self.reason):
            raise ValueError("Each comparison needs either all arms or an exclusion reason")
        if self.name == "background-full-remove":
            kept = n - len(self.matches)
        elif self.name == "background-short-add":
            kept = k + len(self.matches)
        else:
            kept = k
        if any(len(a.keep) != kept or a.keep != indices(a.keep, n) for a in self.arms):
            raise ValueError("Comparison arm length or row identity violates the declared scope")
        if self.arms and self.name.startswith("context-dose-"):
            if tuple(a.name for a in self.arms) != tuple(label for label, _ in self.actual_doses):
                raise ValueError("Dose scope requires actual context counts for each arm")

    @property
    def stratum(self) -> Stratum:
        if self.reason or not self.arms:
            raise ValueError("An ineligible comparison has no scored stratum")
        return Stratum(self.case.split, self.case.revision, self.case.annotation, self.case.visibility,
                       self.geometry_source, self.name, self.divisor, self.case.grid.shape, len(self.original),
                       len(self.arms[0].keep), len(self.matches) if self.actual_doses else None,
                       self.actual_doses)

    def selected(self, arm: str) -> tuple[int, ...] | None:
        if self.reason:
            raise ValueError("Cannot score an ineligible intervention")
        if arm == "full":
            return None
        if arm == "original":
            return self.original
        for row in self.arms:
            if row.name == arm:
                return row.keep
        raise ValueError(f"Unknown arm {arm!r}")

    def trace(self, regions: Regions) -> dict:
        if regions.case != self.case or regions.geometry_source != self.geometry_source:
            raise ValueError("Trace regions must belong to this comparison")
        target = regions.target
        editing_anchor = frozenset(self.anchor)
        data = asdict(self)
        data.update(m=len(self.matches), stratum=asdict(self.stratum) if self.arms else None, n=regions.case.grid.n, k=len(self.original),
                    matched_image=regions.matched_image, geometry_ref=regions.geometry_ref, target=sorted(target),
                    coverage=regions.coverage, near1=sorted(regions.near1),
                    near2=sorted(regions.near2), far=sorted(regions.far),
                    protected=sorted(regions.protected), protected_by_question=dict(regions.protected_by_question))
        for row in data["arms"]:
            keep = frozenset(row["keep"])
            row.update(row_count=len(keep), added=sorted(keep - editing_anchor),
                       removed=sorted(editing_anchor - keep), target_kept=len(keep & target),
                       target_removed=len((editing_anchor - keep) & target),
                       target_remove_fraction=(len((editing_anchor - keep) & target) / len(editing_anchor & target)
                                               if editing_anchor & target else None),
                       near1_kept=len((keep & regions.near1) - regions.protected),
                       near2_kept=len((keep & regions.near2) - regions.protected),
                       far_kept=len((keep & regions.far) - regions.protected))
        return data


class Editor:
    def __init__(self, regions: Regions, original, feature_rows: np.ndarray, *, divisor: int, selector: str,
                 target_order=None):
        self.regions = regions
        self.n = regions.case.grid.n
        self.s = frozenset(indices(original, self.n))
        self.divisor, self.selector = divisor, selector
        if not 0 < len(self.s) < self.n or len(self.s) != budget(self.n, divisor):
            raise ValueError("Original short set K does not match the declared budget")
        if (not isinstance(feature_rows, np.ndarray) or feature_rows.ndim != 2
                or feature_rows.shape[0] != self.n or feature_rows.shape[1] < 1
                or feature_rows.dtype.kind != "f" or not np.isfinite(feature_rows).all()):
            raise ValueError("Require finite, raster-ordered floating point original merger features")
        self.d, self.r = regions.target, regions.protected
        self.full = frozenset(range(self.n))
        self.y, self.x = np.divmod(np.arange(self.n), regions.case.grid.shape[1])
        h, w = regions.case.grid.shape
        self.edge = np.minimum.reduce([self.y, h - 1 - self.y, self.x, w - 1 - self.x])
        self.location = list(zip(self.y * 2 // h, self.x * 2 // w, np.minimum(self.edge, 2)))
        self.distance = regions.distance()
        features = feature_rows.astype(np.float64, copy=False)
        self.norm = np.linalg.norm(features, axis=1)
        if not np.isfinite(self.norm).all():
            raise ValueError("Unrepresentable feature norm")
        self.b, self.b_controls, self.b_reason = self._background(features)
        self.ordinary = regions.ordinary - frozenset(self.b)
        if target_order is None:
            self.defect_order = sorted(self.d, key=lambda i: (-regions.coverage[i], i))
        else:
            target_order = tuple(target_order)
            if frozenset(indices(target_order, self.n)) != self.d:
                raise ValueError("A frozen priority order must include exactly the target rows")
            self.defect_order = list(target_order)

    def _background(self, features):
        candidates = self.regions.ordinary
        if self.regions.case.annotation == "annotated":
            if self.regions.confirmed_normal is None:
                return (), frozenset(), "confirmed-normal-grid-missing"
            candidates &= self.regions.confirmed_normal
        if any(self.norm[i] == 0 for i in self.d):
            return (), frozenset(), "zero-norm-target-feature"
        rows = sorted(i for i in candidates if self.norm[i] != 0)
        if len(rows) < 2:
            return (), frozenset(), "too-few-eligible-background-rows"
        target = sorted(self.d)
        unit_target_mean = np.mean(features[target] / self.norm[target, None], axis=0)
        score = (features[rows] / self.norm[rows, None]) @ unit_target_mean
        ranked = sorted(zip(rows, score), key=lambda pair: (-pair[1], pair[0]))
        self.b_scores = {i: float(sim) for i, sim in ranked}
        if ranked[0][1] == ranked[-1][1]:
            return (), frozenset(), "no-strict-background-score-separation"
        m = (len(rows) + 3) // 4
        b = tuple(i for i, _ in ranked[:m])
        self.b_cutoff = self.b_scores[b[-1]]
        controls = frozenset(rows) - frozenset(b)
        norm_edges = np.quantile(self.norm[rows], [0.25, 0.5, 0.75])
        self.b_strata = list(zip(np.minimum(self.edge, 2),
                                 np.digitize(self.distance, [5, 9]),
                                 np.searchsorted(norm_edges, self.norm)))
        return b, controls, None

    def _pairs(self, targets, controls, strata, rng, cap, *, scores=None):
        pool = defaultdict(list)
        for j in self._ordered(controls, rng):
            pool[strata[j]].append(j)
        if scores is not None:
            # Use eligible boundary ties for strictly higher targets first.
            # This leaves lower-scoring controls available for tied targets.
            for rows in pool.values():
                rows.sort(key=lambda j: scores[j] == self.b_cutoff)
        pairs = []
        for i in targets:
            if len(pairs) == cap:
                break
            same = pool[strata[i]]
            if not same:
                continue
            position = len(same) - 1
            gap = None
            if scores is not None:
                position = next((p for p in range(position, -1, -1) if scores[i] > scores[same[p]]), -1)
                if position < 0:
                    continue
                gap = scores[i] - scores[same[position]]
            j = same.pop(position)
            pairs.append(Match(i, j, int(self.y[j] - self.y[i]), int(self.x[j] - self.x[i]),
                               int(self.edge[j] - self.edge[i]), int(self.distance[j] - self.distance[i]),
                               float(self.norm[j] - self.norm[i]), gap))
        return tuple(pairs)

    @staticmethod
    def _ordered(rows, rng):
        rows = sorted(rows)
        rng.shuffle(rows)
        return rows

    @staticmethod
    def _ends(pairs):
        return frozenset(p.target for p in pairs), frozenset(p.ordinary for p in pairs)

    def _result(self, name, seed, arms, pairs=(), *, anchor=None, reason=None):
        anchor = self.s if anchor is None else anchor
        if bool(arms) == bool(reason):
            raise ValueError("Each comparison needs either all arms or an exclusion reason")
        if len({len(rows) for rows in arms.values()}) > 1:
            raise ValueError("Intervention arms have mismatched row counts")
        if len(set(arms.values())) != len(arms) or any(not rows or rows - self.full for rows in arms.values()):
            raise ValueError("Duplicate, empty, or invalid intervention arm")
        if any((rows & self.r) != (anchor & self.r) for rows in arms.values()):
            raise ValueError("Intervention changed protected rows")
        doses = ()
        if arms and name.startswith("context-dose-"):
            context = getattr(self.regions, name.removeprefix("context-dose-")) - self.r
            doses = tuple((label, len(rows & context)) for label, rows in arms.items())
        return Comparison(self.regions.case, self.divisor, self.selector, self.regions.geometry_source, name,
                          seed, tuple(sorted(self.s)), tuple(sorted(anchor)),
                          tuple(Arm(label, tuple(sorted(rows))) for label, rows in arms.items()),
                          pairs, reason, doses, tuple(qid for qid, _ in self.regions.protected_by_question))

    def _defect_add(self, seed, rng):
        name = "defect-add"
        outgoing = self.s & self.ordinary
        cap = min(MAX_SWAP, len(outgoing))
        pairs = self._pairs((i for i in self.defect_order if i not in self.s | self.r),
                            self.ordinary - self.s, self.location, rng, cap)
        if not pairs:
            return self._result(name, seed, {}, reason="no-editable-missing-target-or-position-match")
        d, ordinary = self._ends(pairs)
        base = self.s - set(self._ordered(outgoing, rng)[:len(pairs)])
        return self._result(name, seed, {"target": base | d, "ordinary": base | ordinary}, pairs)

    def _defect_remove(self, seed, rng):
        name = "defect-remove"
        filler = self._ordered(self.ordinary - self.s, rng)
        pairs = self._pairs((i for i in self.defect_order if i in self.s - self.r),
                            self.s & self.ordinary, self.location, rng, len(filler))
        if not pairs:
            return self._result(name, seed, {}, reason="no-editable-selected-target-or-shared-filler-match")
        d, ordinary = self._ends(pairs)
        base = self.s | set(filler[:len(pairs)])
        return self._result(name, seed, {"target": base - d, "ordinary": base - ordinary}, pairs)

    def _dose(self, family, seed, rng):
        name = f"context-dose-{family}"
        targets = getattr(self.regions, family) - self.r
        editable = self.s & (self.ordinary | targets)
        ordered = sorted(targets, key=lambda i: (i not in self.s, self.distance[i], i))
        pairs = self._pairs(ordered, self.ordinary - self.s, self.location, rng, len(editable))
        m = len(pairs)
        if not m:
            return self._result(name, seed, {}, reason="zero-matched-dose-capacity")
        target, _ = self._ends(pairs)
        outgoing = self._ordered(editable - targets, rng)
        removed_context = self.s & target
        remaining = m - len(removed_context)
        if remaining > len(outgoing):
            # Capacity also depends on how many pairs match previously selected
            # context rows. They are ordered first, so truncation removes new rows.
            pairs = pairs[:len(removed_context) + len(outgoing)]
            m = len(pairs)
            remaining = m - len(removed_context)
        if not m:
            return self._result(name, seed, {}, reason="zero-matched-dose-capacity")
        base = self.s - removed_context - set(outgoing[:remaining])
        arms = {}
        for dose in sorted({0, 1, (m + 1) // 2, m}):
            arms[f"dose-{dose}"] = base | {p.target if j < dose else p.ordinary
                                          for j, p in enumerate(pairs)}
        return self._result(name, seed, arms, pairs)

    def _factorial(self, family, seed, rng):
        name = f"factorial-{family}"
        groups = (self.d, getattr(self.regions, family))
        orders = (self.defect_order, sorted(groups[1]))
        held = tuple(g & self.s for g in groups)
        if any(g & self.r for g in held):
            return self._result(name, seed, {}, reason="cannot-create-unprotected-absent-factor")
        if sum(max(1, len(g)) for g in held) > MAX_SWAP:
            return self._result(name, seed, {}, reason="factorial-shared-swap-cap-exceeded")
        controls = self.ordinary - self.s
        required = [i for order, selected in zip(orders, held) for i in order if i in selected]
        pairs = self._pairs(required, controls, self.location, rng, len(required))
        if len(pairs) != len(required):
            return self._result(name, seed, {}, reason="unmatched-required-factor-row")
        required_targets, used_controls = self._ends(pairs)
        controls -= used_controls
        missing = [tuple(i for i in order if i not in self.r)
                   for order, selected in zip(orders, held) if not selected]
        if len(missing) == 2:
            # Trying each feasible first-factor stratum avoids consuming the only
            # available control for the second factor when another match exists.
            left = self._pairs(missing[0], controls, self.location, rng, self.n)
            for p in left:
                right = self._pairs(missing[1], controls - {p.ordinary}, self.location, rng, 1)
                if right:
                    pairs += (p,) + right
                    break
            else:
                return self._result(name, seed, {}, reason="no-disjoint-factor-controls")
        elif missing:
            extra = self._pairs(missing[0], controls, self.location, rng, 1)
            if not extra:
                return self._result(name, seed, {}, reason="missing-factor-position-match")
            pairs += extra
        fillers = self._ordered(self.s & self.ordinary, rng)
        blanks = len(pairs) - len(required_targets)
        if blanks > len(fillers):
            return self._result(name, seed, {}, reason="too-few-editable-factor-slots")
        base = self.s - required_targets - set(fillers[:blanks])
        arms = {}
        for label, active in (("neither", frozenset()), ("d", self.d),
                              ("c", groups[1]), ("both", self.d | groups[1])):
            arms[label] = base | {p.target if p.target in active else p.ordinary for p in pairs}
        return self._result(name, seed, arms, pairs)

    def _background_pairs(self, targets, controls, seed, rng, cap, kind):
        targets = tuple(targets)
        pairs = self._pairs(targets, controls, self.b_strata, rng, cap, scores=self.b_scores)
        if pairs:
            return pairs, None
        control_strata = {self.b_strata[i] for i in controls}
        reason = "no-background-stratum-match-or-shared-slot"
        if cap and any(self.b_strata[i] in control_strata for i in targets):
            reason = "no-strict-background-score-separation"
        return (), self._result(kind, seed, {}, reason=reason)

    def _background_edit(self, kind, seed, rng):
        if self.b_reason:
            return self._result(kind, seed, {}, reason=self.b_reason)
        if kind == "background-full-remove":
            targets = self.b
            controls = self.b_controls
            anchor = self.full
            cap = MAX_SWAP
        elif kind == "background-remove":
            targets = (i for i in self.b if i in self.s)
            controls = self.b_controls & self.s
            anchor = self.s
            filler = self._ordered(self.b_controls - self.s, rng)
            cap = min(MAX_SWAP, len(filler))
        else:
            targets = (i for i in self.b if i not in self.s)
            controls = self.b_controls - self.s
            anchor = self.s
            cap = MAX_SWAP
        pairs, missing = self._background_pairs(targets, controls, seed, rng, cap, kind)
        if missing:
            return missing
        b, ordinary = self._ends(pairs)
        if kind.endswith("remove"):
            shared = anchor if kind == "background-full-remove" else anchor | set(filler[:len(pairs)])
            arms = {"high-similarity": shared - b, "ordinary": shared - ordinary}
        else:
            arms = {"high-similarity": anchor | b, "ordinary": anchor | ordinary}
        return self._result(kind, seed, arms, pairs, anchor=anchor)

    def _background_reverse(self, removed, seed, rng):
        name = "background-reverse"
        if removed.reason:
            return self._result(name, seed, {}, reason=removed.reason)
        targets = tuple(p.target for p in removed.matches)
        pairs, missing = self._background_pairs(targets, self.b_controls - self.s, seed, rng, len(targets), name)
        if missing:
            return missing
        if len(pairs) != len(targets):
            return self._result(name, seed, {}, reason="cannot-restore-the-same-background-group")
        b, ordinary = self._ends(pairs)
        common = self.s - b
        return self._result(name, seed, {"high-similarity": common | b, "ordinary": common | ordinary}, pairs)

    def comparisons(self, seed: int) -> tuple[Comparison, ...]:
        if type(seed) is not int or seed not in SEEDS:
            raise ValueError("Use one of the frozen intervention seeds")
        rng = random.Random(f"E002/{seed}")
        baseline = self._result("full-vs-original", seed, {"original": self.s})
        comparisons = [baseline, self._defect_add(seed, rng), self._defect_remove(seed, rng)]
        for family in ("near1", "near2", "far"):
            comparisons.extend((self._dose(family, seed, rng), self._factorial(family, seed, rng)))
        removed = self._background_edit("background-remove", seed, rng)
        comparisons.extend((removed, self._background_reverse(removed, seed, rng)))
        # Full removal depends on the image and seed alone. Reuse its matching
        # across selectors and budgets.
        full_rng = random.Random(f"E002/full-remove/{self.regions.case.image}/{seed}")
        comparisons.append(self._background_edit("background-full-remove", seed, full_rng))
        comparisons.append(self._background_edit("background-short-add", seed, rng))
        return tuple(comparisons)

    def trace(self, comparisons: tuple[Comparison, ...]) -> dict:
        return dict(
            ordinary=sorted(self.ordinary), background_candidates=self.b,
            background_controls=sorted(self.b_controls), background_scores=getattr(self, "b_scores", {}),
            pool_counts={
                label: {"selected": len(pool & self.s), "unselected": len(pool - self.s)}
                for label, pool in (("d", self.d), ("r", self.r), ("near1", self.regions.near1),
                                    ("near2", self.regions.near2), ("far", self.regions.far),
                                    ("ordinary", self.ordinary), ("b", frozenset(self.b)),
                                    ("b-controls", self.b_controls))
            },
            background_excluded_reason=self.b_reason,
            comparisons=[comparison.trace(self.regions) for comparison in comparisons],
        )


def host_keep(prompt, grid, rows: tuple[int, ...]):
    """Translate an executable arm to E001 Host.answer's keep argument."""
    if (prompt.shape != grid.shape or tuple(prompt.grid) != ([1, 2 * grid.shape[0], 2 * grid.shape[1]],)
            or len(prompt.query) != grid.n or len(prompt.qpos) != grid.n or prompt.ref_n):
        raise ValueError("Prompt must contain the single, aligned E002 query grid")
    keep = indices(rows, grid.n)
    if keep != rows or not keep:
        raise ValueError("Require a non-empty original raster-order subsequence")
    if len(keep) == grid.n:
        return None
    # Lazy import for CPU-only planning and statistics.
    import torch

    return torch.tensor(keep, dtype=torch.long, device=prompt.query.device)
