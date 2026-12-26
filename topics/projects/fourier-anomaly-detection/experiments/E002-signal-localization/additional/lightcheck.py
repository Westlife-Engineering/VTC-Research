"""Independent, aggregate-only check of the frozen J development light contrasts.

The original tables stay intact. All sign decisions below use rational numbers.
Only comparisons against previously serialized metrics use a rounding tolerance.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import isfinite

import pandas as pd

from signalops.publish import FORBIDDEN


_ARMS = "LMHN"
_CONTROLS = ("Q11", "PhiNegTop", "PhiMeanTop", "PhiNegD", "RawD", "LapD")
_SWAPS = ("PhiDLocRaw", "PhiDLocQ19")
_METHODS = ("PhiD", *_CONTROLS, *_SWAPS)
_PAIRS = ([("PhiD", m) for m in _CONTROLS] + [(m, "PhiD") for m in _SWAPS]
          + [(m, "Q11") for m in ("PhiNegTop", "PhiMeanTop", "PhiNegD")]
          + [("PhiMeanTop", "PhiNegTop")])
_CORRECTION = ("L", "PhiMeanTop", "PhiNegTop")
_MIN_GROUPS = 5
_ATOL = 1e-12


def _need(condition, description):
    if not condition:
        raise ValueError(description)


def _coverage(value, regions):
    """Recover the integer number of regions meeting the original half-area rule."""
    _need(regions > 0 and int(regions) == regions and 0 <= value <= 1, "invalid tiny coverage")
    fraction = Fraction(round(value*regions), int(regions))
    _need(abs(float(fraction)-value) <= _ATOL, "coverage disagrees with region count")
    return fraction


def _observations(images):
    keep = (images.area.eq(10) & images.hot.eq(1) & images.ref.eq("main") & images.db.eq("a2")
            & images.kind.isin(("normal", "tiny")) & images.method.isin(_METHODS))
    fields = ["uid", "category", "kind", "light", "group", "regions"]
    data = images.loc[keep, fields + ["arm", "method", "score", "coverage"]]
    roster = data[fields].drop_duplicates()
    _need(not roster.isna().any().any() and roster.uid.is_unique, "inconsistent light roster")
    # J has exactly one image per group and light. Fail on duplicates instead of
    # assigning another vote to a group or matching unpaired views by row order.
    _need(not roster.duplicated(["category", "kind", "group", "light"]).any(),
          "multiple images for a group in one light")
    _need(set(data.arm) == set(_ARMS) and not data.duplicated(["arm", "method", "uid"]).any()
          and len(data) == len(roster)*len(_ARMS)*len(_METHODS), "incomplete J panel")
    _need(set(roster.category) == {"fabric", "rice", "sheet_metal", "vial"}, "wrong A2 classes")
    cells = defaultdict(dict)
    for row in data.itertuples(index=False):
        _need(isfinite(row.score) and row.score >= 0, "invalid image score")
        c = _coverage(row.coverage, row.regions) if row.kind == "tiny" else None
        cells[row.arm, row.category, row.light, row.kind, row.method][row.group] = (row.score, c)
    return cells, roster.groupby("category").light.agg(set).to_dict()


def _ratio(c, r):
    total = sum(c)
    if not total:
        return None
    return sum(w*x for w, x in zip(c, r, strict=True)) / total


@dataclass(frozen=True)
class _Cell:
    normal_groups: int
    c: tuple[Fraction, ...]
    r: tuple[Fraction, ...]

    @property
    def covered(self):
        return sum(w > 0 for w in self.c)

    @property
    def conditional(self):
        return _ratio(self.c, self.r)

    @property
    def supported(self):
        return min(self.normal_groups, len(self.c)) >= _MIN_GROUPS


def _cell(negatives, tiny, normal_ids, tiny_ids):
    normal = sorted(negatives[k][0] for k in normal_ids)
    n = len(normal)
    coverage = tuple(tiny[k][1] for k in tiny_ids)
    if min(n, len(coverage)) < _MIN_GROUPS:
        return _Cell(n, coverage, ())
    # The two insertion positions count < and <=, giving exact half credit.
    ranks = tuple(Fraction(bisect_left(normal, tiny[k][0])+bisect_right(normal, tiny[k][0]), 2*n)
                  for k in tiny_ids)
    return _Cell(n, coverage, ranks)


def _moments(cell):
    n = len(cell.c)
    keep = cell.covered
    values = dict(rank=sum(cell.r)/n, coverage=sum(cell.c)/n,
                  joint=sum(c*r for c, r in zip(cell.c, cell.r))/n,
                  coverage_rank=cell.conditional, covered_fraction=Fraction(keep, n))
    for event, positive in (("covered", True), ("uncovered", False)):
        ranks = [r for c, r in zip(cell.c, cell.r) if (c > 0) == positive]
        values[event+"_rank"] = sum(ranks)/len(ranks) if len(ranks) >= _MIN_GROUPS else None
        values[event+"_rank_min"] = min(ranks) if len(ranks) >= _MIN_GROUPS else None
        values[event+"_rank_max"] = max(ranks) if len(ranks) >= _MIN_GROUPS else None
    for field, sequence in (("rank", cell.r), ("group_rank", cell.r), ("coverage", cell.c)):
        values[field+"_min"] = min(sequence)
        values[field+"_max"] = max(sequence)
    return values


def _verify(record, cell, original=None):
    counts = dict(normal_groups=cell.normal_groups, tiny_groups=len(cell.c),
                  covered_groups=cell.covered, uncovered_groups=len(cell.c)-cell.covered)
    status = ("descriptive" if cell.supported else
              "missing_support" if not cell.normal_groups or not cell.c else "low_support")
    _need(record.status == status, "incorrect light support status")
    for name, count in counts.items():
        _need(getattr(record, name) == count, "light count mismatch for "+name)
    if not cell.supported:
        for name in ("rank", "coverage", "joint", "coverage_rank", "covered_rank", "uncovered_rank"):
            _need(pd.isna(getattr(record, name)), "unexpected low-support light estimate")
        return
    values = _moments(cell)
    prior = _moments(original) if original is not None else {}
    for field in ("rank", "coverage", "coverage_rank"):
        before = prior.get(field)
        current = values[field]
        values[field+"_delta"] = current-before if before is not None and current is not None else None
    changes = [r-s for r, s in zip(cell.r, original.r, strict=True)] if original is not None else []
    values["rank_delta_min"] = min(changes, default=None)
    values["rank_delta_max"] = max(changes, default=None)
    for key, expected in values.items():
        observed = getattr(record, key)
        if expected is None:
            _need(pd.isna(observed), "unexpected light estimate for "+key)
        else:
            _need(abs(observed-float(expected)) <= _ATOL, "light estimate mismatch for "+key)


def _verified_pairs(images, lights):
    cells, views = _observations(images)
    refs = {(r.arm, r.category, r.method, r.light, r.paired_light): r for r in lights.itertuples()}
    _need(len(refs) == len(lights) and lights.db.eq("a2").all() and lights.scope.eq("paired").all(),
          "duplicate or unexpected light reference")
    for arm, category in product(_ARMS, sorted(views)):
        _need("standard" in views[category], "missing standard illumination")
        for other in sorted(views[category]-{"standard"}):
            pair = ("standard", other)

            def matched(kind):
                a, b = (cells[arm, category, light, kind, "Q11"] for light in pair)
                return sorted(a.keys() & b.keys())

            normal_ids, tiny_ids = matched("normal"), matched("tiny")
            matched_cells = {}
            for method in _METHODS:
                before, after = (_cell(cells[arm, category, light, "normal", method],
                                       cells[arm, category, light, "tiny", method],
                                       normal_ids, tiny_ids) for light in pair)
                for a, b, cell, original in (("standard", other, before, None),
                                            (other, "standard", after, before)):
                    key = (arm, category, method, a, b)
                    _need(key in refs, "missing light reference")
                    _verify(refs.pop(key), cell, original)
                matched_cells[method] = before, after
            yield dict(arm=arm, db="a2", category=category, light=other,
                       normal_groups=len(normal_ids), tiny_groups=len(tiny_ids)), matched_cells
    _need(not refs, "unused light reference")


def _comparison(keys, method, control, pair):
    a, b = pair[method]
    x, y = pair[control]
    if method not in _SWAPS:
        _need(a.c == x.c and b.c == y.c, "fixed-location coverage changed")
    else:
        _need(a.r == x.r and b.r == y.r, "fixed-score rank changed")
    counts = dict(standard_method_covered=a.covered, other_method_covered=b.covered,
                  standard_control_covered=x.covered, other_control_covered=y.covered)
    status = ("low_support" if not a.supported else
              "zero_coverage" if not min(counts.values()) else "descriptive")
    row = dict(**keys, method=method, control=control, **counts,
               covered_ge5=min(counts.values()) >= _MIN_GROUPS, status=status,
               eligible=status == "descriptive")
    if row["eligible"]:
        std, alt = a.conditional-x.conditional, b.conditional-y.conditional
        row.update(standard_method_rank=float(a.conditional), other_method_rank=float(b.conditional),
                   standard_control_rank=float(x.conditional), other_control_rank=float(y.conditional),
                   standard_delta=float(std), other_delta=float(alt), reversal=std*alt < 0)
    return row


def _composition(keys, pair):
    a, b = pair["PhiD"]
    x, y = pair["Q11"]
    _need(a.c == x.c and b.c == y.c, "PhiD and Q11 require identical coverage")
    shared = sum(c > 0 and d > 0 for c, d in zip(a.c, b.c, strict=True))
    status = ("low_support" if not a.supported else
              "zero_coverage" if not min(a.covered, b.covered) else "descriptive")
    row = dict(**keys, method="PhiD", control="Q11", standard_covered_groups=a.covered,
               other_covered_groups=b.covered, shared_covered_groups=shared,
               standard_covered_ge5=a.covered >= _MIN_GROUPS, other_covered_ge5=b.covered >= _MIN_GROUPS,
               shared_covered_ge5=shared >= _MIN_GROUPS, status=status, eligible=status == "descriptive")
    if row["eligible"]:
        # Tiny-group order is fixed by matched(). Hold C on one view and
        # evaluate both differences of same-light normal ranks at those weights.
        r0 = tuple(i-j for i, j in zip(a.r, x.r, strict=True))
        r1 = tuple(i-j for i, j in zip(b.r, y.r, strict=True))
        s0, s1 = _ratio(a.c, r0), _ratio(a.c, r1)
        t0, t1 = _ratio(b.c, r0), _ratio(b.c, r1)
        row.update(standard_delta=float(s0), other_delta=float(t1),
                   standard_C_other_R=float(s1), other_C_standard_R=float(t0),
                   reversal=s0*t1 < 0, fixed_standard_reversal=s0*s1 < 0,
                   fixed_other_reversal=t0*t1 < 0)
    return row


def _correct(gates, verified):
    key = ["arm", "method", "control"]
    index = gates.set_index(key, verify_integrity=True)
    _need(set(index.index) == {(a, m, c) for a in _ARMS for m, c in _PAIRS},
          "expected the original 48 J comparisons")
    eligible = verified.loc[verified.eligible]
    counts = eligible.groupby(key).reversal.agg(["size", "sum"]).reindex(index.index, fill_value=0)
    _need(counts["size"].eq(index.light_comparisons).all(), "light support count changed")
    changed = index.loc[counts["sum"].ne(index.rank_reversals)]
    _need(list(changed.index) == [_CORRECTION] and changed.rank_reversals.iloc[0] == 1
          and counts.loc[_CORRECTION, "sum"] == 0, "unexpected reversal discrepancy")
    corrected = gates.copy(deep=True)
    corrected.loc[pd.MultiIndex.from_frame(gates[key]) == _CORRECTION, "rank_reversals"] = 0
    return corrected


def report(images: pd.DataFrame, lights: pd.DataFrame, gates: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Recheck J's original development frames without altering any input or file.

    'light' denotes the nonstandard side. The reported deltas are method minus
    control in E[C*R]/E[C]. Both conditional weights are recomputed at each
    illumination unless the column explicitly holds C on the other side.
    """
    rows, decompositions = [], []
    for keys, pair in _verified_pairs(images, lights):
        rows.extend(_comparison(keys, m, c, pair) for m, c in _PAIRS)
        decompositions.append(_composition(keys, pair))
    verified = pd.DataFrame(rows)
    result = dict(gates_corrected=_correct(gates, verified), lights_verified=verified,
                  composition=pd.DataFrame(decompositions))
    _need(all(not FORBIDDEN.intersection(frame.columns) for frame in result.values()),
          "private column in aggregate audit")
    return result
