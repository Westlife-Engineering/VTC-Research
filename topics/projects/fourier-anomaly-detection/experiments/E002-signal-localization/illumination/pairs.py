"""One paired A2 light change within a fixed category, arm and method."""
from __future__ import annotations

from math import fsum, isclose

import numpy as np
import pandas as pd


_KINDS = ("normal", "tiny")
_REQUIRED = ("kind", "score", "threshold", "opened", "coverage", "expected", "miss")


def _check_frame(frame):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("expected a pandas DataFrame")
    idx = frame.index
    if (isinstance(idx, pd.MultiIndex) or idx.name != "group" or not idx.is_unique
            or idx.hasnans or "group" in frame.columns):
        raise ValueError("expected one row per nonmissing group, indexed by group")
    if not frame.columns.is_unique or not set(_REQUIRED).issubset(frame.columns):
        raise ValueError("missing or duplicate columns")
    if frame.kind.isna().any() or set(frame.kind) != set(_KINDS):
        raise ValueError("both normal and tiny groups are required, with no other kinds")


def _values(frame):
    tiny = frame.kind.eq("tiny").to_numpy(dtype=bool)
    values = {}
    for name in _REQUIRED[1:]:
        series = frame[name]
        dtype = series.dtype
        if name in ("score", "coverage", "expected"):
            if not pd.api.types.is_float_dtype(dtype) or dtype.itemsize != 8:
                raise ValueError(f"{name} must be FP64")
        elif not (pd.api.types.is_float_dtype(dtype) or pd.api.types.is_integer_dtype(dtype)
                  or (name in ("miss", "opened") and pd.api.types.is_bool_dtype(dtype))):
            raise ValueError(f"invalid numeric type for {name}")
        x = series.to_numpy(dtype=np.float64, na_value=np.nan)
        if name in ("coverage", "expected", "miss"):
            if not np.isnan(x[~tiny]).all():
                raise ValueError(f"normal groups must have missing {name}")
            x = x[tiny]
            if not ((x >= 0) & (x <= 1)).all():
                raise ValueError(f"invalid tiny {name}")
        elif not np.isfinite(x).all():
            raise ValueError(f"nonfinite {name}")
        if name in ("opened", "miss") and not ((x == 0) | (x == 1)).all():
            raise ValueError(f"nonbinary {name}")
        values[name] = x
    if frame.threshold.nunique() != 1 or values["threshold"][0] < 0:
        raise ValueError("threshold must be constant and nonnegative")
    if not np.array_equal(values["opened"], values["score"] > values["threshold"]):
        raise ValueError("opened must equal score > threshold")
    return values


def _mean(x):
    return fsum(x) / len(x)


def describe(base: pd.DataFrame, other: pd.DataFrame) -> dict[str, int | float]:
    """Compare a standard light to one offset light. Both frames are read-only.

    Use unique group indices named 'group'. Kinds must match after alignment.
    Optional category, arm and method columns must each be constant and match
    across frames if supplied. Input score, coverage and expected are FP64.
    Only tiny rows have coverage, tie-averaged coverage (expected) and binary
    complete miss. All output counts are Python ints and means are fractions
    except margins, which use the input score scale. Threshold is shared.

    For K in {normal, tiny}, K_n counts groups, K_00/01/10/11 counts paired
    gates in base then other order, and K_up/down/same counts exact score
    changes. K_margin_L and K_open_L are mean score minus threshold and open
    fraction at L in {base, other}. pairs = tiny_n * normal_n. win_L and tie_L
    count tiny scores above or equal to normal scores at that light over this
    Cartesian product. auc_L credits a tie by half.

    coverage_L, expected_L, miss_L, gated_L and gated_expected_L average over
    all tiny groups, including closed ones. gated_delta = gate + position is
    the other-minus-base gated coverage change. gate weights the gate change
    by mean coverage across the two lights within each group. position weights
    the coverage change by the two-light mean gate. gated_expected_delta,
    gate_expected and position_expected repeat this using tie expectations.
    """
    _check_frame(base)
    _check_frame(other)
    if len(base) != len(other) or not base.index.isin(other.index).all():
        raise ValueError("group sets differ")
    other = other.reindex(base.index)
    if not np.array_equal(base.kind, other.kind):
        raise ValueError("paired groups have different kinds")
    for key in ("category", "arm", "method"):
        if key in base or key in other:
            if any(key not in frame or frame[key].isna().any() or frame[key].nunique() != 1
                   for frame in (base, other)) or base[key].iat[0] != other[key].iat[0]:
                raise ValueError(f"unmatched or mixed {key}")
    x, y = _values(base), _values(other)
    threshold = float(x["threshold"][0])
    if y["threshold"][0] != threshold:
        raise ValueError("thresholds differ between lights")
    tiny = base.kind.eq("tiny").to_numpy(dtype=bool)
    sides = (("base", x), ("other", y))
    out = {"threshold": threshold}
    for kind, mask in (("normal", ~tiny), ("tiny", tiny)):
        n = int(mask.sum())
        out[kind+"_n"] = n
        code = (2*x["opened"][mask] + y["opened"][mask]).astype(np.int64)
        for j, count in enumerate(np.bincount(code, minlength=4)):
            out[f"{kind}_{j:02b}"] = int(count)
        a, b = x["score"][mask], y["score"][mask]
        for name, test in (("up", b > a), ("down", b < a), ("same", b == a)):
            out[f"{kind}_{name}"] = int(test.sum())
        for light, side in sides:
            out[f"{kind}_margin_{light}"] = _mean(side["score"][mask] - threshold)
            out[f"{kind}_open_{light}"] = _mean(side["opened"][mask])

    out["pairs"] = out["normal_n"] * out["tiny_n"]
    for light, side in sides:
        normal = np.sort(side["score"][~tiny])
        abnormal = side["score"][tiny]
        wins = int(np.searchsorted(normal, abnormal, side="left").sum())
        ties = int(np.searchsorted(normal, abnormal, side="right").sum()) - wins
        out["win_"+light] = wins
        out["tie_"+light] = ties
        out["auc_"+light] = (wins + 0.5*ties) / out["pairs"]
        out["miss_"+light] = _mean(side["miss"])

    g, h = x["opened"][tiny], y["opened"][tiny]
    for name, suffix in (("coverage", ""), ("expected", "_expected")):
        a, b = x[name], y[name]
        out[name+"_base"], out[name+"_other"] = _mean(a), _mean(b)
        key = "gated"+suffix
        out[key+"_base"], out[key+"_other"] = _mean(g*a), _mean(h*b)
        gate = _mean((h-g) * (a+b) * 0.5)
        position = _mean((b-a) * (g+h) * 0.5)
        if not isclose(gate+position, out[key+"_other"]-out[key+"_base"],
                       rel_tol=0.0, abs_tol=1e-15):
            raise ArithmeticError("gated decomposition does not close")
        out["gate"+suffix] = gate
        out["position"+suffix] = position
        out[key+"_delta"] = gate+position
    return out
