"""R46. Separate low-side distance, anomaly weighting and coverage under the live c18 gate."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from frontend import FULL_GRID, native
import joint
import live_cuts as lc
from route_arms import row_signature
import tracks


PARENT = "c18_p_j"
LOW = tracks.LOW_FIXED
CHECK = "r46_identity"


class Spec(NamedTuple):
    distance_mode: str
    weight: float
    schedule: str


SPECS = {
    CHECK: Spec("mapped", 2., "fixed"),
    "r46_no_cover": Spec("mapped", 2., "off"),
    "r46_no_both": Spec("plain", 2., "off"),
    "r46_rank_only": Spec("mapped", 0., "off"),
    "r46_raw_only": Spec("raw", 0., "off"),
    "r46_plain_only": Spec("plain", 0., "off"),
    "r46_raw_fixed": Spec("raw", 2., "fixed"),
    "r46_raw_off": Spec("raw", 2., "off"),
}
ALL = list(SPECS)
ARMS = ALL[1:]
TRACE = ("distance_mode", "weight", "schedule", "coverage_mode", "residual_used",
         "residual_distance", "residual_cover", "residual_sha")


def needs(arm):
    if arm not in SPECS:
        raise KeyError(arm)
    return lc.needs(PARENT)


def settings(arm, branch):
    """Describe actual operands. Native residual_cover is a second rank map, not the base Gram."""
    mode, weight, schedule = SPECS[arm]
    if branch == "H":
        mode, weight, schedule = "joint", None, "off"
    elif branch != "L":
        raise ValueError("expected L or H")
    cover = ("off" if schedule == "off" else "raw" if mode == "raw" else "plain")
    return dict(distance_mode=mode, weight=weight, schedule=schedule, coverage_mode=cover,
                residual_used=mode in ("mapped", "raw"), residual_distance=mode == "mapped",
                residual_cover=False)


def _low(arm, gram, merger_a, residual, k):
    if k != 192:
        raise ValueError("R46 requires 192 rows")
    if LOW != "X_RO_2_FO" or native.PARAMETERS[LOW] != (2., "fixed", True, False):
        raise ValueError("LF parameters changed")
    state = settings(arm, "L")
    opts = {}
    if state["weight"] == 0:
        # The native settings resolver also disables coverage when weight is zero.
        opts["weight"] = 0.
    elif state["schedule"] == "off":
        opts["schedule"] = "off"
    if not state["residual_distance"]:
        opts["residual_distance"] = False
    effective = tracks._settings(LOW, opts.get("weight"), opts.get("schedule"),
                                 opts.get("residual_distance"), None)
    assert all(state[key] == value for key, value in effective._asdict().items())
    # The native kernel uses its first Gram for both distance and local coverage.
    basis = residual if state["distance_mode"] == "raw" else gram
    remap = residual if state["residual_distance"] else None
    order, info = tracks.select(LOW, k, basis, merger_a, remap, **opts)
    assert info == dict(action=LOW, steps=k, x=None, tracks={LOW: k})
    return order, dict(info, **state)


def select(arm, gram, merger_a, residual=None, k=192):
    """CPU low-branch entry. Inputs may be FP32 arrays or zero-argument suppliers."""
    if k != 192:
        raise ValueError("R46 requires 192 rows")
    matrix = None
    if settings(arm, "L")["residual_used"]:
        matrix = residual() if callable(residual) else residual
    order, info = _low(arm, gram, merger_a, matrix, k)
    info["residual_sha"] = row_signature(matrix) if matrix is not None else None
    return order, info


def _common(f, k):
    maps, gram = f.maps, f.gram
    fit, _ = lc._fit(f.bank, lc.NO_MEAN)
    branch, action, signals = lc.classify(PARENT, maps, fit, k)
    meta = dict(parent_arm=PARENT, gate_arm=lc.NO_MEAN, branch=branch, signals=signals,
                maps_sha=row_signature(maps), merger_sha=row_signature(maps[0]),
                gram_sha=row_signature(gram), dual=False, local_used=False)
    state = dict(meta=meta, bank=f.bank, gram=gram, maps=maps)
    if branch == "H":
        assert action == lc.JOINT
        state["high"] = joint.select(maps[0], gram, k, "joint", inspect=False)[0]
    else:
        assert branch == "L" and action == LOW
    return state


def pick(f, arm, k=192):
    """Quality worker. State lives only on this query's Fields."""
    needs(arm)
    if k != 192:
        raise ValueError("R46 requires 192 rows")
    if not hasattr(f, "_r46"):
        f._r46 = _common(f, k)
    state = f._r46
    if state["bank"] is not f.bank or state["maps"] is not f.maps or state["gram"] is not f.gram:
        raise ValueError("R46 state crossed query boundaries")
    meta = state["meta"]
    if "high" in state:
        info = dict(meta, action=lc.JOINT, steps=k, x=None, tracks={lc.JOINT: k},
                    residual_sha=None, **settings(arm, "H"))
        return state["high"].copy(), info

    use = settings(arm, "L")["residual_used"]
    if use and "residual" not in state:
        state["residual"] = f.residual
        state["residual_sha"] = row_signature(state["residual"])
    matrix = state["residual"] if use else None
    gram, a = state["gram"], state["maps"][0]
    order, info = _low(arm, gram, a, matrix, k)
    if arm in ("r46_plain_only","r46_raw_only"):
        from farthest import witness
        info["step_ties"]=witness(gram if arm=="r46_plain_only" else matrix,order)
    if arm == CHECK:
        expected, truth = native.select(LOW, FULL_GRID, k, gram, a, matrix, trace=False)
        assert np.array_equal(order, expected) and all(info[key] == v for key, v in truth.items())
    return order, dict(meta, **info, residual_sha=state["residual_sha"] if use else None)


def audit(root, frozen):
    from residual_track_verify import audit as check
    return check(root, frozen)
