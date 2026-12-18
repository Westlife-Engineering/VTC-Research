"""P20e routing and prevalence-standardized AP on CPU."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
sys.path[:0] = [str(EXT.parent), str(EXT), str(EXT / "top_tier")]
import common6 as common
import tier as tier_design

ALL = common.ALL
SOURCE, L4, T = tier_design.SOURCE, tier_design.L4, tier_design.T
SPLITS = (("dev", "KSDD2"), *product(("cal", "test"), common.DS))
ATOMS = ((1, 0), (2, 0), (2, 1))
MASKS = tuple(range(1 << len(ATOMS)))
GROUPS = tuple(product(SOURCE, L4, T))
GROUP_INDEX = {group: j for j, group in enumerate(GROUPS)}
SEEN = {}
DESIGN = {}
for (signal, mode, threshold), mask in product(GROUPS, MASKS):
    arm = f"LS{len(DESIGN):04d}"
    SEEN[signal, mode, threshold, mask] = arm
    DESIGN[arm] = dict(arm=arm, signal=signal, mode=mode, threshold=threshold, mask=mask)

PATHS = tuple(DESIGN)
ONLY = tuple("ONLY_" + arm for arm in PATHS)
REM = tuple("REM_" + arm for arm in PATHS)
ARMS = ALL + PATHS + ONLY + REM
PATH_INDEX = {arm: j for j, arm in enumerate(PATHS)}
ARM_INDEX = {arm: j for j, arm in enumerate(ARMS)}
CHECKS = {
    SEEN[(*group, mask)]: tier_design.key(*group, rule)
    for group, (mask, rule) in product(GROUPS, ((0, "base"), (7, "lower")))
}
common.require(len(GROUP_INDEX) == 132 and len(PATH_INDEX) == 1056
               and len(ARM_INDEX) == 3232 and len(ALL) == 64, "P20e inventory")

_PARENT_PATH_INDEX = {arm: j for j, arm in enumerate(tier_design.PATHS)}
_PARENT_ARM_INDEX = {arm: j for j, arm in enumerate(tier_design.ARMS)}
_BASE = [tier_design.key(*group) for group in GROUPS]
_LOWER = [tier_design.key(*group, "lower") for group in GROUPS]
_BASE_PARENT = [_PARENT_PATH_INDEX[arm] for arm in _BASE]
_LOWER_PARENT = [_PARENT_PATH_INDEX[arm] for arm in _LOWER]
_BASE_AND_LOWER = (*_BASE, *_LOWER)
_WITNESS = [SEEN[(*group, mask)] for mask in (0, 7) for group in GROUPS]
_MODES = {mode: [j for j, group in enumerate(GROUPS) if group[1] == mode] for mode in L4}
_AP_COLUMN_BLOCK = 128


def _levels(features):
    """Compute the same four-level gates as P20b from its normalized fields."""
    fields = tier_design.fields(features)
    grid = np.asarray(T)
    level_for = tier_design.old.prior.levels_for
    base = {s: level_for(fields[s], 4, grid).astype(np.int8) for s in SOURCE}
    minimum = level_for(fields["minimum"], 4, grid).astype(np.int8)
    lower = {s: np.where(v == 3, v, minimum) for s, v in base.items()}
    return tuple(np.concatenate([values[s] for s, _ in product(SOURCE, L4)], axis=1)
                 for values in (base, lower))


def _switches(base, lower):
    common.require(base.shape == lower.shape and np.isin(base, (0, 1, 2, 3)).all()
                   and (lower >= 0).all() and (lower <= base).all()
                   and np.array_equal(base == 3, lower == 3), "P20e domain of level changes")
    transitions = np.zeros(base.shape, dtype=np.uint8)
    for bit, (before, after) in enumerate(ATOMS):
        transitions[(base == before) & (lower == after)] = 1 << bit
    common.require(np.array_equal(transitions != 0, base != lower), "uncovered P20e level change")
    return (transitions[:, :, None] & np.asarray(MASKS, dtype=np.uint8)) != 0


def _check_grouping(q, references, levels, decisions):
    """A product and endpoint-table mode share the same decision at each level."""
    rows = {}
    for i, row in enumerate(q):
        rows.setdefault(row["category"], []).append(i)
    common.require(rows.keys() == references.keys() and len({r["id"] for r in q}) == len(q),
                   "P20e product membership")
    for cat, indices in rows.items():
        common.require(len(references[cat]) >= 12
                       and {q[i]["group_id"] for i in indices}.isdisjoint(
                           r["group_id"] for r in references[cat]), f"P20e reference overlap: {cat}")
        for mode, columns in _MODES.items():
            idx = np.ix_(indices, columns)
            bands = np.concatenate([a[idx].ravel() for a in levels])
            for key, arrays in decisions.items():
                observed = np.concatenate([a[idx].ravel() for a in arrays])
                for level in range(4):
                    values = observed[bands == level]
                    common.require(not values.size or (values == values[0]).all(),
                                   f"inconsistent P20b {key} for {cat}, {mode}, level {level}")


def _assemble(q, references, parent_x, parent_meta, features):
    n = len(q)
    common.require(parent_x.shape == (n, len(tier_design.ARMS)) and parent_x.dtype == np.float64
                   and features.shape == (n, len(tier_design.SIGNALS))
                   and set(parent_meta) == {"choices", "shift"}, "P20e parent shapes")
    common.require(all(a.shape == (n, len(tier_design.PATHS)) for a in parent_meta.values())
                   and parent_meta["choices"].dtype == np.int16
                   and parent_meta["shift"].dtype == np.float64, "P20e parent decision shapes")
    base, lower = _levels(features)
    switch = _switches(base, lower)
    decisions = {key: (a[:, _BASE_PARENT], a[:, _LOWER_PARENT])
                 for key, a in parent_meta.items()}
    common.require(all(np.isin(a, tier_design.HOST).all() for a in decisions["choices"])
                   and all(np.isfinite(a).all() for a in decisions["shift"]), "P20e parent decisions")
    _check_grouping(q, references, (base, lower), decisions)

    meta = {"base_level": base, "lower_level": lower}
    for key, (before, after) in decisions.items():
        picked = np.where(switch, after[:, :, None], before[:, :, None])
        common.require(np.array_equal(picked[:, :, 0], before) and np.array_equal(picked[:, :, 7], after),
                       f"P20b decision mismatch: {key}")
        meta[key] = picked.reshape(n, len(PATHS))

    source = parent_x[:, :len(ALL)]
    common.require(np.isfinite(source).all(), "P20e source scores")
    x = np.empty((n, len(ARMS)), dtype=np.float64)
    x[:, :len(ALL)] = source
    answer = x[:, len(ALL):len(ALL) + len(PATHS)]
    only = x[:, len(ALL) + len(PATHS):len(ALL) + 2 * len(PATHS)]
    removed = x[:, -len(PATHS):]
    answer[:] = np.take_along_axis(source, meta["choices"], axis=1)
    np.add(source[:, [ARM_INDEX["AP192"]]], meta["shift"], out=only)
    np.subtract(answer, meta["shift"], out=removed)
    for prefix in ("", "ONLY_", "REM_"):
        cols = [ARM_INDEX[prefix + arm] for arm in _WITNESS]
        parent_cols = [_PARENT_ARM_INDEX[prefix + arm] for arm in _BASE_AND_LOWER]
        common.require(np.array_equal(x[:, cols], parent_x[:, parent_cols]),
                       f"P20b score mismatch: {prefix or 'answer'}")
    return q, x, meta


def data(phase, ds, previous_stamp):
    """Read the requested signed P20b split and route P20e in the original image order."""
    common.require((phase, ds) in SPLITS, "unknown P20e split")
    import tier_replay as previous

    tag = previous.tag(phase, ds)
    lock = common.load(previous.LOCK)
    common.require(lock["stamp"] == previous_stamp == common.digest(lock["spec"]),
                   "wrong P20b seal")
    q, scores, meta = previous.data(phase, ds, previous_stamp)
    references, ordered = common.cohort(ds, phase)
    folder = common.run_dir(tag)
    receipt = common.load(folder / "accepted.json")
    route = common.load(folder / "routing.json")
    config = common.load(folder / "config.json")
    common.require(receipt["order"] == common.keyset(q) == common.keyset(ordered) == lock["spec"]["keys"][tag]
                   and receipt["run"] == route["run"] == config["run"] == folder.name
                   and receipt["dataset"] == ds and receipt["phase"] == phase and receipt["images"] == len(q)
                   and tuple(route["columns"]) == ALL
                   and config["scope"] == dict(experiment=previous_stamp, seal=common.hashfile(previous.LOCK),
                                               phase=phase, dataset=ds, parents_sha=receipt["parents"])
                   and receipt["sealed"] >= route["sealed"] >= config["created"] >= lock["sealed"],
                   "P20e P20b run lineage")
    maps = previous.prior.prior.prior.maps
    map_lock = common.load(maps.LOCK)
    map_tag = maps.tag(phase, ds)
    common.require(map_lock["stamp"] == common.digest(map_lock["spec"])
                   and common.hashfile(common.run_dir(map_tag) / "accepted.json")
                   == receipt["parents"][map_tag], "P20e gate lineage")
    features = maps.fields(phase, ds, map_lock["stamp"])[:, previous.INDEX]
    return _assemble(q, references, scores, meta, features)


def prior_ap(y, scores, pis):
    """Return AP per prevalence and score column using complete score ties."""
    y, scores, pis = np.asarray(y), np.asarray(scores), np.asarray(pis, dtype=np.float64)
    if scores.ndim == 1:
        scores = scores[:, None]
    common.require(y.ndim == 1 and np.isin(y, (0, 1)).all()
                   and scores.ndim == 2 and scores.shape[0] == len(y)
                   and scores.dtype.kind in "biuf" and np.isfinite(scores).all()
                   and pis.ndim == 1 and np.isfinite(pis).all() and ((0 < pis) & (pis < 1)).all(),
                   "invalid binary labels, scores or prevalence")
    y = y.astype(bool, copy=False)
    pos = int(y.sum())
    neg = len(y) - pos
    result = np.full((len(pis), scores.shape[1]), np.nan)
    if not pos or not neg or not len(pis):
        return result

    ranks = np.arange(len(y))[:, None]
    for start in range(0, scores.shape[1], _AP_COLUMN_BLOCK):
        where = slice(start, start + _AP_COLUMN_BLOCK)
        block = scores[:, where]
        order = np.argsort(block, axis=0, kind="stable")[::-1]
        ordered_scores = np.take_along_axis(block, order, axis=0)
        ordered_positive = y[order]
        cumulative_pos = np.cumsum(ordered_positive, axis=0)
        ends = np.empty(block.shape, dtype=np.bool_)
        ends[:-1] = ordered_scores[:-1] != ordered_scores[1:]
        ends[-1] = True
        last_rank = np.minimum.accumulate(np.where(ends, ranks, len(y))[::-1], axis=0)[::-1]
        tp = np.take_along_axis(cumulative_pos, last_rank, axis=0)
        tpr = tp / pos
        fpr = (last_rank + 1 - tp) / neg
        for j, pi in enumerate(pis):
            # Negative-only prefixes have no contribution. The FPR=0 limit is 1
            # wherever a positive appears, including for the smallest valid pi.
            num = pi * tpr
            den = num + (1.0 - pi) * fpr
            precision = np.divide(num, den, out=np.ones_like(den), where=den != 0)
            result[j, where] = np.sum(precision, axis=0, where=ordered_positive) / pos
    return result
