"""E006 extension diagnostics from already accepted predictions and original rows.

``analyze`` consumes both iterables once, aligned with the supplied query and
scores. The optional ``parent_rows`` yields the original E006 predictions, not
E005 shards. It allows independent coverage replay from original A0 and local
Gram edges. No images, calibration files or run directories are opened here.

Tables use the original E006 definitions. `factor_coverage` and
`factor_selection_order` use picks 32, 64, 192. `factor_coverage_by_product`
uses only 192. `factor_coverage_transitions` uses each arm's frozen threshold
and the ST or AP192 threshold on the same image. Zero denominators yield None
for means and rates. In `factor_selector_checks`, `sum_min` is unweighted,
`deduction_at_*` includes lambda, `sum_c*` counts the selected cells, and
`sum_candidates_c*` counts each eligible cell at each step. The rows provide
sums over images as well as per-image means. A rank/raw arm has no replayed
modified per-pick C or actual deduction prefix. `factor_mechanism_audit`
records score bindings and same-entry checks, with full readout checks limited
to entries for which the actual records are supplied.
"""

from __future__ import annotations

import math
import re

import numpy as np

from contract6 import unpack, unpack_edges
from design import ADDED, ALL, AXES, COMBINED, NEW
from mechanism6 import CELLS, RANKS, fraction_tables, order_tables, ratio
from penalty6 import NEIGHBOR
from routes import _a3_raw, _progress, _rank_scale


BUDGET = int(RANKS[-1])
BEFORE = ("ST", "AP192")
COMPRESSED = frozenset(ALL) - {"D", "PatchCore224", "AnomalyDINO672"}
COUNTS = ("d_fallback", "a_fallback", "c_fallback", "small_residual_fallback_cells")
C_SUMS = ("sum_c", "sum_c0", "sum_candidates_c", "sum_candidates_c0")
SAVED_SUMS = ("sum_min", *C_SUMS)
WEIGHTED = ("deduction_at_32", "deduction_at_64", "deduction_at_192")
SUMS = (*SAVED_SUMS, *WEIGHTED)
MAXIMUM = "max_step_candidate_mass_error"
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
F32 = np.float32


def _check(condition, reason, identity=None):
    if not condition:
        raise ValueError(f"{identity}: {reason}" if identity is not None else reason)


def _close(left, right):
    return np.allclose(left, right, atol=1e-8, rtol=1e-12)


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def _identity(sample, row):
    _check(all(row[key] == sample[key] for key in ("id", "source", "split", "category", "group_id")),
           "sample and prediction row do not match", sample["id"])
    _check(row["image"] == sample["sha256"], "prediction image fingerprint differs", sample["id"])


def _unpack_vector(packet, label, sample_id):
    v = unpack(packet)
    _check(v.shape == (CELLS,) and v.dtype == F32 and np.isfinite(v).all(),
           f"{label} must be a finite FP32 map", sample_id)
    return v


def _features(row, sid):
    details = row["features"]
    for fingerprint in ("top1024", "distinct"):
        _check(isinstance(details[fingerprint], str) and HEX64.fullmatch(details[fingerprint]) is not None,
               f"malformed {fingerprint} fingerprint", sid)
    ref = _unpack_vector(details["ref16"], "ref16", sid)
    norm = _unpack_vector(details["residual10"], "residual10", sid)
    _check(np.all((-1 <= ref) & (ref <= 1)) and np.all(norm >= 0), "invalid block-16 or residual scale", sid)
    return ref, norm


def _make_orders(records, arm_names, sid, *, check_selected):
    orders = np.asarray([records[arm]["selection_order"] for arm in arm_names])
    _check(orders.shape == (len(arm_names), BUDGET) and orders.dtype.kind in "iu"
           and np.all((0 <= orders) & (orders < CELLS)), "invalid saved trajectory", sid)
    orders = orders.astype(np.int16, copy=False)
    selected = np.sort(orders, axis=1)
    _check(np.all(np.diff(selected, axis=1) > 0), "repeated selected cell", sid)
    if check_selected:
        _check(np.array_equal(selected, [records[arm]["selected"] for arm in arm_names]),
               "trajectory differs from language-model entry", sid)
    return orders, selected


def _entry_checks(selected, historical, records, hist_scores, row_values, sid, parent_outputs):
    # Count every duplicate beyond the first occurrence, including old-old pairs.
    groups = {}
    readout = {}
    duplicate_scores = duplicate_payloads = 0
    for idx, score in zip(historical, hist_scores, strict=True):
        key = idx.tobytes()
        if key in groups:
            duplicate_scores += 1
            _check(groups[key] == score, "same historical selected set changed score", sid)
        groups[key] = score

    fields = ("position_hash", "yes", "no", "s", "generated_ids")
    if parent_outputs is not None:
        for old in parent_outputs.values():
            key = np.asarray(old["selected"], dtype=np.int16).tobytes()
            payload = tuple(old[name] for name in fields)
            if key in readout:
                duplicate_payloads += 1
                _check(readout[key] == payload, "same parent entry changed the readout", sid)
            readout[key] = payload

    for idx, arm, score in zip(selected, ADDED, row_values, strict=True):
        key = idx.tobytes()
        item = records[arm]
        _check(math.isfinite(item["yes"]) and math.isfinite(item["no"]) and
               item["yes"] - item["no"] == score and HEX64.fullmatch(item["position_hash"]) is not None,
               f"first-answer readout differs for {arm}", sid)
        if key in groups:
            duplicate_scores += 1
            _check(groups[key] == score, f"same selected set changed score for {arm}", sid)
        groups[key] = score
        payload = tuple(item[name] for name in fields)
        if key in readout:
            duplicate_payloads += 1
            _check(readout[key] == payload, f"same selected set changed readout for {arm}", sid)
        readout[key] = payload
    return duplicate_scores, duplicate_payloads


def _base_coverage(rank, order, a0, sim):
    """Replay C0 at winners and integrate candidate C0 over each cell's exposure.

    At most eight events can change a cell's cover. A chosen neighbor at pick j
    first contributes at j+1. Integrating each piecewise-constant interval also
    includes the cell's own selection step as a candidate, as in the selector.
    """
    _check(sim.shape == NEIGHBOR.shape and sim.dtype == F32 and np.isfinite(sim).all()
           and np.all(sim[NEIGHBOR == CELLS] == 0), "invalid directed original Gram edges")
    outbound = np.maximum(F32(0), sim) * a0[:, None]
    outbound = np.pad(outbound, ((0, 1), (0, 0)))
    # Reverse the offset from target-to-source so the value uses source-to-target.
    incoming = outbound[NEIGHBOR, np.arange(7, -1, -1)]
    horizon = np.minimum(rank, BUDGET) + 1
    padded = np.pad(rank, ((0, 0), (0, 1)), constant_values=BUDGET + 1)
    arrive = np.minimum(padded[:, NEIGHBOR] + 1, horizon[:, :, None])
    contributions = np.broadcast_to(incoming, arrive.shape)
    eligible_cover = np.where(arrive < horizon[:, :, None], contributions, F32(0)).max(axis=2)
    winner_cover = np.take_along_axis(eligible_cover, order, axis=1)
    order_at_cell = np.argsort(arrive, axis=2, kind="stable")
    arrived = np.take_along_axis(arrive, order_at_cell, axis=2)
    coverage = np.maximum.accumulate(np.take_along_axis(contributions, order_at_cell, axis=2), axis=2)
    duration = np.diff(arrived, axis=2, append=horizon[:, :, None])
    total_candidates = (coverage.astype(np.float64) * duration).sum(axis=(1, 2))
    return winner_cover, total_candidates


def _anomaly_maps(parent, features, used, sid):
    a0 = _unpack_vector(parent["signals"]["a0"], "original a0", sid)
    _check(np.all((0 <= a0) & (a0 <= 2)), "invalid original anomaly scale", sid)
    maps = {"base": (a0, 0)}
    sorted_a0 = np.sort(a0, kind="stable")
    ref, norm = features
    mid = _unpack_vector(parent["signals"]["a2_block16"], "original block 16", sid) if used & {"mid", "ap", "fusion"} else None
    raw = {
        "mid": mid,
        "ap": mid * (F32(0.5) + F32(0.5) * ref) if mid is not None else None,
        "fusion": _a3_raw(a0, mid, 0.75) if "fusion" in used else None,
        "late": _unpack_vector(parent["signals"]["a2_block24"], "original block 24", sid) if "late" in used else None,
        "norm": norm,
    }
    if raw["ap"] is not None and "ap192" in parent["signals"]:
        old_ap = _unpack_vector(parent["signals"]["ap192"], "original AP192", sid)
        _check(np.array_equal(old_ap, raw["ap"]), "reference16 does not reproduce original AP192", sid)
    maps.update({name: _rank_scale(raw[name], sorted_a0, a0) for name in used - {"base"}})
    return a0, maps


def _beta(mode, strength):
    if mode == "off":
        return np.zeros(BUDGET, dtype=F32)
    if mode == "fixed":
        return np.full(BUDGET, strength, dtype=F32)
    return _progress("linear_max", strength, BUDGET)


def _deductions(a, beta, cover):
    deductions = np.minimum(a, beta * cover)
    return np.array([deductions[:k].sum(dtype=np.float64) for k in RANKS])


def _diagnostic(row, orders, rank, features, parent):
    sid = row["id"]
    raw = row["diagnostics"]
    result = {field: np.full(len(ADDED), np.nan) for field in (*COUNTS, *SUMS, MAXIMUM)}
    replay_indices = [j for j, arm in enumerate(ADDED) if arm in NEW or AXES[arm][0] == "L"]
    replay = {}
    if parent is not None:
        a0, maps = _anomaly_maps(parent, features, {item["a"] for item in NEW.values()}, sid)
        edges = unpack_edges(parent["neighbor_cosines"])
        winner_cover, candidate_mass = _base_coverage(rank[replay_indices], orders[replay_indices], a0, edges)
        replay = dict(zip(replay_indices, zip(winner_cover, candidate_mass, strict=True), strict=True))

    for j, arm in enumerate(ADDED):
        fields = raw[arm]
        if arm in AXES:
            simple_counts = (
                fields["rank_scale_fallback_steps"], fields["rank_scale_fallback"], 0,
                fields["small_residual_fallback_cells"],
            )
            for key, value in zip(COUNTS, simple_counts, strict=True):
                result[key][j] = value
            family, value = AXES[arm]
            if family != "L":
                for key in ("sum_min", *WEIGHTED):
                    result[key][j] = 0.0
            elif parent is not None:
                cover, total = replay[j]
                sums = _deductions(a0[orders[j]], _beta("linear", value), cover)
                result["sum_min"][j] = sums[-1]
                for key in ("sum_c", "sum_c0"):
                    result[key][j] = cover.sum(dtype=np.float64)
                for key in ("sum_candidates_c", "sum_candidates_c0"):
                    result[key][j] = total
                for key, score in zip(WEIGHTED, 4.0 * sums, strict=True):
                    result[key][j] = score
        else:
            spec = NEW[arm]
            for key in (*COUNTS, *SAVED_SUMS, MAXIMUM):
                result[key][j] = fields[key]
            result["deduction_at_192"][j] = spec["lam"] * fields["sum_min"]
            if spec["b"] == "off":
                _check(fields["sum_min"] == 0, f"disabled beta deducted mass for {arm}", sid)
                for key in WEIGHTED:
                    result[key][j] = 0.0
            if spec["c"] == "rank":
                _check(_close(fields["sum_candidates_c"], fields["sum_candidates_c0"])
                       and fields[MAXIMUM] <= 1e-9, f"rank coverage mass differs for {arm}", sid)
            if spec["c"] == "base":
                _check(fields["sum_c"] == fields["sum_c0"] and
                       fields["sum_candidates_c"] == fields["sum_candidates_c0"],
                       f"base coverage differs from original for {arm}", sid)
            if parent is not None:
                cover, total = replay[j]
                _check(_close(fields["sum_c0"], cover.sum(dtype=np.float64)) and
                       _close(fields["sum_candidates_c0"], total), f"original coverage differs for {arm}", sid)
                adjusted, fallback = maps[spec["a"]]
                _check(fields["a_fallback"] == fallback, f"anomaly rank fallback differs for {arm}", sid)
                if spec["c"] == "base":
                    sums = _deductions(adjusted[orders[j]], _beta(spec["b"], spec["strength"]), cover)
                    _check(_close(fields["sum_min"], sums[-1]), f"actual base deductions differ for {arm}", sid)
                    for key, score in zip(WEIGHTED, spec["lam"] * sums, strict=True):
                        result[key][j] = score
        for key, limit in zip(COUNTS, (BUDGET, 1, BUDGET, CELLS), strict=True):
            value = result[key][j]
            _check(np.isfinite(value) and 0 <= value <= limit and value == int(value),
                   f"invalid {key} for {arm}", sid)
        if arm in NEW:
            _check(all(math.isfinite(fields[key]) and fields[key] >= 0 for key in (*SAVED_SUMS, MAXIMUM)),
                   f"non-finite or negative diagnostic for {arm}", sid)
            _check(fields["sum_c"] <= fields["sum_candidates_c"] + 1e-8 and
                   fields["sum_c0"] <= fields["sum_candidates_c0"] + 1e-8,
                   f"chosen coverage exceeds candidate coverage for {arm}", sid)
    return result


class _Study:
    def __init__(self, ds, query, scores, cuts, historical_arms):
        self.ds = ds
        self.query = query
        self.scores = scores
        self.history_names = tuple(historical_arms)
        self.history_columns = [COMBINED.index(arm) for arm in historical_arms]
        self.references = [self.history_names.index(arm) for arm in BEFORE]
        self.arms = (*BEFORE, *ADDED)
        self.products = np.array([s["category"] for s in query])
        pos = np.array([bool(s["gold"]) for s in query])
        micro = np.array([bool(s.get("micro", False)) for s in query])
        _check(not np.any(micro & ~pos), "micro subset contains a normal image")
        self.masks = {"all": np.ones(len(query), dtype=bool), "positive": pos, "micro": micro}
        thresholds = np.array([[cuts[s["category"]][a] for a in self.arms] for s in query])
        _check(np.isfinite(thresholds).all(), "missing or non-finite cutoff")
        self.alarm = scores[:, [COMBINED.index(arm) for arm in self.arms]] > thresholds
        shape = (len(query), len(self.arms), len(RANKS))
        self.area = np.full(shape, np.nan)
        self.hit = np.zeros(shape, dtype=bool)
        self.full = np.zeros(shape, dtype=bool)
        self.overlap = np.empty(shape, dtype=np.int16)
        self.jaccard = np.empty(shape, dtype=np.float64)
        self.first = np.empty(shape[:2], dtype=np.int16)
        self.diagnostics = {field: np.empty((len(query), len(ADDED))) for field in (*COUNTS, *SUMS, MAXIMUM)}
        self.audits = dict(bound_new_scores=0, bound_parent_scores=0, same_set_score_comparisons=0,
                           same_set_full_readout_comparisons=0, decoded_feature_maps=0,
                           parent_rows_replayed=0, original_coverage_checks=0, replayed_deduction_checks=0)

    def add(self, i, s, row, historical, parent):
        sid = s["id"]
        _identity(s, row)
        phase = row["phase"]
        _check(s["source"] == self.ds and (phase == s["split"] or (phase, s["split"]) == ("smoke", "dev")),
               "wrong prediction stage", sid)
        new = row["outputs"]
        _check(set(new) == set(row["diagnostics"]) == set(ADDED), "incomplete extension row", sid)
        row_values = np.asarray([new[a]["s"] for a in ADDED], dtype=np.float64)
        _check(np.array_equal(row_values, self.scores[i, len(ALL):]), "score matrix differs from extension row", sid)
        orders, selected = _make_orders(new, ADDED, sid, check_selected=True)
        _check(np.all((0 <= historical) & (historical < CELLS)), "invalid historical cell", sid)
        historical = np.asarray(historical, dtype=np.int16)
        historical_selected = np.sort(historical, axis=1)
        _check(np.all(np.diff(historical_selected, axis=1) > 0), "repeated historical cell", sid)
        parents = None
        if parent is not None:
            _identity(s, parent)
            _check(row["parent_run"] == parent["run"] and row["phase"] == parent["phase"]
                   and all(row[key] == parent[key] for key in ("mapping", "bank", "library")),
                   "original row provenance differs", sid)
            parents = parent["outputs"]
            expected = [arm for arm in self.history_names if arm in parents]
            porder, _ = _make_orders(parents, expected, sid, check_selected=True)
            hindex = [self.history_names.index(arm) for arm in expected]
            _check(np.array_equal(historical[hindex], porder), "historical order cache differs from parent row", sid)
            _check(np.array_equal(self.scores[i, [COMBINED.index(a) for a in expected]],
                                  [parents[a]["s"] for a in expected]), "parent row differs from score matrix", sid)
            self.audits["bound_parent_scores"] += len(expected)
            self.audits["parent_rows_replayed"] += 1
            self.audits["original_coverage_checks"] += len(NEW)
            self.audits["replayed_deduction_checks"] += sum(spec["c"] == "base" for spec in NEW.values())
        duplicates, payloads = _entry_checks(
            selected, historical_selected, new, self.scores[i, self.history_columns], row_values, sid, parents,
        )
        self.audits["bound_new_scores"] += len(ADDED)
        self.audits["same_set_score_comparisons"] += duplicates
        self.audits["same_set_full_readout_comparisons"] += payloads
        features = _features(row, sid)
        self.audits["decoded_feature_maps"] += len(features)
        all_orders = np.concatenate((historical[self.references], orders), axis=0)
        rank, self.first[i], self.overlap[i], self.jaccard[i] = order_tables(all_orders, ref=0)
        if self.masks["positive"][i]:
            ids, mass = s["target"]
            _check(np.isfinite(mass).all(), "non-finite defect area", sid)
            self.area[i], self.hit[i], self.full[i] = fraction_tables(rank, ids, mass)
        values = _diagnostic(row, orders, rank[len(BEFORE):], features, parent)
        for field, vals in values.items():
            self.diagnostics[field][i] = vals

    def prefix_tables(self, by_product):
        coverage, order = [], []
        groups = ("positive", "micro") if by_product else ("all", "positive", "micro")
        products = np.unique(self.products) if by_product else (None,)
        for product in products:
            for subset in groups:
                indices = self.masks[subset]
                if product is not None:
                    indices = indices & (self.products == product)
                n = int(indices.sum())
                for j, arm in enumerate(self.arms[len(BEFORE):], start=len(BEFORE)):
                    key = dict(dataset=self.ds, arm=arm, subset=subset, n=n)
                    if product is not None:
                        key["category"] = str(product)
                    first = self.first[indices, j]
                    alarm = self.alarm[indices, j]
                    for l, prefix in enumerate(RANKS):
                        actual = int(prefix) == BUDGET
                        if by_product and not actual:
                            continue
                        entry = dict(key, prefix=int(prefix))
                        if not by_product:
                            past = RANKS[l - 1] if l else 0
                            overlap = self.overlap[indices, j, l]
                            order.append(dict(
                                entry, reference="ST", intersection_mean=_mean(overlap),
                                jaccard=_mean(self.jaccard[indices, j, l]), sets_differ=int((overlap != prefix).sum()),
                                first_in_block=int(((past < first) & (first <= prefix)).sum()),
                                prefix_order_different=int((first <= prefix).sum()),
                                identical_order_192=int((first == BUDGET + 1).sum()),
                                first_step_mean_if_changed_192=_mean(first[first <= BUDGET]),
                            ))
                        if subset == "all":
                            continue
                        hit, full = self.hit[indices, j, l], self.full[indices, j, l]
                        overlap_metrics = dict(area=_mean(self.area[indices, j, l]),
                                               any_hit=int(hit.sum()), all_cells=int(full.sum()))
                        if by_product:
                            coverage.append(dict(entry, **overlap_metrics, tp=int(alarm.sum()),
                                                 full_but_missed=int((full & ~alarm).sum())))
                        else:
                            coverage.append(dict(
                                entry, **overlap_metrics, tp=int(alarm.sum()) if actual else None,
                                misses=int((~alarm).sum()) if actual else None,
                                full_but_missed=int((full & ~alarm).sum()) if actual else None,
                                hit_but_missed=int((hit & ~alarm).sum()) if actual else None,
                                no_hit_but_detected=int((~hit & alarm).sum()) if actual else None,
                                recall_when_full=ratio((full & alarm).sum(), full.sum()) if actual else None,
                                recall_when_incomplete=ratio((~full & alarm).sum(), (~full).sum()) if actual else None,
                            ))
        return coverage, order

    def transitions(self):
        result = []
        for subset in ("positive", "micro"):
            keep = self.masks[subset]
            n = int(keep.sum())
            alarm, area, full = self.alarm[keep], self.area[keep, :, -1], self.full[keep, :, -1]
            for r, ref in enumerate(BEFORE):
                for j, arm in enumerate(ADDED, start=len(BEFORE)):
                    now, before = alarm[:, j], alarm[:, r]
                    gain, lose = full[:, j] & ~full[:, r], ~full[:, j] & full[:, r]
                    both = full[:, j] & full[:, r]
                    rescued, lost = now & ~before, ~now & before
                    inc = area[:, j] - area[:, r]
                    up, down = inc > 1e-10, inc < -1e-10
                    result.append(dict(
                        dataset=self.ds, left=arm, right=ref, subset=subset, n=n,
                        area_increase=int(up.sum()), area_decrease=int(down.sum()), mean_delta=_mean(inc),
                        gain_full=int(gain.sum()), lose_full=int(lose.sum()),
                        rescued=int(rescued.sum()), lost=int(lost.sum()),
                        rescued_area_increase=int((rescued & up).sum()), rescued_area_decrease=int((rescued & down).sum()),
                        lost_area_increase=int((lost & up).sum()), lost_area_decrease=int((lost & down).sum()),
                        rescued_gain_full=int((rescued & gain).sum()), lost_lose_full=int((lost & lose).sum()),
                        rescued_mean_area_delta=_mean(inc[rescued]), lost_mean_area_delta=_mean(inc[lost]),
                        rescued_arm_area=_mean(area[rescued, j]), rescued_ref_area=_mean(area[rescued, r]),
                        lost_arm_area=_mean(area[lost, j]), lost_ref_area=_mean(area[lost, r]),
                        both_full=int(both.sum()), both_full_rescued=int((both & rescued).sum()),
                        both_full_lost=int((both & lost).sum()), both_full_missed=int((both & ~now & ~before).sum()),
                        identical_set=int((self.overlap[keep, j, -1] == BUDGET).sum()) if ref == "ST" else None,
                    ))
        return result

    def selector_checks(self):
        result = []
        with_parent = bool(self.audits["parent_rows_replayed"])
        for subset, keep in self.masks.items():
            n = int(keep.sum())
            for j, arm in enumerate(ADDED):
                if arm in NEW:
                    source = "recorded_and_replayed" if with_parent and NEW[arm]["c"] == "base" else "recorded"
                elif AXES[arm][0] == "L":
                    source = "replayed" if with_parent else "unrecorded"
                else:
                    source = "structural_zero"
                row = dict(dataset=self.ds, arm=arm, subset=subset, n=n, deduction_source=source)
                for field in COUNTS:
                    count = int(self.diagnostics[field][keep, j].sum())
                    row[field] = count
                    row[field + "_per_image"] = ratio(count, n)
                for field in SUMS:
                    values = self.diagnostics[field][keep, j]
                    provided = len(values) and np.isfinite(values).all()
                    row[field] = float(values.sum()) if provided else None
                    row[field + "_per_image"] = _mean(values) if provided else None
                mass_error = self.diagnostics[MAXIMUM][keep, j]
                row[MAXIMUM] = float(mass_error.max()) if len(mass_error) and np.isfinite(mass_error).all() else None
                result.append(row)
        return result

    def tables(self):
        coverage, order = self.prefix_tables(by_product=False)
        products, _ = self.prefix_tables(by_product=True)
        return {
            "factor_coverage": coverage,
            "factor_selection_order": order,
            "factor_coverage_by_product": products,
            "factor_coverage_transitions": self.transitions(),
            "factor_selector_checks": self.selector_checks(),
            "factor_mechanism_audit": [dict(dataset=self.ds, images=len(self.query), **self.audits)],
        }


def analyze(ds, query, scores, cuts, rows, historical_orders, historical_arms, *, parent_rows=None):
    """Summarize every extension arm. Both row inputs must follow query order."""
    query = tuple(query)
    n = len(query)
    _check(n > 0 and len({s["id"] for s in query}) == n, "empty or duplicate query cohort")
    scores = np.asarray(scores)
    _check(scores.shape == (n, len(COMBINED)) and scores.dtype.kind == "f" and np.isfinite(scores).all(),
           "scores must contain all 219 finite columns in design.COMBINED order")
    historical_arms = tuple(historical_arms)
    _check(len(historical_arms) == len(COMPRESSED) and set(historical_arms) == COMPRESSED,
           "historical_arms must identify all 61 original 192-cell arms")
    historical_orders = np.asarray(historical_orders)
    _check(historical_orders.shape == (n, len(historical_arms), BUDGET) and historical_orders.dtype.kind in "iu",
           "historical_orders must hold the 61 original trajectories per query")
    study = _Study(ds, query, scores, cuts, historical_arms)
    if parent_rows is None:
        aligned = ((s, row, None) for s, row in zip(query, rows, strict=True))
    else:
        aligned = zip(query, rows, parent_rows, strict=True)
    for i, (sample, row, parent) in enumerate(aligned):
        _check(parent is not None or parent_rows is None, "missing supplied parent row", sample["id"])
        study.add(i, sample, row, historical_orders[i], parent)
    return study.tables()
