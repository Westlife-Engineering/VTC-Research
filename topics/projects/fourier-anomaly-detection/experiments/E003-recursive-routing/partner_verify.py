"""U31 offline acceptance. Q09 is a witness, never a source of live decisions."""
from collections import Counter, defaultdict

import numpy as np

from arm_checks import same
from control import get, put, sha
from gate_replay import sha_array
import map_store as maps
from prefix_verify import MERGER, MIDDLE, references
from reduced import config as support_config
from runio import product, rows
import simple_gate as sg
from study import path_for
import two_cell as simulation
from two_cell_verify import anchors, ROUTE
from verify_run import readlines


ARM = "u31_device"
PARENT = "e17_p_no_mean"
SLOT = "8_guarded_two_then_partners"
T, GAP, ERR = 1.255, 1.e-10, 2.**-11


def remaining(upper, checked, stat):
    """The best legal pair for every row except the leader includes the leader.

    Score this star of pairs once. The first pair covers the leader itself
    using the runner-up. Only after forming pairs remove already measured rows.
    """
    assert upper.ndim == 1 and len(upper) >= 2 and np.isfinite(upper).all()
    ranking = np.argsort(-upper, kind="stable")
    leader = upper[ranking[0]]
    others = upper[ranking[1:]]
    mixed = 1.375 * ((others + leader) * .5) + (-.375) * leader
    _, risk = sg.classify(stat, mixed)
    possible = np.zeros(len(upper), dtype=bool)
    possible[ranking[1:]] = risk >= T - GAP
    possible[ranking[0]] = possible[ranking[1]]
    possible[checked] = False
    return np.flatnonzero(possible)


def _distance(s):
    return np.float32(1.) - np.clip(s, -1., 1.).astype(np.float32)


def refine(bounds, cells, reported, pre, post):
    """Update only the requested cells. Check the full suffix at patch resolution."""
    count = len(cells)
    assert count > 0 and reported is not None
    measured = np.asarray(reported, dtype=np.float32)
    assert measured.shape == (3, 4 * count) and np.isfinite(measured).all()
    measured = measured.astype(float).reshape(3, count, 4)
    assert np.max(np.abs(measured)) <= 1 + ERR
    truth = post[:, cells, :]
    error = float(np.max(np.abs(measured - truth)))
    assert error <= ERR
    prefix = pre[:, cells, :]
    exact = _distance(np.maximum(prefix, truth))
    for side, delta in enumerate((ERR, -ERR)):
        dist = _distance(np.maximum(prefix, measured + delta))
        assert (dist <= exact).all() if side == 0 else (exact <= dist).all()
        bounds[side, 1:][:, cells] = dist.max(axis=2)
    return error


def assess(bounds, full, risk, model):
    """Cover the unrounded spatial fields and the decision, even after early exit."""
    assert (bounds[0] <= full).all() and (full <= bounds[1]).all()
    values, z = simulation.energy(bounds, model)
    left, right = map(float, values)
    verdict = simulation.decide(left, right, risk)
    return verdict, left, right, z[1]


def one(row, anchor, trace, slot, ref, sim, model):
    """Independently replay the requested path and compare to the D29a simulation."""
    idx, n, _, signature, _ = ref
    assert n == len(sim) and n in (12, 32) and len(idx) == 8
    assert row["arm"] == row["readout_arm"] == ARM and anchor["arm"] == PARENT
    same(row, anchor, ROUTE)
    assert row["k"] == row["steps"] == 192 and row["tracks"] == {row["action"]: 192}
    assert not row["dual"] and not row["local_used"] and row["x"] is None
    assert row["residual_used"] == (row["branch"] == "L")
    assert row["bank_signature"] == signature and row["prefix_n"] == 8 and row["suffix_n"] == n - 8
    full = maps.expand(sim)
    first = maps.middle_only(sim, idx)
    risk = float(simulation.energy(full[None], model)[0][0])
    assert sha_array(full) == trace["maps_sha"] == anchor["maps_sha"]
    assert risk == trace["risk"] == anchor["signals"]["gate_value"]
    assert trace["branch"] == row["branch"] == ("H" if risk >= T else "L")
    assert row["merger_sha"] == sha_array(full[0]) and row["prefix_maps_sha"] == sha_array(first)

    bounds = np.stack([first, first])
    bounds[0, 1:] = 0
    _, low, high, upper = assess(bounds, full, risk, model)
    assert low == trace["lower"] and high == trace["upper"]
    cut = high < T - GAP
    assert cut == (trace["decisions"][0] == "L")
    signals = dict(upper=high)
    verdict = "L" if cut else "?"
    error = 0.
    pair = extra = np.empty(0, np.int64)
    if not cut:
        pair = np.argsort(-upper, kind="stable")[:2]
        assert row["checked_cells"] == pair.tolist()
        rest = sorted(set(range(n)) - set(idx))
        pre, post = (sim[ids, 576:].max(0).reshape(3, 576, 4) for ids in (idx, rest))
        error = refine(bounds, pair, row["sparse"], pre, post)
        verdict, left, right, upper = assess(bounds, full, risk, model)
        assert low <= left + GAP and right <= high + GAP
        signals.update(lower=left, tighter=right)
        if verdict == "?":
            extra = remaining(upper, pair, model[1]["no_mean"])
            assert row["partner_cells"] == extra.tolist()
            if len(extra):
                error = max(error, refine(bounds, extra, row["partner_sparse"], pre, post))
                verdict, lower2, upper2, _ = assess(bounds, full, risk, model)
                assert left <= lower2 + GAP and upper2 <= right + GAP
                signals.update(second_lower=lower2, second_upper=upper2)
    else:
        assert row["checked_cells"] == [] and row["sparse"] is None
    k, j = len(pair), len(extra)
    if not j:
        assert row["partner_cells"] == [] and row["partner_sparse"] is None
    fallback = verdict == "?"
    if fallback:
        signals["gate_value"] = risk
        scope = "full"
    else:
        assert verdict == row["branch"]
        scope = "prefix" if cut else ("partners" if j else "pair")
    assert row["signals"] == signals and row["signal_scope"] == scope
    assert row["early_exit"] == (not fallback) and row["fallback"] == fallback
    assert row["maps_sha"] == (anchor["maps_sha"] if fallback else None)
    assert row["host_query_bytes"] == row["host_scan_min"] == 0
    assert row["suffix_uploaded"] == (not cut)
    saved = (n - 8) * MIDDLE if cut else 0
    assert row["saved_bytes"] == saved and row["bank_bytes"] == n * (MERGER + MIDDLE) - saved
    pairs = 3 * (8 * 2304 * 2304 + (n - 8) * 2304 * (4 * (k + j) + 2304 * int(fallback)))
    assert row["pair_count"] == pairs

    # D29a used dense Q09 GEMMs. Its query count and terminal verdict are
    # diagnostics only; sparse FP32 rounding may move either guarded decision.
    sim_verdict, sim_k, sim_j = slot
    assert sim_verdict in ("L", "H", "?") and sim_k in (0, 2) and 0 <= sim_j <= 574
    return dict(images=1, high=int(row["branch"] == "H"), prefix_exit=int(cut),
                pair_low=int(scope == "pair" and verdict == "L"),
                pair_high=int(scope == "pair" and verdict == "H"),
                partners_low=int(scope == "partners" and verdict == "L"),
                partners_high=int(scope == "partners" and verdict == "H"),
                round_two=int(j > 0), queries=k + j, fallback=int(fallback),
                full_middle_bytes=n * MIDDLE, actual_upload=row["bank_bytes"], saved=saved,
                pairs=pairs, full_pairs=3 * n * 2304**2, max_error=error,
                sim_decision_diff=int(verdict != sim_verdict), sim_query_diff=int((k, j) != (sim_k, sim_j)),
                sim_k_diff=int(k != sim_k), sim_j_diff=int(j != sim_j), sim_queries=sim_k + sim_j)


def audit(root, f):
    cfg = f["config"]
    assert cfg["arms"] == [ARM] and cfg["extension"] == "partner_router" and cfg["k"] == 192
    assert cfg["support_plan"] == support_config()
    assert not (cfg.get("cache_run") or cfg["write_cache"] or cfg.get("reuse_index"))
    assert (T, GAP, PARENT) == (simulation.T, simulation.GAP, simulation.TARGET)
    data = {r["id"]: r for r in rows(cfg["samples"])}
    archive, expected = anchors(data)
    planned = {}
    for record in readlines(path_for("D29a", "out/diagnostic.jsonl")):
        sid = record["id"]
        if sid in data:
            assert sid not in planned
            planned[sid] = record["slots"][SLOT]
    assert planned.keys() == data.keys()
    ref = references()
    models, stamp = sg.prepare()
    assert stamp == get(path_for("G17", "out/fits.json"))
    totals = defaultdict(Counter)
    peaks = defaultdict(float)
    with maps.Evidence("Q09") as ev:
        for path in sorted(root.glob("attempt-001/*/predictions.jsonl")):
            for row in readlines(path):
                sid = row["id"]
                rec = data[sid]
                key = rec["dataset"], rec["role"], ARM
                name = product(rec)
                assert row["role"] == rec["role"] and ev.index[sid]["visual"] == row["visual_hash"]
                sim = ev.read(rec, full=True)["maxima"]
                item = one(row, expected.pop(sid), archive.pop(sid), planned.pop(sid),
                           ref[name], sim, models[name]["p"])
                peaks[key] = max(peaks[key], item.pop("max_error"))
                totals[key].update(item)
    assert not archive and not expected and not planned
    records = []
    for key, values in sorted(totals.items()):
        exits = ("prefix_exit", "pair_low", "pair_high", "partners_low", "partners_high", "fallback")
        assert sum(values[x] for x in exits) == values["images"]
        dataset, role, arm = key
        records.append(dict(dataset=dataset, role=role, arm=arm, max_error=peaks[key], **values))
    file = root / "arm_checks.json"
    put(file, dict(images=len(data), totals=records))
    return dict(arm_rows=len(data), arm_checks=sha(file))
