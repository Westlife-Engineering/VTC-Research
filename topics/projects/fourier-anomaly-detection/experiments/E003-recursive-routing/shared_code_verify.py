"""Independent CPU receipt and crossed-gate audit for R80. No language-model replay here."""
import base64
from collections import Counter, defaultdict

import numpy as np

from arm_checks import EVIDENCE, VISUAL, same, eq_or_fail
from code_verify import metadata
from control import R, digest, get, put, sha
from direction_verify import COMMON
from frontend import P61, MERGER
from online_equivalence import witnesses
from paired import label
from runio import rows, product
from shared_codes import (ACTION, ALL, ANCHOR, ARMS, A_ONLY, BOTH, CHECK, CHECK_RAW8,
                          GATE, PARENT, RULE, fit, lc, logical, lp, parameters, sig, swap)
from study import path_for, select_paths
from verify_run import readlines


LOW, HIGH = lp.LOW, lc.JOINT
SOURCES = {"R01": [LOW, MERGER, P61], "R12": [HIGH], "R19": [PARENT], "R79": [ANCHOR]}
GEOMETRY = ("nn_sha", "residual_sha", "fallback")
CACHE_BYTES = 576*(5*4+10*8)


def decode(text, shape):
    x = np.frombuffer(base64.b64decode(text, validate=True), dtype=np.float32).reshape(shape)
    assert 0 <= x.min() <= x.max() <= 2
    return x


def fingerprint(h):
    assert len(h) == 64 and bytes.fromhex(h).hex() == h


def cold_start(name, event, code):
    base = R/"bank"/name
    receipt = get(base/"verified.json")
    ids = [ref["id"] for ref in receipt["refs"]]
    n = len(ids)
    assert n == (12 if name == "MVTec/toothbrush" else 32)
    normal_sha = sha(base/"normal.npy")
    assert normal_sha == get(R/"bank/certified.json")["products"][name]
    assert sha(base/"loo_pairs.npy") == receipt["files"]["loo_pairs.npy"]["sha"]
    normal = np.load(base/"normal.npy", allow_pickle=False)
    pair = np.load(base/"loo_pairs.npy", allow_pickle=False)
    assert pair.shape == (n, n, 576) and pair.dtype == np.float32
    assert sig(pair.min(1)) == receipt["loo_hash"] == sig(normal[:, 0])
    loo8 = decode(event["loo8"], (n, 576))
    changed = swap(normal, loo8)
    fits = fit(normal), fit(changed)
    proof = event["proof"]
    fingerprint(proof["pair8_sha"])
    assert proof == dict(n=n, ids=digest(ids), stamp=sha(base/"verified.json"),
                         raw_sha=code["raw_sha"], packed_sha=code["packed_sha"],
                         decoded_sha=code["decoded_sha"], pair0_sha=sig(pair),
                         pair8_sha=proof["pair8_sha"], loo0_sha=sig(normal[:, 0]),
                         loo8_sha=sig(loo8), middle_sha=sig(normal[:, 1:]), normal_sha=normal_sha,
                         normal8_sha=sig(changed), fit0=parameters(fits[0]), fit8=parameters(fits[1]))
    costs = {k: v for k, v in event.items() if k not in ("proof", "loo8")}
    assert costs == dict(bf16_upload=code["raw_bytes"], code_upload=code["bytes"],
                         decoded_audit_download=code["decoded_bytes"], pair_download=2*pair.nbytes,
                         unit_bytes=2*code["decoded_bytes"])
    return fits, digest(proof), costs


def classify(d, fitted):
    """Independent FP64 C18 no-mean calculation, using the original order of operations."""
    m, s = fitted["layers"]
    z = ((d.astype(np.float64)[None] - m)/s).mean(1)
    v = np.sort(z, axis=1)[0, -2:]
    center, scale = fitted["mad"]
    risk = float(((1.375*v.mean() - 0.375*v[-1] - center[0])/scale[0])/1.4826)
    assert np.isfinite(risk)
    return ("H", HIGH, dict(gate_value=risk)) if risk >= 1.255 else ("L", LOW, dict(gate_value=risk))


def check(group, basis, fits, support_sha, code):
    assert list(group) in (ALL, ARMS)
    assert all(r["arm"] == a for table in (group, basis) for a, r in table.items())
    first = next(iter(group.values()))
    assert sum("shared" in row for row in group.values()) == 1
    data = decode(first["shared"]["query_fields"], (5, 576))
    before = data[:4]
    maps = before, swap(before, data[4])
    ah = sig(before[0]), sig(data[4])
    mh = sig(before), sig(maps[1])
    routes = {(q, f): classify(maps[q], fits[f]) for q in range(2) for f in range(2)}
    ref, anchor = basis[PARENT], basis[ANCHOR]
    assert ref["steps"] == ref["k"] == 192 and ref["gate_arm"] == lc.NO_MEAN
    assert (ref["branch"], ref["action"], ref["signals"]) == routes[0, 0]
    assert ref["maps_sha"] == mh[0] == basis[P61]["maps_sha"]
    assert ref["merger_sha"] == ah[0] == basis[MERGER]["maps_sha"] == basis[HIGH]["maps_sha"]
    assert ref["gram_sha"] == basis[HIGH]["gram_sha"]
    same(ref, anchor, (*VISUAL, *COMMON))
    same(ref, basis[ref["action"]], EVIDENCE)
    assert anchor["original_sha"] == sig(np.asarray(ref["order"], dtype=np.int64))
    if ref["branch"] == "H":
        same(ref, anchor, EVIDENCE)
    else:
        assert anchor["index_mode"] == anchor["center_mode"] == "raw8"
        for field in ("raw_sha", "packed_sha", "decoded_sha"):
            assert anchor[field] == code[field]
    n = code["rows"]//576
    directions = {}
    for a, row in group.items():
        for other in (*basis.values(), *group.values()):
            eq_or_fail(row, other)
        g, anomaly, center = RULE[a]
        branch, action, signals = routes[g, g]
        low = branch == "L"
        assert (row["branch"], row["action"], row["signals"]) == (branch, action, signals)
        assert row["gate_arm"] == lc.NO_MEAN and row["support_sha"] == support_sha
        assert row["gram_sha"] == ref["gram_sha"] and row["middle_sha"] == sig(before[1:])
        assert (row["a0_sha"], row["a8_sha"]) == ah
        assert (row["gate_code"], row["action_code"], row["center_code"]) == (
            g, anomaly, center if low else None)
        assert row["maps_sha"] == mh[g] and row["gate_merger_sha"] == ah[g]
        assert row["merger_sha"] == ah[anomaly] and row["steps"] == 192 and row["x"] is None
        assert row["tracks"] == {action: 192} and row["residual_used"] is low
        assert not row["dual"] and not row["local_used"]
        assert all(row[k] == v for k, v in logical(n, a, branch).items())
        if low:
            fingerprint(row["nn_sha"])
            fingerprint(row["residual_sha"])
            assert type(row["fallback"]) is int and 0 <= row["fallback"] <= 576
            same(row, directions.setdefault(center, row), GEOMETRY)
            if ref["branch"] == "L":
                if center:
                    same(row, anchor, GEOMETRY)
                else:
                    assert tuple(row[k] for k in GEOMETRY) == (
                        anchor["full_nn"], anchor["full_residual_sha"], anchor["full_fallback"])
        else:
            assert not any(k in row for k in GEOMETRY)
        if not anomaly and (not low or not center):
            same(row, basis[action], EVIDENCE)
        if ah[anomaly] == ah[0] and low and center and ref["branch"] == "L":
            same(row, anchor, EVIDENCE)
        for other in group.values():
            if (other["branch"] == branch and other["merger_sha"] == row["merger_sha"] and
                    other.get("residual_sha") == row.get("residual_sha")):
                same(row, other, EVIDENCE)
    if CHECK in group:
        same(group[CHECK], ref, EVIDENCE)
        same(group[CHECK_RAW8], anchor, EVIDENCE)
    same(group[GATE], basis[group[GATE]["action"]], EVIDENCE)
    if ref["branch"] == "H":
        same(group[ACTION], group[A_ONLY], EVIDENCE)
    if group[GATE]["branch"] == ref["branch"]:
        same(group[GATE], ref, EVIDENCE)
        same(group[BOTH], group[ACTION], EVIDENCE)
    delta = data[4].astype(np.float64)-before[0]
    return dict(images=1, old_low=int(ref["branch"] == "L"), cells=576,
                changed=int(np.count_nonzero(delta)), delta=float(delta.sum()),
                abs_delta=float(np.abs(delta).sum()),
                **{f"high_{q}{f}": int(route[0] == "H") for (q, f), route in routes.items()},
                **{f"flip_{q}{f}": int(route[0] != ref["branch"]) for (q, f), route in routes.items()})


def comparisons(row, basis, common):
    old, anchor = basis[PARENT], basis[ANCHOR]
    selected = set(row["selected"])
    return dict(common, low=int(row["branch"] == "L"),
                low_to_high=int(old["branch"] == "L" and row["branch"] == "H"),
                high_to_low=int(old["branch"] == "H" and row["branch"] == "L"),
                parent_shared=len(selected.intersection(old["selected"])),
                parent_set_changed=int(row["selected"] != old["selected"]),
                parent_order_changed=int(row["order"] != old["order"]),
                parent_score_changed=int(row["score"] != old["score"]),
                anchor_shared=len(selected.intersection(anchor["selected"])),
                anchor_set_changed=int(row["selected"] != anchor["selected"]),
                anchor_score_changed=int(row["score"] != anchor["score"]),
                logical_bf16=row["logical_bf16"], logical_raw8=row["logical_raw8"],
                logical_middle=row["logical_middle"], logical_bytes=row["logical_bytes"])


def audit(root, frozen):
    cfg = frozen["config"]
    arms, batch = cfg["arms"], cfg["samples"][0]
    assert cfg["extension"] == "shared_codes" and cfg["k"] == 192 and not cfg["write_cache"]
    assert arms == (ALL if cfg["audit"] else ARMS)
    assert cfg["audit"] == (batch != "A") == (not cfg.get("cache_run")) == (not cfg.get("reuse_index"))
    assert set(SOURCES) <= set(cfg["requires"])
    if not cfg["audit"]:
        idx = cfg["reuse_index"]
        assert idx["tag"] == "D01x" and "D01x" in frozen["cpu"]
        assert cfg["cache_run"] == idx["source"] and idx["source"] in frozen["parent_run_ids"]
    path = path_for("D79", "out/orders.json")
    assert frozen["assets"][str(path)] == sha(path) and frozen["cpu"]["D79"]["run_id"] == path.parent.parent.name
    data = {row["id"]: row for row in rows(cfg["samples"])}
    n = len(data)
    assert n == {"smoke": 6, "regression": 72, "A": 12221}[batch]
    methods = metadata({product(row) for row in data.values()}, path)
    sources = witnesses(frozen, data, SOURCES)
    earlier = {}
    if cfg["repeat_parent"]:
        assert cfg["repeat_parent"] in cfg["requires"]
        for file in select_paths([cfg["repeat_parent"]]):
            for row in readlines(file):
                if row["arm"] in arms:
                    key = row["id"], row["arm"]
                    assert key not in earlier and key[0] in data
                    earlier[key] = row
    repeated = len(earlier)
    assert repeated == len(arms)*{6: 0, 72: 6, 12221: 72}[n]
    products, strata, summary = (defaultdict(Counter) for _ in range(3))
    proofs, loads, cost, gates = {}, [], Counter(), Counter()
    for file in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream = iter(readlines(file))
        loaded = {}
        for first in stream:
            sid = first["id"]
            item, basis = data[sid], sources.pop(sid)
            name = product(item)
            group = {}
            for i, a in enumerate(arms):
                row = first if not i else next(stream)
                assert (row["id"], row["arm"], row["sha256"]) == (sid, a, item["sha256"])
                assert row["role"] == item["role"] and (not cfg["audit"] or row["readout_arm"] == a)
                if (sid, a) in earlier:
                    old = earlier.pop((sid, a))
                    same(row, old, (set(row) | set(old))-{"readout_arm", "shared"})
                group[a] = row
            shared = first["shared"]
            code = methods[name]["raw8"]
            event = shared["cold"]
            if name not in loaded:
                assert event is not None
                fits, support_sha, costs = cold_start(name, event, code)
                assert proofs.setdefault(name, event["proof"]) == event["proof"]
                loaded[name] = (fits, support_sha)
                loads.append(dict(shard=file.parent.name, product=name, support_sha=support_sha, **costs))
                cost.update({k: v for k, v in costs.items() if k != "unit_bytes"})
            else:
                assert event is None
            extra = logical(proofs[name]["n"], CHECK, "L")
            assert shared["map_upload"] == (extra["logical_bytes"] if cfg["audit"] else 0)
            assert shared["cached_field_upload"] == (0 if cfg["audit"] else CACHE_BYTES)
            stats = check(group, basis, *loaded[name], code)
            active = int(stats["old_low"] or not stats["high_11"])
            transfers = {k: v for k, v in shared.items() if k not in ("cold", "query_fields")}
            assert transfers == dict(map_upload=shared["map_upload"],
                                     cached_field_upload=shared["cached_field_upload"],
                                     maps_download=5*576*4, gram_download=576**2*4,
                                     residual_download=active*2*576**2*4,
                                     nn_audit_download=active*2*576*10*8,
                                     residual_audit_download=active*int(cfg["audit"])*576**2*4)
            cost.update(transfers)
            gates.update(stats)
            ds, prod, role = item["dataset"], item["product"], item["role"]
            size = label(item) if role == "A" else "calibration"
            for a in ARMS:
                c = comparisons(group[a], basis, stats)
                products[ds, prod, role, a].update(c)
                strata[ds, prod, role, size, a].update(c)
                summary[ds, role, size, a].update(c)
    assert not earlier and not sources and set(proofs) == set(methods)
    assert gates["images"] == n and sum(c["images"] for c in summary.values()) == len(ARMS)*n
    references = sum(pr["n"] for pr in proofs.values())
    if not cfg["audit"]:
        assert gates["old_low"] == 9299 and len(proofs) == 27 and references == 844
    out = root/"arm_checks.json"
    put(out, dict(images=n, repeated=repeated, references=references, fits=proofs, loads=loads,
                  transfers=dict(cost), gates=dict(gates),
                  summary=[dict(dataset=d, role=r, size=s, arm=a, **c)
                           for (d, r, s, a), c in sorted(summary.items())],
                  products=[dict(dataset=d, product=p, role=r, arm=a, **c)
                            for (d, p, r, a), c in sorted(products.items())],
                  strata=[dict(dataset=d, product=p, role=r, size=s, arm=a, **c)
                          for (d, p, r, s, a), c in sorted(strata.items())]))
    return dict(arm_rows=n*len(arms), arm_checks=sha(out), repeated=repeated, low=gates["old_low"],
                parent_controls=n, identity_controls=n if cfg["audit"] else 0,
                raw8_controls=n if cfg["audit"] else 0, products_checked=len(proofs),
                code_loads=len(loads), references_checked=references, gate_flips=gates["flip_11"])
