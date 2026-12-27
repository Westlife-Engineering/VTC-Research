"""R93 independent prefix oracle, D93 pairing proof and post-selection evidence checks."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations

import numpy as np

from survivor import ARMS, REAL, HALF, PERM, SO


PARENT = "c18_p_j"
OFF = "r46_no_cover"
MERGER, P61 = "merger-only", "P61-160510"
PROMPT = ("visual_hash", "position_hash_full", "ids_hash", "mask_hash", "n", "text_rows", "grid")


def reference(gram, a, residual, p, k=192):
    """Recompute distances from the entire chosen prefix without any native state."""
    d, rd = np.float32(1)-gram, np.float32(1)-residual
    for m in (d, rd):
        np.fill_diagonal(m, np.inf)
    alive = np.ones(len(a), bool)
    scale = np.float32(p)*np.float32(2)
    seq = []
    for _ in range(k):
        ids = np.flatnonzero(alive)
        x = (d[seq] if seq else d).min(0)[ids]
        y = (rd[seq] if seq else rd).min(0)[ids]
        if y.min() != y.max():
            x[np.lexsort((ids, y))] = np.sort(x)
        scores = np.float32(2)*a[ids]+scale*x
        winner = int(ids[scores.argmax()])
        seq.append(winner)
        alive[winner] = False
    return np.asarray(seq, np.int64)


def _signature(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def values(d):
    """Four Q09 fields in fixed order. Full sort provides an independent second peak."""
    assert d.dtype == np.float32 and d.shape == (4, 576) and 0 <= d.min() <= d.max() <= 2
    a = d[0].astype(float)
    top = np.sort(a+d[1]+d[3])
    return np.array([top[-1], top[-2]+top[-1], max(a)])


def pairing(index, links, assignment):
    """Recreate the product/role bijections from public ordering, including fixed points."""
    groups = defaultdict(list)
    for sid, row in index.items():
        if row["role"] != "support":
            assert row["role"] in ("A", "calibration") and sid == row["id"]
            groups[row["key"], row["role"]].append(sid)
    rng = np.random.Generator(np.random.PCG64(42))
    by_id = {}
    lookup = defaultdict(dict)
    for (key, role), group in sorted(groups.items()):
        ids = sorted(group)
        for sid, j in zip(ids, rng.permutation(len(ids)), strict=True):
            link = next(links)
            src = ids[j]
            rec = index[sid]
            visual = rec["visual"]
            assert (link["product"], link["role"], link["id"], link["visual"]) == (key, role, sid, visual)
            assert (link["donor"], link["donor_visual"]) == (src, index[src]["visual"])
            for field in ("numerators", "assigned"):
                triple = link[field]
                assert type(triple) is list and len(triple) == 3
                assert all(type(t) is int and 1 <= t <= rec["n"]+1 for t in triple)
            assert visual not in lookup[key]
            lookup[key][visual] = link["assigned"]
            by_id[sid] = link
        for sid in ids:
            r = by_id[sid]
            assert r["assigned"] == by_id[r["donor"]]["numerators"]
    assert next(links, None) is None and lookup == assignment
    return by_id


def _support(products):
    from control import R, get, sha
    certificate = get(R/"bank/certified.json")["products"]
    out = {}
    for key in products:
        src = R/"bank"/key/"normal.npy"
        assert sha(src) == certificate[key]
        maps = np.load(src, allow_pickle=False)
        assert len(maps) in (12, 32)
        out[key] = np.stack([values(d) for d in maps])
    return out


def verify(group, basis, witness, d, support, link):
    from arm_checks import EVIDENCE, eq_or_fail, same
    from control import digest
    base, off, half = basis[PARENT], basis[OFF], group[HALF]
    assert list(group) == ARMS and base["branch"] in ("L", "H")
    same(base, off, ("maps_sha", "merger_sha", "gram_sha", "branch", "signals"))
    assert base["maps_sha"] == witness["maps"] == _signature(d) == basis[P61]["maps_sha"]
    assert base["merger_sha"] == _signature(d[0]) == basis[MERGER]["maps_sha"]
    assert base["visual_hash"] == witness["visual"] == link["visual"]
    assert digest({k: base[k] for k in PROMPT}) == witness["signature"]
    assert support.shape == (witness["n"], 3)
    if base["branch"] == "L":
        assert half["residual_sha"] == off["residual_sha"]
        same(half, off, EVIDENCE)
    else:
        assert off["residual_sha"] is None
        same(base, off, EVIDENCE)
    v = values(d)
    numerators = [1+sum(float(t) >= v[i] for t in support[:, i]) for i in range(3)]
    assert link["numerators"] == numerators
    matched = {}
    for arm, row in group.items():
        same(row, base, PROMPT)
        assert row["arm"] == row["action"] == arm and row["branch"] == "single"
        assert row["x"] is None and row["steps"] == row["k"] == 192 and row["tracks"] == {arm: 192}
        assert row["references"] == len(support) and row["permuted"] is (arm in PERM)
        assert len(row["order"]) == len(row["selected"]) == 192 and row["selected"] == sorted(set(row["order"]))
        assert 0 <= row["selected"][0] <= row["selected"][-1] < 576
        same(row, base, ("gram_sha", "merger_sha"))
        same(row, half, ("residual_sha", "nn_sha"))
        for field in ("residual_sha", "nn_sha"):
            assert len(bytes.fromhex(row[field])) == 32
        assert row["nearest_sha"] == witness["nearest"]
        assert row["maps_sha"] == (_signature(d[[0, 1, 3]]) if arm in REAL[:2] else base["merger_sha"])
        num, den = 1, 2
        expected = ties = signature = None
        if arm in REAL:
            i = REAL.index(arm)
            expected = v[i]
            ties = int((support[:, i] == expected).sum())
            signature = _signature(support[:, i])
            num, den = numerators[i], len(support)+1
        if arm in PERM:
            num, den = link["assigned"][PERM.index(arm)], len(support)+1
        assert (row["value"], row["support_ties"], row["support_sha"]) == (expected, ties, signature)
        assert (row["p_num"], row["p_den"], row["p"]) == (num, den, num/den)
        assert row["scale"] == float(np.float32(2*num/den))
        same(row, matched.setdefault(row["scale"], row), EVIDENCE)
    for x, y in combinations((*basis.values(), *group.values()), 2):
        eq_or_fail(x, y)


def summary(group, basis, d, link):
    references = {"parent": basis[PARENT], "off": basis[OFF], "half": group[HALF]}
    opposite = dict(zip(REAL+PERM, PERM+REAL, strict=True))
    for arm, row in group.items():
        p, selected = row["p"], set(row["selected"])
        fields = dict(images=1, primary=int(row["readout_arm"] == arm), p=p, p_sq=p*p,
                      p_min=int(row["p_num"] == 1 and arm != HALF), p_one=int(p == 1),
                      ties=row["support_ties"] or 0, selected_a=float(d[0, row["selected"]].sum(dtype=float)),
                      first_a_max=int(d[0, row["order"][0]] == d[0].max()))
        compare = dict(references)
        if arm != HALF:
            twin = group[opposite[arm]]
            fields.update(fixed=int(link["id"] == link["donor"]), same_p=int(p == twin["p"]),
                          delta_p=abs(p-twin["p"]))
            compare["paired"] = twin
        for key, other in compare.items():
            fields["overlap_"+key] = len(selected.intersection(other["selected"]))
            fields["same_"+key] = int(row["selected"] == other["selected"])
            fields["order_"+key] = int(row["order"] == other["order"])
            fields["first_"+key] = int(row["order"][0] == other["order"][0])
        yield arm, fields


def audit(root, frozen):
    from arm_checks import same
    from control import get, put, sha
    from map_store import Evidence, expand
    from online_equivalence import witnesses
    from paired import label
    from runio import product, rows
    from study import path_for, select_paths
    from verify_run import readlines, state_for

    cfg = frozen["config"]
    assert cfg["extension"] == "survivor" and cfg["arms"] == ARMS and cfg["k"] == 192
    assert {"R01", "R19", "R46", "Q09"} <= set(cfg["requires"]) and not cfg["write_cache"]
    data = {x["id"]: x for x in rows(cfg["samples"])}
    n = len(data)
    assert n == {"smoke": 6, "regression": 72, "A": 12221}[cfg["samples"][0]]
    assert cfg["audit"] == (n < 12221) == (not cfg.get("cache_run")) == (not cfg.get("reuse_index"))
    if n == 12221:
        idx = cfg["reuse_index"]
        assert idx["tag"] == "D01x" and "D01x" in frozen["cpu"]
        assert cfg["cache_run"] == idx["source"] == state_for("R01")[0].name
    src = path_for("D93", "out/assignment.json")
    path = path_for("D93", "out/links.jsonl")
    assert src.parent == path.parent
    cpu = src.parent.parent
    assert frozen["cpu"]["D93"] == dict(run_id=cpu.name, receipt=sha(cpu/"receipt.json"))
    for item in (src, path, SO):
        assert frozen["assets"][str(item)] == sha(item)
    anchors = witnesses(frozen, data, {"R01": [MERGER, P61], "R19": [PARENT], "R46": [OFF]})
    support = _support({product(r) for r in data.values()})
    previous = {}
    if cfg["repeat_parent"]:
        assert cfg["repeat_parent"] in cfg["requires"]
        for file in select_paths([cfg["repeat_parent"]]):
            for row in readlines(file):
                key = row["id"], row["arm"]
                assert key not in previous and key[0] in data and key[1] in ARMS
                previous[key] = row
    repeated = len(previous)
    assert repeated == len(ARMS)*{6: 0, 72: 6, 12221: 72}[n]
    totals = defaultdict(Counter)
    low = 0
    with Evidence("Q09") as q:
        assert q.root.name in frozen["parent_run_ids"]
        links = pairing(q.index, readlines(path), get(src))
        assert len(links) == 12221
        for file in sorted(root.glob("attempt-001/*/predictions.jsonl")):
            stream = iter(readlines(file))
            for first in stream:
                sid = first["id"]
                rec, basis = data[sid], anchors.pop(sid)
                group = {}
                for i, arm in enumerate(ARMS):
                    row = first if not i else next(stream)
                    assert (row["id"], row["arm"], row["sha256"]) == (sid, arm, rec["sha256"])
                    assert row["role"] == rec["role"] and (not cfg["audit"] or row["readout_arm"] == arm)
                    if (sid, arm) in previous:
                        old = previous.pop((sid, arm))
                        same(row, old, (row.keys() | old.keys())-{"readout_arm"})
                    group[arm] = row
                d = expand(q.read(rec, full=True)["maxima"])
                verify(group, basis, q.index[sid], d, support[product(rec)], links[sid])
                branch = basis[PARENT]["branch"]
                low += int(branch == "L")
                size = label(rec) if rec["role"] == "A" else "calibration"
                for arm, result in summary(group, basis, d, links[sid]):
                    totals[rec["dataset"], rec["product"], rec["role"], size, branch, arm].update(result)
    assert not anchors and not previous and sum(x["images"] for x in totals.values()) == n*len(ARMS)
    if not cfg["audit"]:
        assert low == 9299
    columns = ("dataset", "product", "role", "size", "parent_branch", "arm")
    out = root/"arm_checks.json"
    put(out, dict(images=n, low=low, high=n-low, repeated=repeated,
                  summary=[dict(zip(columns, key, strict=True), **v) for key, v in sorted(totals.items())]))
    return dict(arm_rows=n*len(ARMS), arm_checks=sha(out), repeated=repeated, low=low,
                independent_oracles=n*len(ARMS) if cfg["audit"] else 0, half_checks=n,
                off_checks=low, q09_checks=n, links_checked=len(links))
