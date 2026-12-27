"""Offline-only physical path guards for R39/R40/R52/R69/R88/U31."""
from collections import Counter
import math
from pathlib import Path
import sys

from timing_paths import MERGER, MIDDLE, CUT, GAP, _same, match_path as earlier


R39 = ("r39_typical_pkb", "r39_typical_no_mean", "r39_typical_j")
R40 = ("r34_p_111", "r35_j_local", "r35_j_plain")
R52 = ("r50_no16_ub", "r50_no16_j", "r30_no16_pkb_ub", "r30_no16_pkb_j")
R69 = ("r69_mad", "r69_pair")
R88 = ("r88_b_pin", "r88_a_pin", "r88_b_shift", "r88_full")
U31 = ("u31_device",)
EXTRAS = {a: (tag, program) for tag, program, names in (
    ("R39", "medoid_router", R39), ("R40", "fork_router", R40),
    ("R52", "two_tap_router", R52), ("R69", "simple_medoid", R69),
    ("R88", "pin_router", R88), ("U31", "partner_router", U31)) for a in names}
PROGS = {a: p for a, (_, p) in EXTRAS.items()}
TARGETS = list(EXTRAS)
CODE = ["timing_path_more.py", "test_timing_path_more.py", "TIMING_PATH_MORE.md"]
GATES = {**dict(zip(R39, ("r22_typical_pkb","r22_typical_no_mean","r22_typical_no_mean"), strict=True)),
         **dict.fromkeys(R40, "b6_p_l"),
         **dict(zip(R69, ("r66_typical_uen_mad","r66_typical_uen_pair"), strict=True)),
         **dict(zip(R88, ("r84_b_pin","r84_a_pin","r84_b_shift","r64_all_ub"), strict=True))}
CP = 0.435696935861624
LOW, UB, JOINT, LOCAL, PLAIN = "X_RO_2_FO", "X_OO_8_FO", "j12_joint", "A5_side_3", "plain_4"
WINDOW = 2*576*4
TAP = (8,16,24)
PATCH = MIDDLE//3
COMMON = "arm id k steps action x branch tracks dual local_used residual_used bank_bytes signals"
CONTROL = "sha256 role visual_hash ids_hash mask_hash position_hash_full grid n text_rows selected position_hash score yes no"
QUALITY_ONLY = set(("order readout_arm hit defect coverage maps_sha merger_sha gram_sha cold anomaly_sha "
                    "base_sha maxima_sha nearest_sha supplement_sha sparse prefix_maps_sha partner_sparse").split())


def direct(a):
    if a in EXTRAS:
        return EXTRAS[a][0]
    from stage_timing import direct as previous
    return previous(a)


def sources(arms):
    quality = {a: direct(a) for a in arms}
    assert quality and len(quality) == len(arms)
    return quality, list(dict.fromkeys(quality.values()))


def _equal(row, **expected):
    _same(row, expected, " ".join(expected))


def _hash(value):
    assert type(value) is str and len(value) == 64 and bytes.fromhex(value).hex() == value


def _window(a):
    return a in R40[:2]+R52[:2]


def _high(a):
    return JOINT if a in (R39[2], R40[1], R40[2], R52[1], R52[3]) else UB


def _layout(a, n):
    assert type(n) is int and n in (12,32)
    tensors = {"merger": MERGER*n}
    if a in U31:
        for t in TAP:
            tensors[f"pre{t}"] = 8*PATCH
            tensors[f"post{t}"] = (n-8)*PATCH
    else:
        for t in ((8,24) if a in R52 else TAP):
            tensors[f"layer{t}"] = n*PATCH//(4 if a in R39+R69 else 1)
    if _window(a):
        tensors["window3"] = WINDOW
    stats = 8 if a in R69+R88 else 64 if a in R52 else 80
    return tensors, stats


def _components(a, n):
    tensors, stats = _layout(a, n)
    window = tensors.get("window3",0)
    merger = tensors["merger"]
    result = dict(references=n, merger_bytes=merger, middle_bytes=sum(tensors.values())-window-merger,
                  resident_bytes=sum(tensors.values())+stats, statistic_bytes=stats)
    if a in R39+R69:
        result.update(middle_rows=n*576, pair_count=3*2304*n*576)
    if a in R40+R52:
        result.update(window_resident_bytes=window)
    if a in GATES:
        result.update(gate_arm=GATES[a])
    return result


def check_library(arm, product, metadata):
    """Audit the single-arm product payload at setup. Shared process storage is separate."""
    if arm not in EXTRAS:
        return
    a, m = arm, metadata
    n = 12 if product == "MVTec/toothbrush" else 32
    tensors, stats = _layout(a,n)
    size = sum(tensors.values())
    _equal(m, pinned=True, tensors=tensors, references=n, tensor_bytes=size,
           statistic_bytes=stats, resident_bytes=size+stats)
    for k in ("source","normal"):
        _hash(m[k])
    if a in U31:
        _hash(m["bank_signature"])
        _equal(m, base="e17_p_no_mean", mode=a, guard=2.**-11, cpu_threads=0)
        prefix, suffix = m["prefix_indices"], m["suffix_indices"]
        assert len(prefix) == 8 and sorted(prefix) == prefix and sorted(suffix) == suffix
        assert sorted(prefix+suffix) == list(range(n))
        assert m["extra_split_bytes"] in (0,n*MIDDLE) and m["gate_increment"] in (0,16)
        return
    _equal(m, **_components(a,n))
    if a in R39+R40+R69:
        _equal(m, high_action=_high(a))
    if a in R40:
        _equal(m, diffuse_action=PLAIN if a == R40[2] else LOCAL)
    else:
        _hash(m["fit_sha"])
    if a in R39+R69+R88:
        _hash(m["bank_signature"])
    if a in R69+R88:
        _hash(m["fits_sha"])
    if a in R69:
        c = m["cold"]
        assert type(c["fits_json"]) is int and c["fits_json"] > 0
        assert type(c["legacy_stats"]) is int and c["legacy_stats"] > 0
        _equal(c, merger=n*MERGER, mapped_middle=n*MIDDLE, gathered_middle=n*MIDDLE//4,
               local_indices=3*3*n*576, normal=n*4*576*4, dist=n*4)


def _cells(cells, count):
    assert isinstance(cells,list) and len(cells) == len(set(cells)) == count
    assert all(type(x) is int and 0 <= x < 576 for x in cells)


def _pin(r, n):
    a = r["arm"]
    top = r["nominees"]
    _cells(top, 2)
    rows = ([2304,8,2304], [8,8,8], [2304,8,2304], [2304]*3)[R88.index(a)]
    shift = 288 if a == R88[2] else 0
    checked = [(i+shift)%576 for i in top] if 8 in rows else []
    _equal(r, checked_cells=checked, rows_per_tap=rows, query_rows=sum(rows),
           pair_count=sum(rows)*n*2304, merger_pairs=n*576**2, index_bytes=16 if checked else 0)


def _partner(r):
    s = r["signals"]
    n = r["prefix_n"]+r["suffix_n"]
    _layout(r["arm"],n)
    _hash(r["bank_signature"])
    assert "upper" in s
    first, more = r["checked_cells"], r["partner_cells"]
    skip = s["upper"] < CUT-GAP
    _cells(first, 0 if skip else 2)
    _cells(more, len(more))
    assert more == sorted(more) and not set(first).intersection(more)
    keys = {"upper"}
    branch, scope = "L", "prefix"
    if not skip:
        def decide(lo,hi):
            assert lo <= hi+GAP
            return "L" if hi < CUT-GAP else "H" if lo > CUT+GAP else None
        keys.update(("lower","tighter"))
        assert keys <= set(s)
        lo, hi = s["lower"], s["tighter"]
        assert hi <= s["upper"]+GAP
        branch, scope = decide(lo,hi), "pair"
        if more:
            assert branch is None
            keys.update(("second_lower","second_upper"))
            assert keys <= set(s)
            assert lo <= s["second_lower"]+GAP and s["second_upper"] <= hi+GAP
            lo, hi = s["second_lower"], s["second_upper"]
            branch, scope = decide(lo,hi), "partners"
        if branch is None:
            keys.add("gate_value")
            assert "gate_value" in s and lo-GAP <= s["gate_value"] <= hi+GAP
            branch, scope = ("H" if s["gate_value"] >= CUT else "L"), "full"
    else:
        assert not more
    assert set(s) == keys
    full = scope == "full"
    omitted = (n-8)*MIDDLE if skip else 0
    checked = len(first)+len(more)
    pairs = 3*2304*(8*2304+(n-8)*(4*checked+2304*int(full)))
    _equal(r, prefix_n=8, suffix_n=n-8, saved_bytes=omitted, bank_bytes=n*(MERGER+MIDDLE)-omitted,
           host_query_bytes=0, host_scan_min=0, pair_count=pairs, suffix_uploaded=not skip,
           fallback=full, early_exit=not full, signal_scope=scope)
    return branch


def _route(r):
    a, s = r["arm"], r["signals"]
    assert all(type(x) in (float,int) and math.isfinite(x) for x in s.values())
    assert not QUALITY_ONLY.intersection(r)
    assert not any(r.get(k) for k in ("route_reused","search_reused","cache_run","reuse_index"))
    if a in U31:
        branch = _partner(r)
    else:
        n = r["references"]
        _equal(r, **_components(a,n))
        if a not in R40:
            _hash(r["fit_sha"])
        if a in R39+R69+R88:
            _hash(r["bank_signature"])
        if a in R69+R88:
            _hash(r["fits_sha"])
            assert set(s) == {"pool","cut"} and 0 <= s["pool"] <= (128 if a in R69 else 16)
            branch = "L" if s["pool"] < s["cut"] else "H"
            if a in R88:
                _pin(r,n)
        else:
            field = "gate_value" if a in R39[1:] else "PKB0131"
            assert field in s
            branch = "L" if s[field] < CUT else "H"
            if branch == "H" and a in R40+R52[:2]:
                assert set(s) == {field,"CP31"} and 0 <= s["CP31"] <= 1
                branch = "U" if s["CP31"] >= CP else "B"
            else:
                assert set(s) == {field}
        if a in R52:
            _equal(r, active_taps=[8,24])
        extra = WINDOW if branch == "B" and _window(a) else 0
        if a in R40+R52:
            _equal(r, window_bytes=extra)
        _equal(r, bank_bytes=r["merger_bytes"]+r["middle_bytes"]+extra)
    action = LOW if branch == "L" else _high(a)
    if branch == "B":
        action = PLAIN if a == R40[2] else LOCAL
    if a in R40:
        _equal(r, selector_action=LOCAL if action == PLAIN else action)
    _equal(r, branch=branch, action=action, tracks={action:192}, k=192, steps=192,
           local_used=action==LOCAL, residual_used=branch=="L", dual=False, x=None)


def _keys(a):
    if a in U31:
        return ("bank_signature checked_cells partner_cells prefix_n suffix_n saved_bytes signal_scope "
                "pair_count suffix_uploaded fallback early_exit host_query_bytes host_scan_min")
    fields = " ".join(_components(a,12))
    if a in R40:
        return fields+" window_bytes selector_action"
    if a in R52:
        return fields+" window_bytes active_taps fit_sha"
    fields += " bank_signature fit_sha"
    if a in R69+R88:
        fields += " fits_sha"
    if a in R88:
        fields += " nominees checked_cells rows_per_tap query_rows pair_count merger_pairs index_bytes"
    return fields


def check_request(row, metadata):
    """Run for every new-arm request, including scale and warm rows without quality counterparts."""
    a = row["arm"]
    if a not in EXTRAS:
        return
    _route(row)
    if a in U31:
        _same(row, metadata, "bank_signature")
        assert metadata["references"] == row["prefix_n"]+row["suffix_n"]
        assert metadata["tensor_bytes"] == row["bank_bytes"]+row["saved_bytes"]
    else:
        _same(row, metadata, " ".join(_components(a,row["references"])))
        for key in ("fit_sha","fits_sha","bank_signature"):
            if key in row or key in metadata:
                _same(row, metadata, key)
        assert metadata["tensor_bytes"] == (row["bank_bytes"]+row.get("window_resident_bytes",0)
                                             -row.get("window_bytes",0))


def match_path(timed, reference, *, repeat=False):
    """Additional to timing_verify.match. Keep previous arm checks unmodified."""
    a = timed["arm"]
    if a not in EXTRAS:
        return earlier(timed, reference, repeat=repeat)
    _same(timed, reference, COMMON+" "+CONTROL+" "+_keys(a))
    _route(timed)
    if repeat:
        _route(reference)
    else:
        assert reference["readout_arm"] in {b for b in EXTRAS if direct(b) == direct(a)}
        assert not any(reference.get(k) for k in ("route_reused","search_reused"))
        assert sorted(reference["order"]) == timed["selected"]
    assert timed["selected"] == sorted(set(timed["selected"])) and len(timed["selected"]) == 192
    assert all(type(x) is int and 0 <= x < 576 for x in timed["selected"])
    _equal(timed, grid=[24,24], n=576, text_rows=37)
    assert timed["score"] == timed["yes"]-timed["no"] and math.isfinite(timed["score"])


def walk(row):
    """Project only fields produced by the timed path. This does not time a request."""
    if row["arm"] not in EXTRAS:
        from timing_preflight import walk as old
        return old(row)
    from timing_verify import match
    simulated = {key:v for key,v in row.items() if key not in QUALITY_ONLY}
    match(simulated,row)
    match_path(simulated,row)
    match_path(simulated,simulated,repeat=True)


def config(name, decision, arms, full=True):
    """Preflight the new extension arms. Their complete quality references must be registered."""
    assert arms and len(set(arms)) == len(arms) and set(arms) <= set(EXTRAS)
    quality = {a: direct(a)+("" if full else "v") for a in arms}
    tags = list(dict.fromkeys(quality.values()))
    return dict(name=name, kind="analysis", program="timing_path_more.py", decision=decision,
                code=[*CODE,"timing_verify.py","timing_paths.py","timing_schedule.py","cadence.py",
                      "health.py","configure.py","designs.py","online.py"],
                parents=tags, pred=tags, quality=quality, arms=list(arms),
                samples=["A","calibration"] if full else ["regression"],
                outputs=["summary.json"], reserve_bytes=10_000_000)


def main(path):
    from configure import timed_sources
    from runio import rows, product
    from study import get, put, info, check_stop
    from verify_run import readlines
    state = get(path)
    cfg = state["config"]
    full = cfg["samples"] == ["A","calibration"]
    assert cfg == config(cfg["name"], cfg["decision"], cfg["arms"], full)
    quality = cfg["quality"]
    parents = cfg["parents"]
    deps, assets, _ = timed_sources(parents, quality, {a:PROGS[a] for a in quality}, (), (), None)
    data = {r["id"]:r for r in rows(cfg["samples"])}
    assert len(data) == (12221 if full else 72)
    counts, seen = Counter(), set()
    for tag, expected in zip(parents, state["parents"], strict=True):
        check_stop()
        root, job, status, files = info(tag)
        assert root.name == expected and status["receipt"] == state["receipts"][tag]
        assert job["samples"] == state["samples"]
        t = job["config"]
        assert t["stage"] == "inference" and t["audit"] == (not full) and t["k"] == 192
        assert not any(t.get(k) for k in ("cache_run","write_cache","reuse_index"))
        for f in files:
            for row in readlines(f):
                a, sid = row["arm"], row["id"]
                if quality.get(a) != tag:
                    continue
                assert sid in data and (sid,a) not in seen
                assert (row["role"],row["sha256"]) == (data[sid]["role"],data[sid]["sha256"])
                n = 12 if product(data[sid]) == "MVTec/toothbrush" else 32
                assert (row["prefix_n"]+row["suffix_n"] if a in U31 else row["references"]) == n
                walk(row)
                seen.add((sid,a))
                counts[a] += 1
    assert counts == dict.fromkeys(quality,len(data))
    out = path.parent/"out"
    out.mkdir()
    put(out/"summary.json",dict(images=len(data), counts=dict(counts), dependencies=deps, assets=assets,
                                simulated_schema_only=True, receipts=state["receipts"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
