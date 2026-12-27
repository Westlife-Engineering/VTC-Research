"""Post-hoc path checks for T02/T03. Call alongside timing_verify.match.

No worker imports or data access. Quality-only witnesses (e.g. sparse maxima,
map hashes and priority order) are deliberately absent from timed responses.
"""
import json
import math


MERGER = 576 * 3584 * 2
MIDDLE = 3 * 2304 * 1280 * 2
CUT, GAP = 1.255, 1.e-10
R03 = "ag_random_8"
U09 = ("u09_full", "u09_staged", "u09_early")
R19 = {"e17_p_no_mean": ("e17_p_no_mean", "X_OO_8_FO"),
       "m15_p_lf_j": ("b6_p_bin", "j12_joint"),
       "c18_p_j": ("e17_p_no_mean", "j12_joint")}
U20 = ("u20_prefix", "u20_device", "u20_host")


def _same(a, b, names):
    for name in names.split():
        reason = (a.get("arm"), a.get("id"), name)
        assert name in a and name in b, reason
        # JSON comparison also rejects bool/int substitutions in nested arrays.
        assert json.dumps(a[name], sort_keys=True, allow_nan=False) == json.dumps(
            b[name], sort_keys=True, allow_nan=False), reason


def _reduced(row, ref, repeat):
    _same(row, ref, "reduced search_n risk_n search_reduced risk_reduced resident_bytes "
                    "bank_signature r original_r")
    assert row["reduced"] and row["search_reduced"] and row["risk_reduced"]
    assert row["search_n"] == row["risk_n"] == 8
    assert row["action"] == "ag" and row["branch"] == "single"
    assert 0 <= row["r"] == row["original_r"] <= 1
    assert row["bank_bytes"] == 8 * MERGER < row["resident_bytes"]
    assert row.get("search_reused") is False
    # The quality worker can share a search/route on identical inputs. Its
    # readout_arm is a separate matter and never defines online bank traffic.
    if not repeat:
        assert type(ref.get("route_reused")) is type(ref.get("search_reused")) is bool
        assert not ref["route_reused"] or ref["search_reused"]
        if ref["search_reused"]:
            assert ref["bank_bytes"] == 0
            return
    _same(row, ref, "bank_bytes search_reused")


def _prefix(row, ref):
    _same(row, ref, "base mode bound margin near_cutoff eligible loaded_n merger_bytes "
                    "whole_bytes prefix_bytes suffix_bytes")
    assert row["base"] == "P61-160510" and row["mode"] == "bin"
    assert row["signals"].keys() == {"PKB0131"}
    whole = row["arm"] == "u09_full"
    n, rest = divmod(row["merger_bytes"], MERGER)
    assert n > 8 and not rest
    if whole:
        assert row["bound"] is row["margin"] is None
        assert not row["eligible"] and not row["near_cutoff"]
    else:
        assert row["margin"] == CUT - row["bound"]
        assert row["eligible"] == (row["bound"] < CUT - GAP)
        assert row["near_cutoff"] == (abs(row["margin"]) <= GAP)
        assert row["signals"]["PKB0131"] <= row["bound"] + GAP
    early = row["arm"] == "u09_early" and row["eligible"]
    assert not early or row["signals"]["PKB0131"] == row["bound"]
    _same(row, dict(prefix_n=0 if whole else 8, suffix_n=0 if whole else n - 8,
                    whole_bytes=n * MIDDLE if whole else 0, prefix_bytes=0 if whole else 8 * MIDDLE,
                    suffix_bytes=0 if whole or early else (n - 8) * MIDDLE,
                    early_exit=early, signal_scope="prefix" if early else "full",
                    loaded_n=8 if early else n, saved_bytes=(n - 8) * MIDDLE if early else 0,
                    bank_bytes=n * MERGER + (8 if early else n) * MIDDLE),
          "prefix_n suffix_n whole_bytes prefix_bytes suffix_bytes early_exit signal_scope "
          "loaded_n saved_bytes bank_bytes")


def _cells(row, ref):
    _same(row, ref, "checked_cells fallback suffix_uploaded host_scan_min host_query_bytes")
    n = row["prefix_n"] + row["suffix_n"]
    assert row["prefix_n"] == 8 and n > 8
    s, arm = row["signals"], row["arm"]
    assert "upper" in s
    skip = s["upper"] < CUT - GAP
    entered = not skip and arm != "u20_prefix"
    cells = row["checked_cells"]
    keys = {"upper"}
    choice = "L" if skip else None
    if entered:
        assert len(cells) == len(set(cells)) == 2 and all(type(i) is int and 0 <= i < 576 for i in cells)
        keys.update(("lower", "tighter"))
        assert keys <= s.keys()
        assert s["lower"] <= s["tighter"] + GAP and s["tighter"] <= s["upper"] + GAP
        if s["tighter"] < CUT - GAP:
            choice = "L"
        elif s["lower"] > CUT + GAP:
            choice = "H"
    else:
        assert cells == []
    full = choice is None
    if full:
        keys.add("gate_value")
        assert "gate_value" in s
        value = s["gate_value"]
        assert value <= s["upper"] + GAP
        assert not entered or s["lower"] <= value + GAP and value <= s["tighter"] + GAP
        choice = "H" if value >= CUT else "L"
    assert s.keys() == keys and row["branch"] == choice
    host = entered and arm == "u20_host"
    upload = full or (entered and arm == "u20_device")
    post = (n - 8) * MIDDLE
    _same(row, dict(signal_scope="full" if full else "prefix" if skip else "pair",
                    early_exit=not full, fallback=entered and full, suffix_uploaded=upload,
                    host_query_bytes=3 * 8 * 1280 * 2 if host else 0, host_scan_min=post if host else 0,
                    bank_bytes=n * MERGER + (n if upload else 8) * MIDDLE,
                    saved_bytes=0 if upload else post),
          "signal_scope early_exit fallback suffix_uploaded host_query_bytes host_scan_min "
          "bank_bytes saved_bytes")


def match_path(timed, reference, *, repeat=False):
    """Compare a timed row to accepted direct inference or the prior timed pass."""
    _same(timed, reference, "arm id")
    arm = timed["arm"]
    if repeat:
        _same(timed, reference, "bank_bytes")
    if arm != R03 and arm not in U09 + U20 and arm not in R19:
        return
    for row in ((timed, reference) if repeat else (timed,)):
        assert not any(row.get(k) for k in ("search_reused", "route_reused", "readout_arm"))
    _same(timed, reference, "k action branch steps x")
    assert timed["k"] == timed["steps"] == 192 and timed["x"] is None
    if arm == R03:
        return _reduced(timed, reference, repeat)
    _same(timed, reference, "bank_bytes tracks dual residual_used local_used signals")
    assert timed["branch"] in ("L", "H")
    low = timed["branch"] == "L"
    high = R19[arm][1] if arm in R19 else "X_OO_8_FO"
    action = "X_RO_2_FO" if low else high
    _same(timed, dict(action=action, tracks={action: 192}, residual_used=low,
                      dual=False, local_used=False), "action tracks residual_used dual local_used")
    signals = timed["signals"]
    assert all(math.isfinite(x) for x in signals.values())
    if arm in U09 + U20:
        _same(timed, reference, "bank_signature prefix_n suffix_n saved_bytes early_exit signal_scope")
        if arm in U20:
            return _cells(timed, reference)
        _prefix(timed, reference)
        field = "PKB0131"
    else:
        _same(timed, reference, "gate_arm")
        assert timed["gate_arm"] == R19[arm][0]
        n, rest = divmod(timed["bank_bytes"], MERGER + MIDDLE)
        assert n > 8 and not rest
        field = "PKB0131" if timed["gate_arm"] == "b6_p_bin" else "gate_value"
    assert signals.keys() == {field} and low == (signals[field] < CUT)
