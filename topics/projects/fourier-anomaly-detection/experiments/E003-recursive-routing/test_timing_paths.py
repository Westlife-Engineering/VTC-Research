"""Synthetic post-hoc records. No worker, native modules or hardware needed."""
from copy import deepcopy
from unittest import TestCase

from timing_paths import match_path


N = 12
M = 576 * 3584 * 2
L = 2304 * 1280 * 2 * 3
POST = (N - 8) * L


def base(arm, branch="L"):
    low = branch == "L"
    action = "X_RO_2_FO" if low else (
        "j12_joint" if arm in ("m15_p_lf_j", "c18_p_j") else "X_OO_8_FO")
    return dict(arm=arm, id="x", branch=branch, k=192, action=action, steps=192,
                x=None, tracks={action: 192}, local_used=False, residual_used=low, dual=False,
                bank_bytes=N * (M + L))


def prefix(arm, bound):
    whole = arm == "u09_full"
    eligible = not whole and bound < 1.255 - 1.e-10
    skip = eligible and arm == "u09_early"
    r = base(arm)
    r.update(base="P61-160510", mode="bin", bank_signature="a" * 64, merger_bytes=N * M,
             signals={"PKB0131": bound if skip else 0.0}, bound=bound, eligible=eligible,
             margin=None if whole else 1.255 - bound, near_cutoff=bound == 1.255,
             early_exit=skip, signal_scope="prefix" if skip else "full",
             prefix_n=0 if whole else 8, suffix_n=0 if whole else N - 8,
             whole_bytes=N * L if whole else 0, prefix_bytes=0 if whole else 8 * L,
             suffix_bytes=0 if whole or skip else POST, loaded_n=8 if skip else N,
             saved_bytes=POST if skip else 0)
    r["bank_bytes"] -= r["saved_bytes"]
    return r


def cells(arm, scope, branch):
    r = base(arm, branch)
    entered = scope != "prefix" and arm != "u20_prefix"
    host = entered and arm == "u20_host"
    sent = scope == "full" or (scope == "pair" and arm == "u20_device")
    s = dict(upper=1.0 if scope == "prefix" else 4.0)
    if entered:
        s.update(lower=0.0, tighter=3.0)
        if scope == "pair":
            if branch == "H":
                s["lower"] = 2.0
            else:
                s["tighter"] = 1.0
    if scope == "full":
        s.update(gate_value=1.255 if branch == "H" else 1.0)
    r.update(bank_signature="b" * 64, prefix_n=8, suffix_n=N - 8, signals=s, signal_scope=scope,
             early_exit=scope != "full", checked_cells=[575, 1] if entered else [],
             host_query_bytes=61440 if host else 0, host_scan_min=POST if host else 0,
             fallback=entered and scope == "full", suffix_uploaded=sent, saved_bytes=0 if sent else POST)
    r["bank_bytes"] -= r["saved_bytes"]
    return r


class TimingPaths(TestCase):
    def accepted(self, r, **extra):
        # Offline-only witnesses and readout identity must not be timed.
        quality = dict(deepcopy(r), maps_sha="offline", readout_arm="other", **extra)
        match_path(r, quality)
        match_path(dict(r, pass_id=1, ms=11), dict(r, pass_id=0, ms=10), repeat=True)
        for key in ("id", "bank_bytes"):
            with self.assertRaises(AssertionError):
                match_path(r, dict(quality, **{key: 0}))
        with self.assertRaises(AssertionError):
            match_path(r, dict(r, route_reused=True), repeat=True)

    def rejected_both(self, r, **changes):
        # Two equal but physically impossible records should fail even on scale.
        bad = dict(r, **changes)
        with self.assertRaises(AssertionError):
            match_path(bad, deepcopy(bad), repeat=True)

    def test_reduced(self):
        r = dict(arm="ag_random_8", id="x", branch="single", k=192, steps=192, action="ag",
                 search_reused=False, x=None, r=0.5, original_r=0.5, reduced=True, bank_bytes=8*M,
                 resident_bytes=8*M + 32, search_n=8, risk_n=8, search_reduced=True,
                 risk_reduced=True, bank_signature="c" * 64)
        self.accepted(r, route_reused=False)
        quality = dict(r, search_reused=True, route_reused=True, bank_bytes=0, readout_arm="ag")
        match_path(r, quality)
        match_path(r, dict(quality, route_reused=False))
        for bad in (dict(quality, bank_bytes=8*M), dict(quality, bank_signature="wrong")):
            with self.assertRaises(AssertionError):
                match_path(r, bad)
        self.rejected_both(r, search_reused=True)
        self.rejected_both(r, risk_n=32)

    def test_prefix(self):
        self.accepted(prefix("u09_full", None))
        for a in ("u09_staged", "u09_early"):
            for bound in (0.5, 1.255, 2.0):
                self.accepted(prefix(a, bound))
        self.rejected_both(prefix("u09_staged", 0.5), early_exit=True)
        self.rejected_both(prefix("u09_early", 0.5), suffix_bytes=POST)
        r = prefix("u09_staged", 2.0)
        with self.assertRaises(AssertionError):
            match_path(r, prefix("u09_staged", 3.0))

    def test_live(self):
        for arm in ("e17_p_no_mean", "m15_p_lf_j", "c18_p_j"):
            for branch in ("L", "H"):
                r = base(arm, branch)
                orig = arm == "m15_p_lf_j"
                r.update(gate_arm="b6_p_bin" if orig else "e17_p_no_mean",
                         signals={"PKB0131" if orig else "gate_value": 1.255 if branch == "H" else 1.0})
                self.accepted(r)
                self.rejected_both(r, gate_arm="wrong")
                self.rejected_both(r, residual_used=branch == "H")
                self.rejected_both(r, bank_bytes=N*M)

    def test_sparse(self):
        for arm in ("u20_prefix", "u20_device", "u20_host"):
            self.accepted(cells(arm, "prefix", "L"))
            for branch in ("L", "H"):
                self.accepted(cells(arm, "full", branch))
                if arm != "u20_prefix":
                    self.accepted(cells(arm, "pair", branch))
        r = cells("u20_host", "pair", "L")
        for bad in (dict(r, checked_cells=[1, 575]), dict(r, fallback=True),
                    dict(r, host_query_bytes=0), dict(r, host_scan_min=0)):
            with self.assertRaises(AssertionError):
                match_path(r, bad)
        incomplete = dict(r)
        del incomplete["host_scan_min"]
        with self.assertRaises(AssertionError):
            match_path(r, incomplete, repeat=True)
        self.rejected_both(r, checked_cells=[1, 1])
        self.rejected_both(r, host_scan_min=0)
        self.rejected_both(cells("u20_host", "full", "L"), fallback=False)
        self.rejected_both(cells("u20_device", "pair", "H"), suffix_uploaded=False)

    def test_legacy(self):
        r = dict(arm="ag", id="old", bank_bytes=123)
        match_path(r, dict(arm="ag", id="old"))
        match_path(r, dict(r), repeat=True)
        with self.assertRaises(AssertionError):
            match_path(r, dict(r, bank_bytes=0), repeat=True)
