"""U31 synthetic witnesses. No raw run records, router calls or model inference."""
import itertools
import unittest

import numpy as np

import partner_verify as pv
from two_cell_verify import explicit_interval


def stat():
    # A mixed raw score of 1 is at the gate, safely inside the 1e-10 guard.
    return {"mad": (np.array([0.]), np.array([1. / (1.4826 * pv.T)]))}


def fixture(path, n=12):
    """Fabricate a complete audit row using D20's scalar witness, including fallback."""
    model = ({"layers": (np.zeros((1, 4, 1)), np.ones((1, 4, 1)))}, {"no_mean": stat()})
    idx = [0, 1, 3, 4, 6, 7, 8, 10]
    ref = idx, n, None, "test-bank", None
    pair = [] if path == "prefix" else [19, 2]
    extra = [11, 81] if path in ("partners_L", "partners_H", "full_partners") else []
    fallback = path.startswith("full")
    scope = "full" if fallback else path.split("_")[0]
    head = np.full((3, 576, 4), .25, np.float32)
    tail = head.copy()
    if pair:
        head[:, 19] = 1.875
        head[:, 2] = 1.75
        if path == "pair_H":
            tail[:, pair] = 1.5
        if path == "full_pair":
            tail[:, pair] = 1.
    if extra:
        head[:, extra] = 1.5
        if path == "partners_H":
            tail[:, extra] = 1.375
        if path == "full_partners":
            tail[:, extra] = 1.
    # Each cell has a single decisive patch. Merging must precede spatial pooling.
    head[:, :, :3] = .125
    tail[:, :, :3] = .125
    pre, post = np.float32(1.) - head, np.float32(1.) - tail
    sim = np.zeros((n, pv.maps.WIDTH), np.float32)
    sim[:, 576:] = post.flatten()
    sim[idx, 576:] = pre.flatten()
    trace = pv.simulation.simulate(sim, idx, model)
    first = pv.maps.middle_only(sim, idx)
    branch = trace["branch"]
    action = "X_RO_2_FO" if branch == "L" else "X_OO_8_FO"
    anchor = dict.fromkeys(pv.ROUTE, "test")
    anchor.update(id="example", arm=pv.PARENT, branch=branch, action=action,
                  selected=list(range(192)), order=list(range(192)), k=192, steps=192,
                  x=None, n=576, text_rows=37, maps_sha=trace["maps_sha"],
                  signals={"gate_value": trace["risk"]})
    signals = {"upper": trace["upper"]}
    for cells, keys in ((pair, ("lower", "tighter")),
                        (pair + extra if extra else [], ("second_lower", "second_upper"))):
        if cells:
            sparse = post[:, cells].reshape(3, -1)
            values = explicit_interval(first, pre, sparse, cells, model)
            signals.update(zip(keys, values, strict=True))
    if fallback:
        signals.update(anchor["signals"])
    k, j = len(pair), len(extra)
    saved = (n - 8) * pv.MIDDLE if not k else 0
    units = 8 * 576 + (n - 8) * (k + j + 576 * int(fallback))
    row = dict(anchor, arm=pv.ARM, readout_arm=pv.ARM, tracks={action: 192}, dual=False,
               local_used=False, residual_used=branch == "L", bank_signature=ref[3],
               prefix_n=8, suffix_n=n-8, merger_sha=pv.sha_array(first[0]),
               prefix_maps_sha=pv.sha_array(first), checked_cells=pair, partner_cells=extra,
               sparse=post[:, pair].reshape(3, -1).tolist() if k else None,
               partner_sparse=post[:, extra].reshape(3, -1).tolist() if j else None,
               signals=signals, signal_scope=scope, early_exit=not fallback, fallback=fallback,
               maps_sha=trace["maps_sha"] if fallback else None,
               host_scan_min=0, host_query_bytes=0, suffix_uploaded=bool(k), saved_bytes=saved,
               bank_bytes=n*(pv.MERGER + pv.MIDDLE)-saved, pair_count=units*3*4*2304)
    return row, anchor, trace, ["?" if fallback else branch, k, j], ref, sim, model


class PartnerVerify(unittest.TestCase):
    def test_star_matches_all_distinct_pairs(self):
        rng = np.random.default_rng(31)
        for n in (2, 3, 11, 32):
            for _ in range(16):
                upper = rng.integers(-4, 8, n) * .25
                checked = rng.choice(n, 2, replace=False)
                keep = set()
                for i, j in itertools.combinations(range(n), 2):
                    x, y = sorted((upper[i], upper[j]), reverse=True)
                    score = (.3125*x + .6875*y) * pv.T
                    if score >= pv.T - pv.GAP:
                        keep.update((i, j))
                self.assertEqual(pv.remaining(upper, checked, stat()).tolist(),
                                 sorted(keep.difference(checked)))
        self.assertEqual(pv.remaining(np.ones(6), [1, 3], stat()).tolist(), [0, 2, 4, 5])
        # The checked leader is still a legal partner for an unmeasured runner-up.
        self.assertEqual(pv.remaining(np.array([2., .75, .25]), [0, 2], stat()).tolist(), [1])

    def test_every_exit_and_no_extra_fallback(self):
        for n in (12, 32):
            for path in ("prefix", "pair_L", "pair_H", "partners_L", "partners_H",
                         "full_pair", "full_partners"):
                with self.subTest(path=path, n=n):
                    args = fixture(path, n)
                    item = pv.one(*args)
                    key = ("prefix_exit" if path == "prefix" else "fallback" if path.startswith("full")
                           else path[:-1] + ("high" if path.endswith("H") else "low"))
                    self.assertEqual(item[key], 1)
                    self.assertEqual(item["round_two"], int("partners" in path))
                    self.assertEqual(item["queries"], sum(args[3][1:]))
                    self.assertEqual(item["max_error"], 0.)
                    self.assertEqual(item["sim_decision_diff"] + item["sim_query_diff"], 0)
                    if key == "fallback":
                        self.assertGreater(item["pairs"], item["full_pairs"])

    def test_simulation_is_diagnostic_only(self):
        row, anchor, trace, _, *rest = fixture("partners_H")
        item = pv.one(row, anchor, trace, ["?", 2, 3], *rest)
        self.assertEqual((item["sim_decision_diff"], item["sim_query_diff"],
                          item["sim_k_diff"], item["sim_j_diff"]), (1, 1, 0, 1))

    def test_wrong_execution_rejected(self):
        row, *args = fixture("partners_H")
        for key, value in (("partner_cells", [81, 11]), ("partner_cells", [2, 11, 81]),
                           ("checked_cells", [2, 19]), ("maps_sha", "false"),
                           ("signals", dict(row["signals"], second_lower=0.)),
                           ("readout_arm", pv.PARENT), ("order", list(range(191, -1, -1))),
                           ("signal_scope", "full"), ("pair_count", row["pair_count"] + 1),
                           ("saved_bytes", 1), ("host_scan_min", 1), ("bank_signature", "other"),
                           ("residual_used", True), ("fallback", True)):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                pv.one(dict(row, **{key: value}), *args)
        row["partner_sparse"][0][0] -= 2 * pv.ERR
        with self.assertRaises(AssertionError):
            pv.one(row, *args)

    def test_tolerance_and_hidden_patch(self):
        pre = np.ones((3, 576, 4), np.float32)
        post = np.zeros_like(pre)
        bounds = np.zeros((2, 4, 576), np.float32)
        cells = np.array([0, 4])
        sparse = np.full((3, 8), pv.ERR, np.float32)
        self.assertEqual(pv.refine(bounds, cells, sparse, pre, post), pv.ERR)
        self.assertFalse(bounds.any())
        sparse[0, 0] = np.nextafter(np.float32(pv.ERR), np.float32(1))
        with self.assertRaises(AssertionError):
            pv.refine(bounds, cells, sparse, pre, post)
        _, _, trace, _, _, sim, model = fixture("full_pair")
        full = pv.maps.expand(sim)
        bad = np.stack((full, full))
        bad[0, 1, 123] += .01
        with self.assertRaises(AssertionError):
            pv.assess(bad, full, trace["risk"], model)


if __name__ == "__main__":
    unittest.main()
