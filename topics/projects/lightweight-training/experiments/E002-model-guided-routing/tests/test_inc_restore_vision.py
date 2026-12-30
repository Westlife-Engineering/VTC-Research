"""S10. Synthetic CPU replay on the full lattice with the S9 raster oracle."""
import copy
import json
import unittest
from unittest.mock import patch

import torch

from e002 import inc_isolate_vision as iso, inc_restore_vision as vi
from e002.runlog import tensor_digest
from tests.test_inc_isolate_vision import Host, T, P, image, window


def roundtrip(trace):
    return json.loads(json.dumps(trace, allow_nan=False))


class RestoreVision(unittest.TestCase):
    def setUp(self):
        dims = patch.multiple(iso, HIDDEN=2, WIDTH=4)
        dims.start()
        self.addCleanup(dims.stop)
        self.host = Host()
        self.ref, self.qry = image(4), image(1)

    def check_replay(self, ad):
        ref_px = self.ref if ad else None
        old_z, old_arms, old = iso.encode(Host(), ref_px, self.qry, ad, T, P)
        ps = [P, [35], list(range(10, 22)), P[::-1], [35]]
        with patch.object(iso, "_tail", wraps=iso._tail) as tail, \
             patch.object(self.host, "pair", wraps=self.host.pair) as pair, \
             patch.object(self.host, "features", wraps=self.host.features) as features, \
             patch.object(vi.vision, "blocks", wraps=vi.vision.blocks) as prefix:
            ref, arms, trace = vi.encode(self.host, ref_px, self.qry, ad, T, ps)
        self.assertEqual((pair.call_count, features.call_count), (int(ad), int(not ad)))
        self.assertEqual(prefix.call_count, 1)
        self.assertEqual(tail.call_count, 13)
        self.assertEqual(trace["counts"], {"paired_tower" if ad else "query_vision": 1,
                                          "replay_compare": 13 if ad else 0, "replay_merger": 13,
                                          "replay_blocks": 332, "geometry_prefix": 1})
        self.assertEqual(self.host.vi.comparisons, trace["counts"]["replay_compare"])
        if ad:
            self.assertTrue(torch.equal(ref, old_z))
        else:
            self.assertIsNone(ref)
        trace = roundtrip(trace)
        vi.check_trace(trace, ad, T, ps)
        self.assertEqual(len(arms), len(ps))
        self.assertEqual(trace["trials"][0], old)
        for k in iso.ARMS:
            self.assertTrue(torch.equal(arms[0][k], old_arms[k]["z"]))
            self.assertIs(arms[0][k], arms[3][k])
            self.assertIs(arms[1][k], arms[4][k])
        for k in ("a", "t", "rt"):
            self.assertTrue(all(trial[k] is arms[0][k] for trial in arms))

        # Use a non-permuting raster oracle, independently mask deltas on each U.
        base = self.host.oracle(self.qry[0], [])
        t = self.host.oracle(self.qry[0], T)
        for p, rasters, frame in zip(ps[:3], arms, trace["trials"]):
            self.assertEqual(tuple(rasters), iso.ARMS)
            self.assertEqual(frame["zero"]["p"]["changed_rows"], len(p)*64)
            self.assertEqual(frame["zero"]["p"]["exact_outside"], 576-len(p)*16)
            split = [0, 2304, 2304+64*len(p), 4608] if ad else [0, 64*len(p), 2304]
            self.assertEqual(frame["runs"]["p"]["boundaries"], [split]*4)
            self.assertEqual(frame["runs"]["zp"]["boundaries"], [split]*4)
            for k, oracle in (("t", t), ("p", self.host.oracle(self.qry[0], p)), ("rt", base), ("rp", base)):
                self.assertTrue(torch.equal(rasters[k], oracle["z"]))
                self.assertEqual(rasters[k].dtype, torch.bfloat16)
                self.assertEqual(rasters[k].shape, (576, 4))
                for tap in iso.TAPS:
                    self.assertEqual(frame["hashes"][k][tap], tensor_digest(oracle[tap]))
                    diff = (oracle[tap] != base[tap]).flatten(1).any(1)
                    bits = sum(1 << c for c in diff.nonzero().flatten().tolist() if window(c) not in T+p)
                    self.assertEqual(frame["delta"][k][tap]["bitmap"], f"{bits:0144x}")
                    if k in ("t", "p"):
                        self.assertEqual(frame["cut_vs_reorder"][k][tap], frame["delta"][k][tap])

    def test_native(self):
        self.check_replay(False)

    def test_ad(self):
        self.check_replay(True)

    def test_unequal_first_and_shared_layout(self):
        # P=[0] and P=[0,1] both leave the permutation unchanged. Segment
        # boundaries and the erased rows must nevertheless differ.
        t, ps = list(range(24, 36)), [[0], [0, 1]]
        _, arms, trace = vi.encode(self.host, None, self.qry, False, t, ps)
        a, b = trace["trials"]
        self.assertEqual(a["layouts"]["p"], b["layouts"]["p"])
        self.assertNotEqual(a["runs"]["p"], b["runs"]["p"])
        self.assertNotEqual(a["zero"]["p"]["erased_h7"], b["zero"]["p"]["erased_h7"])
        self.assertFalse(torch.equal(arms[0]["p"], arms[1]["p"]))
        b["layouts"]["p"]["cos"] = "a"*64
        with self.assertRaisesRegex(ValueError, "phases"):
            vi.check_trace(trace, False, t, ps)

    def test_trace_rejects_corruption(self):
        ps = [P, [35], [35]]
        _, _, trace = vi.encode(self.host, self.ref, self.qry, True, T, ps)
        with self.assertRaises(ValueError):
            vi.check_trace(trace, True, T, [[35], P, [35]])
        for path, value in [
            (("counts", "replay_merger"), 13),
            (("trials", 1, "h7"), "a"*64),
            (("trials", 1, "hashes", "rt", "z"), "a"*64),
            (("trials", 1, "layouts", "p", "rows"), trace["trials"][0]["layouts"]["p"]["rows"]),
            (("trials", 1, "layouts", "p", "sin"), "x"*64),
            (("trials", 1, "zero", "p", "changed_rows"), 192),
            (("trials", 1, "zero", "p", "exact_outside"), 575),
            (("trials", 1, "zero", "p", "inside", "z"), 17),
            (("trials", 1, "runs", "zp", "boundaries", 2), [0, 2304, 4608]),
            (("trials", 1, "runs", "rp", "lengths", 0), 2304),
            (("trials", 1, "delta", "p", "z", "bitmap"), "f"*144),
            (("trials", 2, "hashes", "p", "h24"), "b"*64),
        ]:
            bad = node = roundtrip(trace)
            for part in path[:-1]:
                node = node[part]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                vi.check_trace(bad, True, T, ps)

        bad = copy.deepcopy(trace)
        delta = bad["trials"][1]["delta"]["t"]["z"]
        self.assertGreater(delta["changed_cells"], 0)
        delta.update(bitmap="0"*144, changed_cells=0, mean_abs=0., max_abs=0.)
        with self.assertRaisesRegex(ValueError, "inconsistent comparison"):
            vi.check_trace(bad, True, T, ps)
        # Internally valid record, but omits shared U changes from T.
        bad["trials"][1]["cut_vs_reorder"]["t"]["z"] = delta
        with self.assertRaisesRegex(ValueError, "shared U"):
            vi.check_trace(bad, True, T, ps)

    def test_rejects_bad_design_before_stock_call(self):
        for t, ps in [([], [P]), (T, []), (T, [P, []]), (T, [P, [2]]), (T, [[-1]]),
                      (T, [[36]]), ([True], [P]), (T, [[False]]), ([1, 1], [P]),
                      (T, [[3, 3]]), (T, [list(range(10, 23))]), (list(range(13)), [P])]:
            with self.subTest(t=t, ps=ps), self.assertRaises(ValueError):
                vi.encode(None, None, None, False, t, ps)

    def test_detects_leak_and_stock_drift(self):
        self.host.vi.leak = True
        with self.assertRaisesRegex(ValueError, "leak from isolated window"):
            vi.encode(self.host, None, self.qry, False, T, [P, [35]])
        self.host.vi.leak = False
        stock = self.host.oracle(self.qry[0], [])
        stock["h16"][0] *= -1
        with patch.object(self.host, "features", return_value=stock), self.assertRaisesRegex(
                ValueError, "stock replay drift at h16"):
            vi.encode(self.host, None, self.qry, False, T, [P])


if __name__ == "__main__":
    unittest.main()
