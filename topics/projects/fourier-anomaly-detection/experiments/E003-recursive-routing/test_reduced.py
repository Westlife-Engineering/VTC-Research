"""Synthetic CPU bank tests. No study manifests, prompts or real reference files."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from safetensors.torch import save_file
import torch

from control import digest
from frontend import Fields, FULL_GRID, MERGER, fit
from e007.features import local_stats
from reduced import _Builder, arms, needs, pick, route, sha_tensor


class ReducedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)
        rng = np.random.default_rng(42)
        n, dim = 12, 8
        cls.rows = torch.from_numpy(rng.normal(size=(n * 576, dim))).to(torch.bfloat16)
        cls.pairs = rng.random((n, n, 576), dtype=np.float32) * .26
        ii = np.arange(n)
        cls.pairs[ii, ii] = 2
        cls.window = local_stats(torch.from_numpy(cls.pairs.min(1)), 3, FULL_GRID)
        save_file({"merger": cls.rows, "window3": cls.window}, str(cls.folder / "bank.safetensors"))
        cls.query = torch.from_numpy(rng.normal(size=(576, dim))).to(torch.bfloat16)
        ids = [f"normal/{i}" for i in range(n)]
        refs = [dict(id=ids[i], visual_hash=sha_tensor(block)) for i, block in enumerate(cls.rows.split(576))]
        fields = dict(merger=dict(shape=list(cls.rows.shape), sha=sha_tensor(cls.rows)),
                      window3=dict(sha=sha_tensor(cls.window)))
        cls.record = dict(product="Synthetic/toothbrush", refs=refs, fields=fields)
        methods = dict(random=dict(order=[9, 3, 5, 0, 7, 1, 8, 6, 10, 4, 11, 2]),
                       cover=dict(order=[11, 5, 7, 2, 0, 8, 4, 3, 6, 1, 10, 9]))
        cls.plan = dict(methods=methods, n=n, ordered_id_hash=digest(ids))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.b = _Builder(self.folder, self.record, self.plan, self.pairs, False)
        self.p = SimpleNamespace(query=self.query, shape=FULL_GRID)
        # Deliberately impossible full-bank state. The extension must never access it.
        parent = SimpleNamespace(_reduced_builder=self.b, raw={"merger": None})
        self.f = Fields(self.p, parent, {"a": None, "nn": None})

    def test_specs(self):
        self.assertEqual(len(set(arms())), 26)
        self.assertEqual(len(arms(cross=False)), 14)
        for arm in arms():
            self.assertEqual(needs(arm), ((), ()))
        for arm in ("ag_cover_32", "merger_random_4_32", "ag_cover_4_8", "ag"):
            with self.assertRaises(KeyError):
                needs(arm)

    def test_original_rows_and_actual_storage(self):
        for method in ("cover", "random"):
            ids = np.sort(self.plan["methods"][method]["order"][:4])
            h = self.b.host(f"merger_{method}_4")
            self.assertEqual(h.metadata["indices"], ids.tolist())
            rows = h.raw["merger"]
            expected = self.rows.reshape(12, 576, -1)[ids].flatten(0, 1)
            self.assertTrue(torch.equal(rows, expected))
            self.assertEqual(rows.untyped_storage().nbytes(), expected.nbytes)
            self.assertEqual(h.resident_bytes, rows.nbytes + 4608 + 6 * 8)
            loo = np.stack([self.pairs[i, ids[ids != i]].min(0) for i in ids])
            expected_window = local_stats(torch.from_numpy(loo), 3, FULL_GRID)
            self.assertTrue(torch.equal(h.raw["window3"], expected_window))
            self.assertFalse(torch.equal(expected_window, self.window))
            for field, stats in fit(loo[:, None, :]).items():
                for expected, value in zip(stats, h.stats[MERGER][field], strict=True):
                    np.testing.assert_array_equal(expected, value)
            ag = self.b.host(f"ag_{method}_4")
            self.assertIs(ag.raw["merger"], rows)
            self.assertEqual(set(ag.raw), {"merger"})
            self.assertEqual(ag.resident_bytes, rows.nbytes + 4 * 4)
            np.testing.assert_array_equal(ag.dist, np.sort(loo, axis=1)[:, -2])

    def test_factorial(self):
        obs = {}
        for variant in ("ag_32", "ag_cover_4", "ag_cover_4_32", "ag_cover_32_4"):
            host = self.b.host(variant)
            order, info = pick(self.f, variant, 72)
            independent, timing = host.pick(self.p, 72)
            np.testing.assert_array_equal(order, independent)
            self.assertEqual(info["r"], timing["r"])
            self.assertEqual(timing["bank_bytes"], host.raw["merger"].nbytes)
            self.assertEqual(info["bank_bytes"], 0 if info["search_reused"] else timing["bank_bytes"])
            obs[variant] = info
        self.assertEqual(len(self.b.banks), 2)
        self.assertEqual(len(self.f._reduced_cache[0]), 2)
        self.assertNotEqual(obs["ag_32"]["maps_sha"], obs["ag_cover_4"]["maps_sha"])
        for a, b in (("ag_32", "ag_cover_32_4"), ("ag_cover_4", "ag_cover_4_32")):
            self.assertEqual(obs[a]["maps_sha"], obs[b]["maps_sha"])
            self.assertTrue(obs[b]["search_reused"])
            self.assertNotEqual(obs[a]["r"], obs[b]["r"])
            self.assertNotEqual(obs[a]["risk_n"], obs[b]["risk_n"])
        for a, b in (("ag_32", "ag_cover_4_32"), ("ag_cover_4", "ag_cover_32_4")):
            np.testing.assert_array_equal(self.b.host(a).dist, self.b.host(b).dist)
            self.assertNotEqual(obs[a]["search_n"], obs[b]["search_n"])

    def test_quality_merger_and_timing(self):
        # A previous ag lookup cannot supply the neighbor indices for merger-only.
        pick(self.f, "ag_random_4", 72)
        arm = "merger_random_4"
        host = self.b.host(arm)
        order, info = pick(self.f, arm, 72)
        self.assertFalse(info["search_reused"])
        self.assertEqual(info["bank_bytes"], host.raw["merger"].nbytes + (4608 if info["branch"] == "B" else 0))
        for _ in range(2):
            fresh, timed = host.pick(self.p, 72)
            self.assertFalse(timed["search_reused"])
            np.testing.assert_array_equal(order, fresh)
            for field in ("signals", "branch", "action", "x", "steps", "bank_bytes", "bank_signature"):
                self.assertEqual(info[field], timed[field])

    def test_local_and_dual_branches(self):
        pairs = self.pairs * .1
        ii = np.arange(len(pairs))
        pairs[ii, ii] = 2
        builder = _Builder(self.folder, self.record, self.plan, pairs, False)
        bank = SimpleNamespace(_reduced_builder=builder)
        host = builder.host("merger_random_4")
        for branch, changes in (("B", 576), ("U", 10)):
            query = self.rows[:576].clone()
            query[:changes] = self.query[:changes]
            p = SimpleNamespace(query=query, shape=FULL_GRID)
            f = Fields(p, bank, {"a": None, "nn": None})
            order, quality = pick(f, "merger_random_4", 72)
            repeated, timing = host.pick(p, 72)
            np.testing.assert_array_equal(order, repeated)
            self.assertEqual(quality["branch"], branch)
            self.assertEqual(timing["branch"], branch)
            self.assertEqual(quality["bank_bytes"], timing["bank_bytes"])
            self.assertEqual(timing["bank_bytes"], host.raw["merger"].nbytes + (4608 if branch == "B" else 0))
            self.assertEqual(timing["steps"], 72 if branch == "B" else 139)

    def test_full_bank_and_cap(self):
        loo = self.pairs.min(1)
        full = SimpleNamespace(raw={"merger": self.rows, "window3": self.window},
                               stats={MERGER: fit(loo[:, None, :])},
                               dist=np.sort(loo, axis=1)[:, -2])
        for base, arm, aliases in (("ag", "ag_32", ["ag_cover_16", "ag_random_32_16", "ag_cover_16_32"]),
                                   (MERGER, "merger_32", ["merger_cover_16", "merger_random_16"])):
            expected, meta = route(Fields(self.p, full), base, 192)
            selected, info = pick(self.f, arm, 192)
            np.testing.assert_array_equal(selected, expected)
            for key, value in meta.items():
                self.assertEqual(value, info[key])
            for alias in aliases:
                self.assertIs(self.b.host(alias), self.b.host(arm))
                alternative, report = pick(self.f, alias, 192)
                np.testing.assert_array_equal(alternative, selected)
                self.assertTrue(report["route_reused"])
                self.assertEqual(report["bank_bytes"], 0)
                self.assertFalse(report["search_reduced"] or report["risk_reduced"])
                self.assertEqual((report["search_n"], report["risk_n"]), (12, 12))

    def test_bank_integrity(self):
        with self.assertRaises(AssertionError):
            _Builder(self.folder, self.record, dict(self.plan, ordered_id_hash="wrong"), self.pairs, False)
        refs = self.record["refs"][::-1]
        bad = dict(self.record, refs=[dict(x, visual_hash=y["visual_hash"])
                                     for x, y in zip(self.record["refs"], refs, strict=True)])
        with self.assertRaises(AssertionError):
            _Builder(self.folder, bad, self.plan, self.pairs, False).host("ag_random_4")
        with self.assertRaises(TypeError):
            pick(self.f, "ag_random_4", label=1)


if __name__ == "__main__":
    unittest.main()
