"""R14 CPU synthetic tests. No real queries, banks, predictions or model loads."""

import base64
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from safetensors.torch import save_file
import torch

import compact_action as ca
from control import R, digest
from frontend import Fields, FULL_GRID, native, normalize, unit_rows
import reduced
from refs import plan
from route_arms import LOW_FIXED, UP_BASE, pick as route, row_signature
from runio import sha_tensor


class CompactActionTest(unittest.TestCase):
    def product(self, n):
        tmp = tempfile.TemporaryDirectory(dir=R / "tmp")
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        rng = np.random.default_rng(n)
        ids = [f"synthetic/{n}/normal-{i}" for i in range(n)]
        pairs = rng.random((n, n, 576), dtype=np.float32)
        pairs[np.arange(n), np.arange(n)] = 2
        order = plan(pairs, ids, "random", seed=42).tolist()
        rows = torch.from_numpy(rng.normal(size=(n * 576, 8))).bfloat16()
        query = torch.from_numpy(rng.normal(size=(576, 8))).bfloat16()
        # One query has eleven tied nearest neighbors in the 8-image subbank.
        start = min(order[:8]) * 576
        rows[start:start + 11] = query[0]
        refs = [dict(id=i, visual_hash=sha_tensor(chunk))
                for i, chunk in zip(ids, rows.split(576), strict=True)]
        fields = dict(merger=dict(shape=list(rows.shape), sha=sha_tensor(rows)))
        record = dict(product=f"synthetic/{n}", fields=fields, refs=refs)
        save_file({"merger": rows}, str(folder / "bank.safetensors"))
        methods = dict(random=dict(order=order), cover=dict(order=order[::-1]))
        spec = dict(n=n, ordered_id_hash=digest(ids), methods=methods)
        source = reduced._Builder(folder, record, spec, pairs, False)
        bank = SimpleNamespace(_compact_builder=ca._Builder(source), raw={"merger": None})
        p = SimpleNamespace(query=query, shape=FULL_GRID)
        return source, rows, Fields(p, bank, {"a": None, "nn": None})

    def test_specs(self):
        self.assertEqual(ca.ARMS, ["a14_r8_l", "a14_r8_h", "a14_r16_l", "a14_r16_h"])
        self.assertEqual(ca.CHECKS, ["a14_r32_l", "a14_r32_h"])
        for arm in ca.ARMS + ca.CHECKS:
            cap, action = ca.SPECS[arm]
            self.assertEqual(cap, int(arm.split("_")[1][1:]))
            self.assertEqual(action, "X_RO_2_FO" if arm.endswith("_l") else "X_OO_8_FO")
            self.assertEqual(ca.needs(arm), ((), ()))
        with self.assertRaises(KeyError):
            ca.needs("a14_r4_h")
        with self.assertRaises(TypeError):
            ca.pick(None, ca.ARMS[0], label=1)

    def test_actual_slices_and_ag_projection(self):
        source, rows, f = self.product(32)
        builder = f.bank._compact_builder
        for cap in (8, 16, 32):
            ids = sorted(builder.order[:cap])
            l = builder.host(f"a14_r{cap}_l")
            h = builder.host(f"a14_r{cap}_h")
            self.assertIs(l.raw["merger"], h.raw["merger"])
            self.assertEqual(l.signature, h.signature)
            actual = l.raw["merger"]
            expected = rows.reshape(32, 576, 8)[ids].flatten(0, 1)
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(actual.untyped_storage().nbytes(), expected.nbytes)
            self.assertEqual(l.resident_bytes, expected.nbytes)
            self.assertEqual(set(l.raw), {"merger"})
            self.assertEqual(l.metadata["statistic_bytes"], 0)
            self.assertFalse(any(hasattr(l, key) for key in ("stats", "dist", "pairs", "source")))
        self.assertEqual(source.maps, {})
        self.assertEqual(source.hosts, {})
        for cap in (8, 16, 32):
            ag = source.host("ag_32" if cap == 32 else f"ag_random_{cap}")
            host = builder.host(f"a14_r{cap}_l")
            self.assertEqual(ca.project(ag.metadata), host.metadata)
            self.assertEqual(digest(ca.project(ag.metadata)), host.signature)

    def test_stable_ten_residual_and_shared_query(self):
        source, rows, f = self.product(12)
        bank = f.bank._compact_builder
        ids = sorted(bank.order[:8])
        q = normalize(f.p.query)
        raw = rows.reshape(12, 576, 8)[ids].flatten(0, 1)
        normal = unit_rows(raw)
        # Independent full stable sort of the clamped FP32 distance matrix.
        sims = torch.cat([q @ b.T for b in normal.split(2048)], dim=1)
        distance = 1. - sims.clamp(-1, 1)
        a = distance.amin(1).numpy()
        nn = torch.argsort(distance, dim=1, stable=True)[:, :10]
        self.assertEqual(nn[0].tolist(), list(range(10)))
        mean = torch.zeros_like(q)
        for j in range(10):
            mean.add_(normal[nn[:, j]])
        residual = q - mean / 10
        norm = torch.linalg.vector_norm(residual, dim=1, keepdim=True)
        direction = torch.where(norm < 1.e-8, q, residual / norm.clamp_min(1.e-8))
        residual_gram = (direction @ direction.T).numpy()
        gram = (q @ q.T).numpy()
        for arm in ca.ARMS[:2]:
            host = bank.host(arm)
            order, info = ca.pick(f, arm)
            low = host.action == LOW_FIXED
            ideal, expected = native.select(host.action, FULL_GRID, 192, gram, a,
                                            residual_gram if low else None)
            np.testing.assert_array_equal(ideal, order)
            for name, value in expected.items():
                self.assertEqual(info[name], value)
            self.assertEqual(info["branch"], "single")
            self.assertEqual(info["maps_sha"], row_signature(a))
            self.assertEqual(info["search_reused"], not low)
            self.assertFalse(info["route_reused"])
            self.assertEqual(info["bank_bytes"], raw.nbytes if low else 0)
            if low:
                np.testing.assert_array_equal(ca.decode_a(info), a)
                self.assertEqual(len(info["a_b64"]), 3072)
            else:
                self.assertNotIn("a_b64", info)
            online, fresh = host.pick(f.p)
            np.testing.assert_array_equal(order, online)
            self.assertFalse(fresh["search_reused"])
            self.assertEqual(fresh["bank_bytes"], raw.nbytes)
            self.assertNotIn("maps_sha", fresh)
            self.assertNotIn("a_b64", fresh)
            self.assertEqual(fresh["bank_signature"], info["bank_signature"])
        ag = source.host("ag_random_8")
        self.assertEqual(info["maps_sha"], row_signature(Fields(f.p, ag).a.numpy()))
        self.assertEqual(f.saved, {"a": None, "nn": None})
        self.assertEqual(f.transferred, 0)

    def test_identity_truncation_and_deduplication(self):
        _, rows, f = self.product(12)
        full = Fields(f.p, SimpleNamespace(raw={"merger": rows}))
        for new, control in zip(ca.ARMS[2:], ca.CHECKS, strict=True):
            action = ca.SPECS[control][1]
            original, expected = route(full, action, 72)
            partial, measured = ca.pick(f, new, 72)
            order, info = ca.pick(f, control, 72)
            np.testing.assert_array_equal(order, original)
            np.testing.assert_array_equal(partial, original)
            self.assertEqual(info["search_n"], 12)
            self.assertEqual(info["maps_sha"], row_signature(full.a.numpy()))
            self.assertEqual(measured["bank_signature"], info["bank_signature"])
            self.assertTrue(info["route_reused"] and info["search_reused"])
            self.assertEqual(info["bank_bytes"], 0)
            for key, value in expected.items():
                self.assertEqual(info[key], value)
        self.assertEqual(len(f.bank._compact_builder.source.banks), 1)

    def test_high_first_and_query_isolation(self):
        _, _, f = self.product(12)
        for query in (f.p.query, f.p.query.flip(0)):
            p = SimpleNamespace(query=query, shape=FULL_GRID)
            x = Fields(p, f.bank)
            for arm in reversed(ca.ARMS[:2]):
                result, info = ca.pick(x, arm, 72)
                self.assertFalse(info["search_reused"] or info["route_reused"])
                self.assertGreater(info["bank_bytes"], 0)
                host = f.bank._compact_builder.host(arm)
                direct = Fields(p, host)
                chosen, _ = route(direct, host.action, 72)
                np.testing.assert_array_equal(result, chosen)
                self.assertEqual("nn" in direct.saved, host.action == LOW_FIXED)
                self.assertEqual(info["maps_sha"], row_signature(direct.a.numpy()))
            _, other_budget = ca.pick(x, "a14_r8_h", 192)
            self.assertFalse(other_budget["route_reused"])
            self.assertTrue(other_budget["search_reused"])

    def test_no_access_to_omitted_rows_and_reject_drift(self):
        source, _, f = self.product(32)
        builder = f.bank._compact_builder
        omitted = builder.order[-1]
        source.record["refs"][omitted]["visual_hash"] = "wrong"
        builder.host("a14_r16_l")
        with self.assertRaises(AssertionError):
            builder.host("a14_r32_h")
        source.record["refs"][builder.order[0]]["visual_hash"] = "wrong"
        with self.assertRaises(AssertionError):
            builder.host("a14_r8_h")
        source.plan["methods"]["random"]["order"].reverse()
        with self.assertRaises(AssertionError):
            ca._Builder(source)

    def test_map_encoding_failures(self):
        x = np.arange(576, dtype=np.float32) / 576
        info = dict(action=LOW_FIXED, maps_sha=row_signature(x),
                    a_b64=base64.b64encode(x.tobytes()).decode("ascii"))
        np.testing.assert_array_equal(ca.decode_a(info), x)
        for bad in (dict(info, action=UP_BASE), dict(info, maps_sha="broken"),
                    dict(info, a_b64=info["a_b64"][:-4]), dict(info, a_b64="!")):
            with self.assertRaises(ValueError):
                ca.decode_a(bad)
        x[33] = np.nan
        with self.assertRaises(ValueError):
            ca.decode_a(dict(info, maps_sha=row_signature(x),
                             a_b64=base64.b64encode(x.tobytes()).decode("ascii")))


if __name__ == "__main__":
    unittest.main()
