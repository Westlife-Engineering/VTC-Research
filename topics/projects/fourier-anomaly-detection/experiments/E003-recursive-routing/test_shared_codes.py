"""Synthetic CPU fixtures only. Reuse the previously frozen LF and J native kernels."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

from frontend import P61, fit
import shared_codes as r
import shared_code_verify as v
from test_code_router import output, plan


class SharedCodes(unittest.TestCase):
    def test_cross_image_exclusion_and_asymmetric_references(self):
        # Four images cross the 2048-row GEMM boundary. Equal image codes allow exact expectations.
        q = torch.eye(4).repeat_interleave(576, 0)
        ref = q.roll(576, 0)
        old = r.cross_loo(q, q, 4)
        self.assertTrue(torch.equal(old, r.support.pairwise(q, 4)))
        self.assertTrue(torch.all(old.amin(1) == 1))
        coded = r.cross_loo(q, ref, 4)
        self.assertTrue(torch.all(coded.amin(1) == 0))
        for i in range(4):
            self.assertTrue(torch.all(coded[i, i] == 2))
            self.assertTrue(torch.all(coded[i, (i+1) % 4] == 0))
            self.assertTrue(torch.all(coded[i, (i-1) % 4] == 1))
        ref[:576] = q[:576]
        self.assertTrue(torch.all(r.cross_loo(q, ref, 4)[3].amin(0) == 1))

    def test_fitted_support_witness(self):
        name = "MVTec/toothbrush"
        ids, book = plan(12)
        code = book["methods"]["raw8"]
        rng = np.random.default_rng(80)
        old = rng.random((12, 12, 576), dtype=np.float32)
        changed = rng.random(old.shape, dtype=np.float32)
        for pairs in (old, changed):
            pairs[np.arange(12), np.arange(12)] = 2
        normal = rng.random((12, 4, 576), dtype=np.float32)
        normal[:, 0] = old.min(1)
        backup = normal.copy()
        receipt = dict(files={"loo_pairs.npy": dict(sha="pair")}, refs=[dict(id=i) for i in ids],
                       loo_hash=r.sig(normal[:, 0]))
        folder = v.R/"bank"/name
        product = NS(folder=folder, receipt=receipt, normal=normal, normal_sha="normal",
                     n=12, stats={P61: fit(normal)})
        with patch.object(r, "sha", return_value="pair"), patch.object(np, "load", return_value=old), \
             patch.object(r.support, "pairwise", return_value=torch.from_numpy(old)), \
             patch.object(r, "cross_loo", return_value=torch.from_numpy(changed)):
            fits, proof, payload = r.certify(None, None, product)
        self.assertTrue(np.array_equal(normal, backup))
        self.assertFalse(np.array_equal(fits[0]["mad"][0], fits[1]["mad"][0]))
        proof.update(n=12, ids=r.digest(ids), stamp="test", raw_sha=code["raw_sha"],
                     packed_sha=code["packed_sha"], decoded_sha=code["decoded_sha"])
        event = dict(proof=proof, loo8=payload, bf16_upload=code["raw_bytes"], code_upload=code["bytes"],
                     unit_bytes=2*code["decoded_bytes"], decoded_audit_download=code["decoded_bytes"],
                     pair_download=2*old.nbytes)
        hashes = {"verified.json": "test", "normal.npy": "normal", "loo_pairs.npy": "pair"}
        with patch.object(v, "sha", side_effect=lambda path: hashes[path.name]), \
             patch.object(v, "get", side_effect=lambda path: receipt if path.name == "verified.json"
                          else {"products": {name: "normal"}}), \
             patch.object(np, "load", side_effect=lambda path, **kw: old if path.name == "loo_pairs.npy" else normal):
            fitted, seal, _ = v.cold_start(name, event, code)
            self.assertEqual(seal, r.digest(proof))
            self.assertEqual(list(map(r.parameters, fits)), list(map(r.parameters, fitted)))
            for key in ("pair0_sha", "normal8_sha", "fit8", "ids", "packed_sha"):
                with self.subTest(key=key), self.assertRaises(AssertionError):
                    v.cold_start(name, dict(event, proof=dict(proof, **{key: "bad"})), code)
            with self.assertRaises(AssertionError):
                v.cold_start(name, dict(event, loo8=r.payload(normal[:, 0])), code)

    def test_load_and_cut(self):
        for n in (12, 32):
            unit = n*576*3584
            for a in r.ALL:
                self.assertEqual(r.needs(a), r.lc.needs(r.PARENT))
                for branch in ("L", "H"):
                    c = r.logical(n, a, branch)
                    self.assertEqual(c["logical_bytes"]-c["logical_middle"],
                                     unit*(1 if a == r.BOTH else 2 if a == r.CHECK or
                                           (a == r.CHECK_RAW8 and branch == "H") else 3))
                    self.assertEqual(c["logical_fit"], 80)
        with self.assertRaises(KeyError):
            r.needs("unknown")
        d = np.zeros((4, 576), np.float32)
        fitted = dict(layers=(np.zeros((1, 4, 1)), np.ones((1, 4, 1))),
                      mad=(np.array([-1.255*1.4826]), np.array([1.])))
        self.assertEqual(v.classify(d, fitted), r.lc.classify(r.PARENT, d, fitted))
        self.assertEqual(v.classify(d, fitted)[0], "H")
        with self.assertRaises(AssertionError):
            v.decode(r.payload(np.array([-1], np.float32)), (1,))

    def test_action_crosses_and_gates(self):
        # Real searches with smaller feature width. Force each gate decision using only support maps.
        gen = torch.Generator().manual_seed(80)
        rng = np.random.default_rng(180)
        ids, book = plan(12)
        code = book["methods"]["raw8"]
        raw = torch.randn((12*576, 17), generator=gen).bfloat16()
        units = r.lp.unit_rows(raw), r.lp.unit_rows(torch.randn(raw.shape, generator=gen))
        qraw = torch.randn((576, 17), generator=gen).bfloat16()
        q = r.lp.unit_rows(qraw)
        a0, parts = r.lp._similarities(q, units[0])
        old = r.lp._nearest(parts).contiguous()
        residual = r.lp._residual_gram(q, units[0], old).numpy()
        a8, parts = r.lp._similarities(q, units[1])
        new = r.lp._nearest(parts).contiguous()
        other = r.lp._residual_gram(q, units[1], new).numpy()
        self.assertFalse(torch.equal(old, new))
        self.assertFalse(torch.equal(a0, a8))
        before = np.full((4, 576), .5, np.float32)
        before[0] = a0.numpy()
        gram = (q @ q.T).numpy()
        lf = r.choose("L", before[0], gram, residual)
        j = r.choose("H", before[0], gram, None)
        middle = .45+.1*rng.random((12, 4, 576), dtype=np.float32)
        lo = .9+.01*rng.random((12, 576), dtype=np.float32)
        hi = .01*rng.random(lo.shape, dtype=np.float32)
        normals = {"L": r.swap(middle, lo), "H": r.swap(middle, hi)}
        for b0, b8 in (("L", "L"), ("L", "H"), ("H", "L"), ("H", "H")):
            fits = r.fit(normals[b0]), r.fit(normals[b8])
            bank = NS(n=12, normal=normals[b0], stats={P61: fit(normals[b0])})
            f = NS(query=q, p=NS(query=qraw), bank=bank, normal=units[0], indices=old, a=a0,
                   residual=residual, maps=before, gram=gram, saved={}, transferred=0)
            base = r.lp.original(f, 192)
            self.assertEqual(base["common"]["branch"], b0)
            common = base["common"]
            original = output(r.PARENT, base["order"], common)
            if b0 == "L":
                anchor_order = r.choose("L", before[0], gram, other)
                info = dict(common, **r._residual(q, units[1], new)[1],
                            full_nn=r.sha_tensor(old), full_fallback=r.cr.dr.directions(q, units[0], old)[1],
                            full_residual_sha=r.sig(residual), index_mode="raw8", center_mode="raw8",
                            **{key: code[key] for key in ("packed_sha", "raw_sha", "decoded_sha")})
            else:
                anchor_order, info = j, common
            basis = {r.PARENT: original, r.ANCHOR: output(r.ANCHOR, anchor_order, info),
                     v.MERGER: output(v.MERGER, lf, dict(maps_sha=r.sig(before[0]))),
                     v.P61: output(v.P61, lf, dict(maps_sha=r.sig(before))),
                     v.LOW: output(v.LOW, lf, {}),
                     v.HIGH: output(v.HIGH, j, dict(maps_sha=r.sig(before[0]), gram_sha=r.sig(gram)))}
            with patch.object(r, "WIDTH", 17), patch.object(r, "_banks", return_value=(
                    units, fits, "proof", None)) as loader:
                group = {a: output(a, *r.pick(f, a)) for a in r.ALL}
                self.assertEqual(loader.call_count, 1)
                del f._r80
                f.saved = dict(a=a0, nn=old, layer8=a0, layer16=a0, layer24=a0, similarity=a0)
                cached = {a: output(a, *r.pick(f, a)) for a in r.ARMS}
                self.assertEqual(loader.call_count, 2)
            stats = v.check(group, basis, fits, "proof", code)
            self.assertEqual(stats["flip_11"], int(b0 != b8))
            self.assertEqual(stats, v.check(cached, basis, fits, "proof", code))
            self.assertEqual(cached[r.ACTION]["shared"]["cached_field_upload"], v.CACHE_BYTES)
            for a in r.ALL:
                g, anomaly, center = r.RULE[a]
                branch = b8 if g else b0
                mat = (other if center else residual) if branch == "L" else None
                expected = r.choose(branch, (a8 if anomaly else a0).numpy(), gram, mat)
                self.assertEqual(group[a]["order"], expected.tolist())
            for arm, key in ((r.ACTION, "merger_sha"), (r.GATE, "gate_merger_sha"),
                             (r.A_ONLY, "nn_sha"), (r.BOTH, "support_sha"), (r.ACTION, "middle_sha"),
                             (r.CHECK_RAW8, "score"), (r.CHECK, "signals")):
                bad = deepcopy(group)
                bad[arm][key] = "wrong"
                with self.subTest(arm=arm, key=key), self.assertRaises(AssertionError):
                    v.check(bad, basis, fits, "proof", code)


if __name__ == "__main__":
    unittest.main()
