"""R93 synthetic CPU tests. No run assets, images or pretrained weights are used."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from control import digest
from runio import sha_tensor
import survivor as s
import survivor_verify as v
import tracks


F = np.float32
N = 576


def fake(maps, support):
    def layer(i):
        return torch.from_numpy(maps[{8: 1, 24: 3}[i]])

    return SimpleNamespace(
        a=torch.from_numpy(maps[0]), gram=np.eye(N, dtype=F), residual=np.eye(N, dtype=F),
        indices=torch.arange(N*10).reshape(N, 10), layer=layer,
        bank=SimpleNamespace(n=len(support), normal=support, name="synthetic/x"),
        p=SimpleNamespace(blocks={}, query=torch.ones((N, 2), dtype=torch.bfloat16)))


class Selector(unittest.TestCase):
    def test_native_oracle_and_half(self):
        rng = np.random.default_rng(93)
        for tied in (False, True):
            def field(shape):
                if tied:
                    return rng.integers(0, 9, size=shape).astype(F)/F(8)
                return rng.random(shape, dtype=F)

            g, a, r = field((N, N)), field((N,)), field((N, N))
            for x in (g, a, r):
                x.flags.writeable = False
            for p in (1/33, 4/13, .5, 17/33, 1.):
                with self.subTest(tied=tied, p=p):
                    order = s.select(g, a, r, p, verify=True)
                    self.assertEqual(order.dtype, np.int64)
                    np.testing.assert_array_equal(s.select(g, a, r, p, 2), order[:2])
                    if p == .5:
                        old, _ = tracks.select(tracks.LOW_FIXED, 192, g, a, r, schedule="off")
                        np.testing.assert_array_equal(order, old)

    def test_directed_constant_fallback_unclipped_and_all_ties(self):
        g = np.ones((N, N), F)
        r = g.copy()
        a = np.zeros(N, F)
        np.testing.assert_array_equal(s.select(g, a, r, 1, N), np.arange(N))
        g[:, 13] = 0
        g[13, 13] = 1
        g[13, 0] = np.nextafter(F(1), F(2))
        self.assertEqual(s.select(g, a, r, .5, 3, verify=True).tolist(), [13, 1, 2])
        a[0] = .125
        self.assertEqual(s.select(g, a, r, .5, 1)[0], 13)
        self.assertEqual(s.select(g, a, r, 1/33, 1)[0], 0)

    def test_rejections(self):
        g = np.eye(N, dtype=F)
        a = np.ones(N, F)
        for p in (0, -1., 1.1, np.inf, np.nan, True, "0.5"):
            with self.assertRaises(ValueError):
                s.select(g, a, g, p)
        for k in (0, N+1, 1.2, np.bool_(False)):
            with self.assertRaises((TypeError, ValueError)):
                s.select(g, a, g, .5, k)
        for inputs in ((g, a[:-1], g), (g, -a, g), (g, a, g.T), (g, a.astype(float), g),
                       (g[:-1], a, g), (g, a, g*np.nan)):
            with self.assertRaises(ValueError):
                s.select(*inputs, .5)

    def test_metrics_ties_tail_and_precision(self):
        d = np.zeros((4, N), F)
        d[0, :2] = 1
        d[1, 0], d[3, 0] = 2.**-25, 2.**-26
        score = 1+2.**-25+2.**-26
        self.assertEqual(s.metrics(d).tolist(), [score, score+1, 1])
        support = np.stack([d, d, d*F(.5), d*F(1.25)])
        np.testing.assert_array_equal(s.metrics(support), [v.values(x) for x in support])
        d[2] = np.nan
        support[:, 2] = np.nan
        field = fake(d, support)
        field.p.query = None
        with patch.object(s, "assignment", side_effect=AssertionError("control leaked")):
            for arm in s.REAL:
                num, den, _, ties, _, _ = s._weight(field, arm, d[0])
                self.assertEqual((num, den, ties), (4, 5, 2))
            field.bank.normal = support*F(0)
            self.assertEqual(s._weight(field, s.REAL[0], d[0])[:2], (1, 5))
            field.bank.normal = support
            self.assertEqual(s._weight(field, s.REAL[2], d[0]*F(0))[:2], (5, 5))

    def test_isolation(self):
        self.assertEqual(s.needs(s.REAL[0]), ((8, 24), ("merger", "layer8", "layer24")))
        d = np.zeros((4, N), F)
        f = fake(d, np.stack([d]*12))
        f.layer = None
        f.p.blocks = {8: None, 24: None}
        with patch.object(s, "assignment", side_effect=AssertionError("unexpected lookup")):
            f.p.query = None
            self.assertEqual(s.pick(f, s.REAL[2])[1]["p"], 1)
            f.bank.normal = None
            self.assertEqual(s.pick(f, s.HALF)[1]["p"], .5)
        f.p.query = torch.ones(N)
        lookup = {f.bank.name: {sha_tensor(f.p.query): [1, 9, 13]}}
        with patch.object(s, "assignment", return_value=lookup):
            for arm, num in zip(s.PERM, [1, 9, 13], strict=True):
                self.assertEqual(s.needs(arm), ((), ("merger",)))
                _, info = s.pick(f, arm)
                self.assertEqual(info["p"], num/13)
                self.assertIsNone(info["support_sha"])
                self.assertIsNone(info["value"])
            lookup[f.bank.name][sha_tensor(f.p.query)][0] = 14
            with self.assertRaises(ValueError):
                s.pick(f, s.PERM[0])


class Evidence(unittest.TestCase):
    def test_permutation(self):
        q, links, table = {}, [], {}
        rng = np.random.default_rng(42)
        for product in ("M/X", "V/Y"):
            table[product] = {}
            for role in ("A", "calibration"):
                ids = [product+role+str(i) for i in range(6)]
                for sid in reversed(ids):
                    q[sid] = dict(id=sid, key=product, role=role, visual=digest(sid), n=12)
                for i, j in enumerate(rng.permutation(6).tolist()):
                    vis = digest(ids[i])
                    table[product][vis] = [j+1, 7, 12-j]
                    links.append(dict(id=ids[i], product=product, role=role, visual=vis,
                                      numerators=[i+1, 7, 12-i], donor=ids[j],
                                      donor_visual=digest(ids[j]), assigned=[j+1, 7, 12-j]))
        self.assertEqual(set(v.pairing(q, iter(links), table)), set(q))
        for key, value in (("role", "calibration"), ("donor", "wrong"), ("assigned", [1, 1, 1]),
                           ("numerators", [1, 2, 3])):
            bad = deepcopy(links)
            bad[0][key] = value
            with self.assertRaises(AssertionError):
                v.pairing(q, iter(bad), table)

    def test_evidence_mutations(self):
        d = np.random.default_rng(42).random((4, N), dtype=F)
        support = np.stack([d]*12)
        f = fake(d, support)
        visual = sha_tensor(f.p.query)
        link = dict(visual=visual, assigned=[1, 13, 3], numerators=[13]*3)
        prompt = dict(visual_hash=visual, ids_hash="ids", position_hash_full="pos", mask_hash="mask",
                      n=N, text_rows=37, grid=[24, 24])
        evidence = dict(id="a", sha256="image", role="A", k=192, yes=0., no=0., score=0.,
                        position_hash="small", defect=None, hit=None, coverage=None, **prompt)
        group = {}
        with patch.object(s, "assignment", return_value={f.bank.name: {visual: link["assigned"]}}):
            for arm in s.ARMS:
                order, info = s.pick(f, arm)
                group[arm] = dict(arm=arm, order=order.tolist(), selected=np.sort(order).tolist(),
                                  **info, **evidence)
        first = group[s.HALF]
        witness = dict(signature=digest(prompt), nearest=first["nearest_sha"], visual=visual,
                       n=12, maps=v._signature(d))
        base = dict(first, branch="L", signals={}, maps_sha=witness["maps"])
        basis = {a: dict(base, arm=a) for a in (v.PARENT, v.OFF, v.P61, v.MERGER)}
        basis[v.MERGER]["maps_sha"] = first["merger_sha"]
        args = basis, witness, d, s.metrics(support), link
        v.verify(group, *args)
        for key, value in (("nearest_sha", "bad"), ("p_num", 8), ("support_ties", 0),
                           ("value", 0), ("maps_sha", "bad"), ("nn_sha", "bad"),
                           ("order", group[s.REAL[0]]["order"][::-1])):
            bad = deepcopy(group)
            bad[s.REAL[0]][key] = value
            with self.assertRaises(AssertionError):
                v.verify(bad, *args)


if __name__ == "__main__":
    unittest.main()
