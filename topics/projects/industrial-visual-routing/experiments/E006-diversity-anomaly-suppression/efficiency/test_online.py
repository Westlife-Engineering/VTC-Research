"""CPU-only tests including ties, residual fallback, and both sides of each branch boundary."""
import unittest
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch
import routes
import cross_routes as old
import features6
import prefix
from online import similarities, nearest, residual_gram
from signals import (gate, decide, CP, SHORT, LONG, P24, P53, FO, FR, SIDE, LINEAR, LOW,
                     concentration, fields, fit, WIDTH)
from gatecheck import corrupt_tests, same_float, checked, read_oracle
from common_eff import U, R, X, ARM, ACTIONS, load, hashfile, ref, receipt


class Scope:
    def __init__(self):
        self.calls = []

    def segment(self, name):
        self.calls.append(name)
        return nullcontext()


class Gates(unittest.TestCase):
    def test_floats(self):
        for x in [float("nan"), float("inf"), -float("inf"), -0., np.nextafter(0., 1.)]:
            self.assertRaises(ValueError, same_float, x, 0., "not exact")

    def test_boundaries(self):
        below = lambda x: np.nextafter(x, -np.inf)
        self.assertEqual(gate(P24, {"mean4":1.2}), ("high", "X_RO_8_FO"))
        self.assertEqual(gate(P24, {"mean4":below(1.2)}), ("low", LOW))
        for a, name, t in [(P53,"TM0190",1.32), (SHORT,"PKB0131",1.255), (LONG,"PKB0131",1.255)]:
            self.assertEqual(gate(a, {name:t, "CP31":below(CP)}), ("B", SIDE))
            self.assertEqual(gate(a, {name:t, "CP31":CP}), ("U", FR if a == P53 else None))
        self.assertEqual(gate(P53, {"TM0190":below(1.32), "CP31":CP}), ("L", LINEAR))
        self.assertEqual(gate(P53, {"TM0190":0., "CP31":below(CP)}), ("L", LOW))
        self.assertEqual(gate(SHORT, {"PKB0131":below(1.255)}), ("L", LINEAR))
        self.assertEqual(gate(LONG, {"PKB0131":0., "MS0297":.75}), ("L", LOW))
        self.assertEqual(gate(LONG, {"PKB0131":0., "MS0297":below(.75)}), ("L", LINEAR))
        self.assertEqual([decide(SHORT, n) for n in (0,1)], [FO,FR])
        self.assertEqual([decide(LONG, n) for n in (3,4)], [FR,FO])
        self.assertEqual(concentration(np.zeros((1,4,576)))[0], 0.)
        np.testing.assert_array_equal(prefix.BETA[LINEAR], (.2*(np.arange(192)/191)).astype(np.float32))

    def test_production_scalar_path(self):
        # Compare B1 to the exact archived FP64 cues for all 110 + both development images.
        import common_eff as c
        gold = read_oracle()
        constants = load(checked("products.json"))
        n = 0
        for ph,d in [("test",d) for d in c.DS] + [("dev","KSDD2")]:
            name = ph if ph == "dev" else ph+"-"+d
            mx = np.load(R/"extension/adaptive/maps"/name/"input.npy", mmap_mode="r")
            import signals
            for i,s in enumerate(c.cohort(d,ph)[1]):
                if s["id"] not in gold:
                    continue
                stats = constants[d+"/"+s["category"]]["stats"]
                for a in ARM[1:]:
                    cur = fields(mx[i:i+1,:4], signals.coefficients(stats, a), a)
                    for k,v in cur.items():
                        same_float(v[0], gold[s["id"]]["signals"][k], k)
                n += 1
        self.assertEqual(n, 112 + len(load(checked("schedule.json"))["extra"]))

    def test_reject(self):
        gold = read_oracle()
        sid = load(checked("schedule.json"))["cohort"][0]
        g = gold[sid]
        endpoint = g["methods"][P53]["endpoint"]
        obj = dict(trace=deepcopy(endpoint), order=np.array(endpoint["selection_order"]),
                   swapped_position_hash="0"*64)
        self.assertEqual(len(corrupt_tests(obj,g,P53)), 2)


class Native(unittest.TestCase):
    def test_chunk_order(self):
        generator = torch.Generator().manual_seed(42)
        for tie in (True,False):
            normal = features6.normalize(torch.randn(4369, 16, generator=generator))
            query = features6.normalize(torch.randn(64, 16, generator=generator))
            if tie:
                normal[:] = query[0].clone()
            full, _, ids = features6.stable_neighbors(query, normal)
            a, parts = similarities(query, normal)
            kept = nearest(parts)
            self.assertTrue(torch.equal(a, full) and torch.equal(kept, ids[:, :10]))
            if tie:
                self.assertEqual(list(kept[0].numpy()), list(range(10)))
            self.assertTrue(torch.isfinite(residual_gram(query, normal, kept)).all())

    def compare(self, kind):
        rng = np.random.default_rng(42)
        x = torch.from_numpy(rng.normal(size=(576,32)).astype(np.float32))
        if kind == "ties":
            x[:] = 0
            x[:, 0] = 1.
        elif kind == "quantized":
            x = torch.round(x).sign()
        z = features6.normalize(x)
        gram = (z @ z.T).numpy()
        a = rng.random(576).astype(np.float32)
        gram2 = (torch.roll(z, 1, 0) @ torch.roll(z, 1, 0).T).numpy()
        if kind == "ties":
            a.fill(.0625)
        if kind == "quantized":
            a = np.round(a*5)/np.float32(5.)
        base, dist, anomaly = routes._image_scores(gram, a)
        rd = np.float32(1)-gram2
        args = base, dist, anomaly, rd, gram2
        expected = {}
        for name in ACTIONS:
            spec = prefix.SPECS[name]
            if name == SIDE:
                expected[name] = routes._trajectory(base,dist,a,k=192)[0]
            else:
                expected[name] = old._trajectory(gram,dist,a,a,lam=spec["lam"], beta=prefix.BETA[name],
                    c=spec["c"], residual_distance=rd if spec["d"]=="res" else None, residual_sim=gram2)[0]
            scope = Scope()
            order, r = prefix.select(LONG,name,args,scope)
            np.testing.assert_array_equal(order, expected[name])
            self.assertEqual(scope.calls, ["single"])
            self.assertEqual(r["tracks"], {name:192})
            tr = prefix.Track(name,*args)
            try:
                for k in (1, 41, 178, 191, 192):
                    np.testing.assert_array_equal(tr.advance(k), expected[name][:k])
                self.assertRaises(ValueError,tr.advance,192)
            finally:
                tr.close()
            self.assertRaises(ValueError,tr.advance,192)
        for method,k in WIDTH.items():
            scope = Scope()
            order,r = prefix.select(method,None,args,scope,trace=True)
            self.assertEqual(scope.calls,["dual_fr","dual_fo","dual_gate","continuation"])
            self.assertEqual(r["steps"],192+k)
            for name in (FR,FO):
                self.assertEqual(r["prefixes"][name], expected[name][:k].tolist())
                self.assertEqual(r["tracks"][name], 192 if r["action"]==name else k)
            self.assertEqual(len(set(expected[FR][:k])-set(expected[FO][:k])), r["x"])
            np.testing.assert_array_equal(order, expected[r["action"]])
        if kind == "ties":
            np.testing.assert_array_equal(expected[FO][:3], [0,2,4])

    def test_ties(self):
        self.compare("ties")

    def test_random(self):
        self.compare("random")

    def test_quantized(self):
        self.compare("quantized")


if __name__ == "__main__":
    assert not torch.cuda.is_initialized()
    unittest.main(verbosity=2)
