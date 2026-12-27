"""CPU synthetic checks for the R69 support, physical selector and verifier."""
import copy
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

import affine_gate as ag
from frontend import Fields
import simple_medoid as r
import simple_medoid_verify as v
import test_medoid_router as fixtures


def rule(center, spread):
    return dict(median=center, spread=spread, high=1,
                cut=center + 1.255*1.4826*spread)


def bank(case, n=12):
    prod, desc, full, paths, _, _ = fixtures.MedoidTest.setup_bank(case, n)
    prod.normal = np.zeros((n, 4, 576), np.float32)
    prod.dist = np.zeros(n, np.float32)
    prod.stats = {"legacy": {"key": (np.zeros(1), np.ones(1))}}
    # Separate thresholds at a common centre to force LF and UB on one query.
    stats = dict(n=n, normal=r.digest("typical"),
                 rules=dict(uen=dict(mad=rule(0., 100.), pair=rule(0., 1.e-8))))
    path = paths["D22", "out/summary.json"].with_name("g66.json")
    path.write_text(json.dumps({prod.name: dict(typical=stats)}))
    paths["G66", "out/fits.json"] = path
    lock = patch.object(r, "path_for", side_effect=lambda tag, key: paths[tag, key])
    lock.start()
    case.addCleanup(lock.stop)
    return prod, desc, full, path


class Simple(unittest.TestCase):
    def test_order_and_exact_boundary(self):
        x = np.zeros((4, 576), dtype=np.float32)
        x[0, :2] = 1
        x[1, :2] = 2.**-26
        self.assertEqual(r.classify(x, 2. + 2.**-25)[0], "H")
        rng = np.random.default_rng(40)
        for sample in (x, np.zeros_like(x), np.full_like(x, 2.), rng.random(x.shape, dtype=np.float32)):
            y = float(ag.pools(sample[None], [.1, 7., 9.])["r60_uen"][0])
            for cut in (y/8., np.nextafter(y/8., np.inf), np.nextafter(y/8., -np.inf)):
                b, a, signals = r.classify(sample, cut)
                self.assertEqual(signals, dict(pool=y, cut=cut*8.))
                self.assertEqual((b, a), ("H", "X_OO_8_FO") if y >= cut*8. else ("L", "X_RO_2_FO"))
        for bad in (x.T, x.astype(float), np.full_like(x, np.nan), np.full_like(x, 3.)):
            with self.assertRaises(ValueError):
                r.classify(bad, 2.)
        with self.assertRaises(KeyError):
            r.needs(r.GATES[0])

    def test_resident_and_integrity(self):
        prod, desc, _, path = bank(self, 32)
        self.assertEqual(r.needs(r.ARMS[0]), (r.base.TAP, ("merger",)))
        with patch.object(r.base, "Product", return_value=prod):
            first = r.preload(prod.name, r.ARMS[1], pin=False)
        self.assertEqual(first.metadata["fits_sha"], r.base.sha(path))
        self.assertEqual(first.metadata["bank_signature"], r.base.bank_signature(desc))
        self.assertEqual(first.metadata["statistic_bytes"], 8)
        self.assertFalse(hasattr(first, "fit") or hasattr(first, "product"))
        self.assertEqual(set(prod._r69_support["cuts"]), {r.ARMS[1]})
        assert isinstance(first.cut, np.float64)
        cold = first.metadata["cold"]
        self.assertEqual(cold["legacy_stats"], 16)
        self.assertEqual(cold["fits_json"], path.stat().st_size)
        self.assertEqual(cold["mapped_middle"], cold["gathered_middle"]*4)
        self.assertEqual(first.new_statistic_bytes, 8 + cold["gathered_middle"])
        self.assertEqual(first.resident_bytes, first.new_statistic_bytes + cold["merger"])
        data = path.read_bytes()
        path.write_bytes(data + b" ")
        with self.assertRaises(AssertionError):
            r._Host(prod, r.ARMS[0])
        path.write_bytes(data)
        second = r._Host(prod, r.ARMS[0])
        self.assertIs(first.raw, second.raw)
        self.assertEqual(second.new_statistic_bytes, 8)
        self.assertEqual(r._Host(prod, r.ARMS[1]).new_statistic_bytes, 0)
        self.assertNotEqual(second.metadata["fit_sha"], first.metadata["fit_sha"])
        bad = json.loads(data)
        bad[prod.name]["typical"]["rules"]["uen"]["mad"]["cut"] += 1.
        path.write_text(json.dumps(bad))
        with self.assertRaises(AssertionError):
            r._cut(prod, r.ARMS[0])

    def test_two_physical_routes(self):
        prod, _, full, _ = bank(self)
        gen = torch.Generator().manual_seed(92)
        p = NS(query=torch.randn((576, 16), generator=gen).bfloat16(), shape=(24, 24),
               inverse=torch.randperm(576, generator=gen),
               blocks={t: torch.randn((2304, 8), generator=gen).bfloat16() for t in r.base.TAP})
        ref = Fields(p, prod)
        fields = [ref.a]
        for t, name in zip(r.base.TAP, r.base.mem.FIELDS, strict=True):
            short = fixtures.compact(full[name].view(12, 2304, 8), "typical")[0].view(-1, 8)
            query = p.blocks[t].view(576, 4, 8)[p.inverse].reshape(-1, 8)
            fields.append(r.base.patch_scores(query, short, 576)[0])
        maps = torch.stack(fields).numpy()
        y = float(ag.pools(maps[None], [2., 1., .5])["r60_uen"][0])
        prod._r69_hosts = {a: r._Host(prod, a) for a in r.ARMS}
        with patch.object(r, "path_for", side_effect=AssertionError("G66 in request")), \
                patch.object(r.base, "path_for", side_effect=AssertionError("D22 in request")), \
                patch.object(r.base, "patch_scores", wraps=r.base.patch_scores) as search:
            for arm, action in zip(r.ARMS, ("X_RO_2_FO", "X_OO_8_FO"), strict=True):
                order, info = r.pick(NS(bank=prod, p=p), arm)
                self.assertEqual(info["maps_sha"], r.base.row_signature(maps))
                self.assertEqual(info["gram_sha"], r.base.row_signature(ref.gram))
                self.assertEqual(info["merger_sha"], r.base.row_signature(maps[0]))
                self.assertEqual(info["signals"]["pool"], y)
                self.assertEqual(info["action"], action)
                self.assertEqual(info["bank_bytes"], info["resident_bytes"] - 8)
                self.assertEqual(info["residual_used"], arm == r.ARMS[0])
                residual = ref.residual if arm == r.ARMS[0] else None
                target = r.base.native.select(action, p.shape, 192, ref.gram, maps[0], residual)[0]
                np.testing.assert_array_equal(order, target)
                actual, timed = prod._r69_hosts[arm].pick(p)
                np.testing.assert_array_equal(actual, target)
                self.assertEqual(timed, {k: x for k, x in info.items() if k not in
                                         ("maps_sha", "merger_sha", "gram_sha", "cold")})
            self.assertEqual(search.call_count, 12)


def evidence():
    desc = dict(price=v.price(12), bank_signature="typical", fits_sha="file", cold={},
                fits=dict(zip(v.EXPECTED, ("mad", "pair"))), cuts=dict(zip(v.EXPECTED, (16., 8.))))
    group, basis = {}, {}
    for a, gate in zip(r.ARMS, v.EXPECTED, strict=True):
        low = gate == v.EXPECTED[0]
        action = "X_RO_2_FO" if low else "X_OO_8_FO"
        row = dict.fromkeys(v.KEY, 1)
        row.update(arm=gate, k=192, steps=192, x=None, order=[action], selected=[action],
                   action=action, branch="L" if low else "H", maps_sha="four",
                   signals=dict(pool=8., cut=desc["cuts"][gate]))
        basis[gate] = row
        group[a] = dict(copy.deepcopy(row), **desc["price"], arm=a, readout_arm=a, gate_arm=gate,
                        gram_sha="g", merger_sha="m", bank_signature="typical", fits_sha="file",
                        fit_sha=desc["fits"][gate], cold=dict(legacy_stats=16), tracks={action: 192},
                        residual_used=low, dual=False, local_used=False)
    basis[v.BASE] = dict(group[r.ARMS[0]], arm=v.BASE)
    basis[v.FULL] = dict(group[r.ARMS[0]], arm=v.FULL, maps_sha="full")
    return group, basis, desc


class Verification(unittest.TestCase):
    def test_reject_drift(self):
        for n in (12, 32):
            price = v.price(n)
            self.assertEqual(price["resident_bytes"], n*576*2*(3584 + 3*1280) + 8)
        group, basis, desc = evidence()
        self.assertEqual(v.check(group, basis, desc)[r.ARMS[1]]["switched_from_mad"], 1)
        for key in ("maps_sha", "gram_sha", "merger_sha", "fit_sha", "fits_sha", "bank_bytes",
                    "bank_signature", "selected", "order", "score", "position_hash", "action", "branch",
                    "resident_bytes", "tracks", "residual_used", "signals"):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                group, basis, desc = evidence()
                group[r.ARMS[1]][key] = "drift"
                v.check(group, basis, desc)
        group, basis, desc = evidence()
        group[r.ARMS[1]]["readout_arm"] = r.ARMS[0]
        with self.assertRaises(AssertionError):
            v.check(group, basis, desc)
        group[r.ARMS[1]]["selected"] = basis[v.EXPECTED[1]]["selected"] = group[r.ARMS[0]]["selected"]
        self.assertIn(r.ARMS[1], v.check(group, basis, desc))


if __name__ == "__main__":
    unittest.main()
