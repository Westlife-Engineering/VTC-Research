"""G56 synthetic CPU checks. No reference library, manifests or registered runs."""
import unittest
from types import SimpleNamespace

import numpy as np

import width_gate as g


def fit(center=0.):
    return {"layers": (np.zeros((1, 4, 1)), np.ones((1, 4, 1))),
            "PKB0131": (np.array([center]), np.ones(1))}


def actions():
    pairs = {}
    for a, score in ((g.bi.LOW, -2.), (g.bi.HIGH, 1.)):
        r = dict.fromkeys(g.bi.SOURCE, 0)
        r.update(id="sid", steps=192, score=score, visual_hash="v", action=a, arm=a, readout_arm=a)
        pairs[a] = r
    return pairs


def case(role="A"):
    item = dict(id="sid", role=role, dataset="d", product="p", sha256="img", label=0)
    group = actions()
    sim = np.zeros((12, g.maps.WIDTH), dtype=np.float32)
    full = g.maps.expand(sim)
    row = dict(id="sid", role=role, key="d/p", image="img", n=12, visual="v",
               maps=g.gate.sha_array(full), support_index=3 if role == "support" else None,
               signature=None if role == "support" else g.digest({k: group[g.bi.LOW][k] for k in g.gate.SIGNATURE}))
    extra = dict(merger=g.gate.sha_array(full[0]), query=["ab"*32, "cd"*32, "ef"*32])
    x = np.broadcast_to(np.arange(25, dtype=np.float32)[:, None]/20, (25, 576)).copy()
    x[0] = full[0]
    sources = (SimpleNamespace(index={"sid": row}, read=lambda r, full: {"maxima": sim}),
               SimpleNamespace(index={"sid": dict(row, **extra)}, read=lambda r: x.copy()),
               SimpleNamespace(index={"sid": dict(row, **extra)}, read=lambda r: x.copy()))
    return item, group, full, sources


class WidthTest(unittest.TestCase):
    def test_binding_and_order(self):
        self.assertEqual(g.PAIRS, [(f"r56_w{i}", f"r56_c{i}") for i in range(4)])
        self.assertEqual(g.ARMS, [f"r56_{m}" for m in g.wf.ALL])
        item, _, full, src = case("support")
        data = g.read_maps(item, src, full, 12, 3)
        self.assertEqual(list(data), g.ALL)
        for i, a in enumerate(g.ARMS):
            np.testing.assert_array_equal(data[a][1:, 0], np.arange(1+3*i, 4+3*i, dtype=np.float32)/20)
        for a, m in g.CONTROLS.items():
            np.testing.assert_array_equal(data[a], g.rv.four(src[1].read(item), m))
        with self.assertRaises(AssertionError):
            g.read_maps(item, src, full, 12, 2)
        src[2].index["sid"]["query"] = ["cd"*32]*3
        with self.assertRaises(AssertionError):
            g.read_maps(item, src, full, 12, 3)
        item, _, full, src = case()
        full[0, 100] = 0.
        with self.assertRaises(AssertionError):
            g.read_maps(item, src, full, 12)

    def test_error_sign_and_coordinates(self):
        full = np.ones((4, 576), dtype=np.float32)
        data = {a: full.copy() for a in g.ALL}
        # The original tie retains cells 0,1. Increasing cell 2 replaces just cell 0.
        data[g.C[0]][1, 0] = 0
        data[g.C[0]][1, 2] = 2
        anchor = fit()
        anchor["layers"][1][0, 1, 0] = 2
        fits = {a: fit() for a in g.ALL}
        stats, cells = g.geometry(full, data, anchor, fits)
        self.assertEqual(stats["same_peak_order"][1], True)
        self.assertEqual(stats["same_peaks"][0], 1)
        self.assertEqual(stats["overlap_peaks"][0], 1)
        self.assertEqual(stats["same_peak_set"][0], False)
        self.assertEqual(stats["max_rise"][0], .125)
        self.assertEqual(cells["grid"]["raw_error"][0, 0], 0.)
        self.assertEqual(cells["grid"]["square"][0, 0], .5)
        self.assertEqual(cells["grid"]["square"][0, 3], 2*(.125**2))
        self.assertEqual(cells["peaks"]["raw_error"][0, 0], -1.)
        self.assertEqual(cells["peaks"]["error"][0, 3], -.125)
        self.assertEqual(cells["peaks"]["negative"][0, 0], 1)
        self.assertEqual(cells["peaks"]["positive"][0, 0], 0)
        data[g.C[0]][1, 1] = np.nan
        with self.assertRaises(AssertionError):
            g.geometry(full, data, anchor, fits)

    def test_different_mad_can_change_peak_set(self):
        full = np.zeros((4, 576), dtype=np.float32)
        full[0, :2] = 2.
        full[2, 7] = 1.
        data = {a: full.copy() for a in g.ALL}
        fitted = {a: fit() for a in g.ALL}
        fitted[g.C[0]]["layers"][1][0, 2, 0] = .25
        stats, _ = g.geometry(full, data, fit(), fitted)
        self.assertTrue(stats["same_peak_order"][0])
        self.assertEqual(stats["refit_overlap_peaks"][0], 1)
        self.assertFalse(stats["refit_same_peak_set"][0])

    def test_recover_g22_fits(self):
        for n in (12, 32):
            normal = np.random.default_rng(n).random((n, 4, 576), dtype=np.float32)
            data = {a: normal.copy() for a in g.ALL}
            data[g.TYPICAL][:, 2] /= 2
            prior = {"full": g.rg.fit(normal)[1]}
            prior.update({m: g.rg.fit(data[a])[1] for a, m in g.CONTROLS.items()})
            anchors, fitted, report = g.fit_product(normal, data, prior)
            self.assertEqual(report[g.C[0]]["values"], g.ref.as_list(anchors["p"]))
            self.assertEqual(g.ref.as_list(fitted[g.TYPICAL])["layers"], prior["typical"]["layers"])
            data[g.TYPICAL][0, 1, 0] += .25
            with self.assertRaises(AssertionError):
                g.fit_product(normal, data, prior)

    def test_fixed_vs_refitted(self):
        full = np.zeros((4, 576), dtype=np.float32)
        full[0] = 2
        data = {a: full.copy() for a in g.ALL}
        data[g.C[0]][1:] = 2
        fitted = {a: fit() for a in g.ALL}
        fitted[g.C[0]] = fit(1)
        fitted[g.W[0]] = fit(-2)
        sums = g.Summary()
        sums.observe(("d", "p", "support", "support"), full, data, fit(), fitted)
        gates, cells = sums.records({"d/p": 12})
        by_arm = {r["arm"]: r for r in gates}
        first, alt = by_arm[g.C[0]], by_arm[g.W[0]]
        self.assertEqual((first["projection_up"], first["fixed_down"], first["original_changed"]), (1, 1, 0))
        self.assertEqual((alt["projection_up"], alt["fixed_up"], alt["paired_up"]), (0, 1, 1))
        self.assertTrue(all(r["score_images"] == 0 for r in gates))
        self.assertEqual(len(cells), len(g.ALL)*8)
        self.assertTrue(all(r["cells"] == (2 if r["field"] == "peaks" else 576) for r in cells))
        self.assertEqual(g.transition("b", g.CUT-.1, g.CUT)["b_up"], 1)

    def test_readout_and_parent_evidence(self):
        sums = g.Summary()
        for role in ("A", "calibration"):
            item, group, full, sources = case(role)
            anchors = {b: g.ref.estimate(np.stack([full[list(idx)]]*12)) for b, idx in g.ref.bg.KEEP.items()}
            gates = {b: g.ref.emit(f"b6_{b}_bin", full[list(idx)], anchors[b], group)
                     for b, idx in g.ref.bg.KEEP.items()}
            fits = {a: fit(-2) for a in g.ALL}
            prior = {a: g.ref.emit(a, g.rv.four(sources[1].read(item), m), fits[a], group)
                     for a, m in g.CONTROLS.items()}
            args = item, group, gates, sources, {"d/p": (12, anchors, fits)}, prior
            actual = g.derive(*args, sums)
            self.assertEqual([x["arm"] for x in actual], g.ARMS)
            self.assertTrue(all(x["readout_arm"] == g.bi.HIGH and x["score"] == 1 for x in actual))
            prior[g.TYPICAL]["score"] = -1
            with self.assertRaises(AssertionError):
                g.derive(*args, sums)
        gates, cells = sums.records({"d/p": 12})
        self.assertEqual(len(gates), 20)
        self.assertEqual({x["size"] for x in cells}, {"normal", "calibration"})
        self.assertTrue(all(x["score_delta"] == 3 and x["original_up"] == 1 for x in gates))


if __name__ == "__main__":
    unittest.main()
