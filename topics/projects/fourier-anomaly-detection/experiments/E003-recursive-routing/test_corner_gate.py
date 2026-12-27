"""Synthetic CPU-only checks for the aligned/staggered corner replay."""
from types import SimpleNamespace as NS
import unittest

import numpy as np

import corner_gate as g


def fit(center=0.):
    return dict(layers=(np.zeros((1, 4, 1)), np.ones((1, 4, 1))),
                PKB0131=(np.array([center]), np.ones(1)))


def split(d, full):
    data = {a: g.cv.four(d, g.PHASES[a]) for a in g.ARMS}
    data.update({g.TYPICAL: full.copy(), g.WHOLE: full.copy()})
    return data


def case(role):
    item = dict(id="sample", dataset="d", product="p", role=role, sha256="pic", label=0)
    group = {}
    for a, score in ((g.bi.LOW, -1.), (g.bi.HIGH, 1.)):
        x = dict.fromkeys(g.bi.SOURCE, 0)
        x.update(id="sample", role=role, action=a, arm=a, steps=192, visual_hash="v", score=score, readout_arm=a)
        group[a] = x
    sim = np.zeros((12, g.maps.WIDTH), dtype=np.float32)
    full = g.maps.expand(sim)
    d = np.ones(g.cv.SHAPE, dtype=np.float32)
    d[1:4, :2] = 2
    q22 = np.ones(g.rv.SHAPE, dtype=np.float32)
    start = 1+3*g.rv.ALL.index("cycle")
    q22[start:start+3] = d[1:4]
    support = role == "support"
    bank = dict(n=12, bank="c"*64)
    row = dict(id="sample", key="d/p", role=role, image="pic", n=12, support_index=2 if support else None,
               maps=g.gate.sha_array(full), visual="v", query=["a"*64]*3, merger=g.gate.sha_array(full[0]),
               signature=None if support else g.digest({k: group[g.bi.LOW][k] for k in g.gate.SIGNATURE}))
    nrows = (12-int(support))*576
    prior = dict(row, row_counts={"cycle": nrows})
    cap = dict(row, bank=bank["bank"], row_count=nrows,
               checks=[dict(masks=0, masked_changes=0, masked_gap=0.) for _ in range(3)])
    sources = (NS(index={"sample": row}, read=lambda rec, full: {"maxima": sim}),
               NS(index={"sample": prior}, read=lambda rec: q22.copy()),
               NS(index={"sample": cap}, read=lambda rec: d.copy()))
    return item, group, sources, bank, full


class GateTest(unittest.TestCase):
    def test_exact_marginals_and_cross_terms(self):
        self.assertEqual(g.PAIRS, [(f"r62_d{i}", f"r62_c{i}") for i in range(4)])
        self.assertEqual(g.PHASES[g.D[3]], (3, 0, 1))
        full = np.zeros((4, 576), dtype=np.float32)
        full[0, 0], full[0, 1] = 1., .5
        d = np.zeros(g.cv.SHAPE, dtype=np.float32)
        d[0] = full[0]
        d[1:4, 0] = 1.
        data = split(d, full)
        fits = {a: fit() for a in g.ALL}
        stats, cells = g.geometry(full, data, fit(), fits)
        self.assertEqual(stats["same_peaks"][0], 1)
        self.assertEqual(stats["max_rise"][0], .75)
        for field in ("grid", "peaks"):
            r = cells[field]
            self.assertEqual(r["cross"][:4].sum(), 3)
            self.assertEqual(r["cross"][4:8].sum(), 0)
            for ix in (slice(0, 4), slice(4, 8)):
                self.assertEqual(r["marginal_sq"][ix].sum(), 3)
            self.assertEqual(r["square"][:4].sum(), 9/16)
            self.assertEqual(r["square"][4:8].sum(), 3/16)
        data[g.D[0]][2, 7] = .125
        with self.assertRaises(AssertionError):
            g.geometry(full, data, fit(), fits)

    def test_negative_roundoff_and_fixed_peaks(self):
        full = np.ones((4, 576), dtype=np.float32)
        d = np.ones(g.cv.SHAPE, dtype=np.float32)
        d[1, 23] = np.nextafter(np.float32(1), np.float32(0))
        d[2, 17] = 2.
        fits = {a: fit() for a in g.ALL}
        stats, cells = g.geometry(full, split(d, full), fit(), fits)
        self.assertEqual(cells["grid"]["negative_8"][0], 1)
        self.assertEqual(cells["peaks"]["negative_8"][0], 0)
        self.assertEqual(stats["same_peaks"][0], 2)
        self.assertEqual(stats["overlap_peaks"][0], 1)
        d[1, 23] = .99
        with self.assertRaises(AssertionError):
            g.geometry(full, split(d, full), fit(), fits)

    def test_normal_loo(self):
        item, _, sources, bank, full = case("support")
        data = g.read_maps(item, sources, full, bank, 2)
        self.assertEqual(data[g.C[0]][1:, 0].tolist(), [2., 2., 2.])
        self.assertEqual(data[g.D[0]][1:, 0].tolist(), [2., 1., 1.])
        with self.assertRaises(AssertionError):
            g.read_maps(item, sources, full, bank, 3)
        src = np.random.default_rng(62)
        normal = src.random((12, 4, 576), dtype=np.float32)
        samples = []
        for x in normal:
            d = 1 + src.random(g.cv.SHAPE, dtype=np.float32)
            d[0] = x[0]
            samples.append(split(d, x))
        normal_data = {a: np.stack([s[a] for s in samples]) for a in g.ALL}
        baseline = g.rg.fit(normal)[1]
        old = dict(full=baseline, typical=baseline, whole=baseline, cycle=g.rg.fit(normal_data[g.C[0]])[1])
        _, fits, report = g.fit_product(normal, normal_data, old)
        self.assertEqual(report[g.C[0]]["normal"], old["cycle"]["normal_sha"])
        self.assertEqual(fits[g.D[3]]["layers"][0][0, 2, 0], fits[g.C[0]]["layers"][0][0, 2, 0])
        old["cycle"]["normal_sha"] = "bad"
        with self.assertRaises(AssertionError):
            g.fit_product(normal, normal_data, old)

    def test_threshold_diagnostics(self):
        full = np.zeros((4, 576), dtype=np.float32)
        data = split(np.zeros(g.cv.SHAPE, dtype=np.float32), full)
        fits = {a: fit() for a in g.ALL}
        for arm, r in ((g.C[0], g.CUT-.02), (g.D[0], g.CUT+.02), (g.D[3], g.CUT)):
            fits[arm] = fit(-r*g.gate.old.MAD_TO_SD)
        summary = g.Summary()
        summary.observe(("d", "p", "support", "support"), full, data, fit(), fits)
        rows, cells = summary.records({"d/p": 12})
        self.assertEqual(len(cells), 20)
        by_arm = {r["arm"]: r for r in rows}
        d0 = by_arm[g.D[0]]
        self.assertEqual((d0["near_cut"], d0["paired_near_changed"], d0["paired_up"]), (1, 1, 1))
        self.assertEqual((d0["original_near_cut"], d0["score_images"]), (0, 0))
        self.assertEqual(by_arm[g.D[3]]["near_tie"], 1)
        second = g.Summary()
        second.observe(("d", "p", "support", "support"), full, data, fits[g.C[0]], fits)
        inside = next(r for r in second.records({"d/p": 12})[0] if r["arm"] == g.D[0])
        self.assertEqual((inside["original_near_cut"], inside["original_near_up"],
                          inside["paired_original_near_changed"]), (1, 1, 1))

    def test_exact_g22_and_readout(self):
        summary = g.Summary()
        for role in ("A", "calibration"):
            item, group, sources, bank, full = case(role)
            anchors = {b: g.ref.estimate(np.stack([full[list(idx)]]*12)) for b, idx in g.ref.bg.KEEP.items()}
            gates = {b: g.ref.emit(f"b6_{b}_bin", full[list(idx)], anchors[b], group)
                     for b, idx in g.ref.bg.KEEP.items()}
            fits = {a: fit(-2) for a in g.ALL}
            old = {}
            for a, tag in g.WITNESSES.items():
                x = g.rv.four(sources[1].read(item), tag.split("_")[1])
                high, _, signals = g.ref.route(x, fits[a])
                old[tag] = g.rg.decision(high == "H", signals["PKB0131"], tag, "pkb", x, group)
            args = item, group, gates, sources, {"d/p": (bank, anchors, fits)}, old
            actual = g.derive(*args, summary)
            self.assertEqual([r["arm"] for r in actual], g.ARMS)
            self.assertTrue(all(r["readout_arm"] == g.bi.HIGH for r in actual))
            self.assertEqual(dict(actual[0], arm=g.CYCLE), old[g.CYCLE])
            for a in old:
                old[a]["score"] = 111
                with self.assertRaises(AssertionError):
                    g.derive(*args, summary)
                old[a]["score"] = 1.
        rows, cells = summary.records({"d/p": 12})
        self.assertEqual(len(rows), 20)
        self.assertEqual({r["size"] for r in cells}, {"normal", "calibration"})
        self.assertTrue(all(r["score_delta"] == 2 and r["original_up"] == 1 for r in rows))


if __name__ == "__main__":
    unittest.main()
