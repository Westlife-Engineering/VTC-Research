"""G60. Synthetic FP32 distance fields and mock LF/UB records only."""
import json
import unittest

import numpy as np

import affine_gate as ag


def synthetic(n=12):
    rng = np.random.default_rng(60)
    # Dyadic values make the input transformations below exact in binary32.
    q = rng.integers(0, 32768, size=(n, 4, 576)).astype(np.float32) / np.float32(65536)
    q *= np.array([1., .5, .25, 2.], np.float32)[None, :, None]
    return q


def dispatch(d, fit):
    norm, stats = fit["p"]
    z = ag.OLD.standardize(d[None].astype(float), norm["layers"]).mean(1)
    values = ag.sg.raw(z)
    group = {}
    for i, action in enumerate((ag.bi.LOW, ag.bi.HIGH)):
        r = dict.fromkeys(ag.bi.SOURCE, i)
        r.update(role="A", steps=192, action=action, arm=action, score=float(i), readout_arm=action)
        group[action] = r
    parents = []
    for mode, parent, key in ag.WITNESSES.values():
        high, signal = ag.sg.classify(stats[mode], values[mode])
        action = ag.bi.HIGH if high[0] else ag.bi.LOW
        witness = ag.bi.copy_action(group[action], parent, bool(high[0]), action, {key: float(signal[0])})
        parents.append(dict(witness, maps_sha=ag.g.sha_array(d)))
    return group, parents


class AffineGate(unittest.TestCase):
    def test_peak_order_mean_and_same_cell(self):
        q = np.zeros((2, 4, 576), np.float32)
        q[0, 0, :2] = [2, 1]
        q[0, 1, 1] = .25
        q[1, 0, 0] = q[1, 1, 1] = 1.
        vals = ag.pools(q, [2, 1, 1])
        self.assertEqual(list(vals), ["r60_"+k for k in ("rpb","rpn","reb","ren","upb","upn","ueb","uen")])
        self.assertEqual(list(vals), ag.ARMS)
        for arm, (r, p, b) in ag.SPECS.items():
            hi, second = (2., 1.5) if r == "r" else (2., 1.25)
            a = 5 if p == "p" else 8
            expected = a * hi + (16-a) * second + (hi+second)/576 * int(b == "b")
            self.assertEqual(vals[arm][0], expected)
            self.assertEqual(vals[arm].dtype, np.float64)
        self.assertEqual(vals["r60_upn"][1], 16.)
        self.assertEqual(vals["r60_rpn"][1], 21.)

    def test_exact_reference_and_affine_relation(self):
        for n in (12, 32):
            d = synthetic(n)
            fit = ag.fit(d)
            model, _ = ag.sg.learn(d)
            ag.verify_support(d, model, fit)
            x = d.astype(float)
            loc, s = ag.OLD.location_scale(x, (0, 2))
            old = ag.sg.raw(((x-loc)/s).mean(1))
            shift = np.dot(loc.ravel(), [1., *fit["ratio"]])
            pools = ag.pools(d, fit["ratio"])
            for arm, (mode, _, _) in ag.WITNESSES.items():
                item = fit["arms"][arm]
                self.assertTrue(item["no_floor"])
                expected = 64 * s.ravel()[0] * old[mode] + (16 + int(mode == "pkb")) * shift
                np.testing.assert_allclose(pools[arm], expected, atol=1e-12, rtol=1e-12)
                self.assertLess(item["checks"]["support"]["max_abs_risk_delta"], 1e-9)
                self.assertEqual(item["checks"]["support"]["n"], n)
                self.assertEqual(item["cut"], item["median"] + 1.255 * 1.4826 * item["mad"])
            json.dumps(fit, allow_nan=False)

    def test_per_layer_translation_and_positive_scale(self):
        x = synthetic(32)
        f = ag.fit(x)
        v = ag.pools(x, f["ratio"])
        for scales in ([.5, .5, .5, .5], [.5, 2, 1, .25]):
            offset = np.array([.25, .5, .125, .75], np.float32)
            z = x * np.array(scales, np.float32)[None, :, None] + offset[None, :, None]
            t = ag.fit(z)
            w = ag.pools(z, t["ratio"])
            np.testing.assert_allclose(t["ratio"], f["s"][0]*scales[0] /
                                       (np.array(f["s"][1:])*scales[1:]))
            for arm, (r, _, b) in ag.SPECS.items():
                if r == "u" and len(set(scales)) > 1:
                    continue
                ratios = t["ratio"] if r == "r" else [1., 1., 1.]
                add = (16+int(b == "b")) * np.dot([1., *ratios], offset)
                np.testing.assert_allclose(w[arm], scales[0]*v[arm]+add, rtol=1e-13, atol=1e-13)
                self.assertAlmostEqual(t["arms"][arm]["cut"], scales[0]*f["arms"][arm]["cut"]+add, places=11)
                np.testing.assert_array_equal(w[arm] >= t["arms"][arm]["cut"], v[arm] >= f["arms"][arm]["cut"])

    def test_boundary_and_degeneracy(self):
        y = np.array([np.nextafter(1., 0.), 1., np.nextafter(1., 2.)])
        np.testing.assert_array_equal(ag.classify(y, 1.), [False, True, True])
        flat = np.ones((12, 4, 576), np.float32)
        report = ag.fit(flat)
        self.assertEqual(report["layer_floor"], [True]*4)
        self.assertEqual(report["s"], [1e-8]*4)
        self.assertEqual(report["ratio"], [1.]*3)
        for item in report["arms"].values():
            self.assertEqual(item["mad"], 0.)
            self.assertEqual(item["support_high"], 12)
        # Old risk is zero and low, whereas the requested raw cut admits all ties.
        with self.assertRaisesRegex(ValueError, "affine witness mismatch"):
            ag.verify_support(flat, ag.sg.learn(flat)[0], report)
        self.assertTrue(report["arms"]["r60_rpb"]["original_floor"])
        self.assertFalse(report["arms"]["r60_rpb"]["no_floor"])
        x = synthetic()
        x[:, 2] = .125
        f = ag.fit(x)
        self.assertEqual(f["layer_floor"], [False, False, True, False])

    def test_real_action_required(self):
        x = synthetic()
        report = ag.fit(x)
        model, _ = ag.sg.learn(x)
        ag.verify_support(x, model, report)
        for q in (np.zeros_like(x[0]), np.full_like(x[0], 2.)):
            group, parents = dispatch(q, model)
            output = list(ag.derive(q, report, group, *parents))
            self.assertEqual([v["arm"] for v in output], ag.ARMS)
            self.assertEqual([v["branch"] for v in output], ["H" if q.max() else "L"]*8)
            for row, original in zip(output[:2], parents, strict=True):
                self.assertTrue(all(row[k] == original[k] for k in ag.bi.SOURCE))
            json.dumps(output, allow_nan=False)
            for key in ("order", "selected", "score", "yes", "no", "visual_hash", "position_hash"):
                with self.assertRaisesRegex(ValueError, "witness action"):
                    list(ag.derive(q, report, group, parents[0], {**parents[1], key: "corrupt"}))
        with self.assertRaisesRegex(ValueError, "affine witness mismatch"):
            ag._observe({}, "support", dict(cut=1.), 1., np.nextafter(1.255, 0.))

    def test_invalid_inputs(self):
        d = synthetic()
        for bad in (np.nan, np.inf, -np.inf, -1., 2.1):
            q = d.copy()
            q[0, 2, 0] = bad
            with self.assertRaises(ValueError):
                ag.fit(q)
        for z in (d[:4], d[:, :3], d[:, :, :-1], d.astype(float)):
            with self.assertRaises(ValueError):
                ag.fit(z)
        for ratio in ([1, 1], [1, 0, 1], [1, np.nan, 1]):
            with self.assertRaises(ValueError):
                ag.pools(d, ratio)
        for x, cut in ((np.nan, 1.), (1., np.inf)):
            with self.assertRaises(ValueError):
                ag.classify(x, cut)


if __name__ == "__main__":
    unittest.main()
