import base64
import hashlib
import unittest

import numpy as np

import limit_path as p


F32 = p.F32


def rivals(strict, steps=(0,)):
    shape = len(steps)
    return p.Rivals(np.array(steps, dtype=np.int64), np.full(shape, strict),
                    np.zeros(shape, F32), np.ones(shape, F32), np.ones(shape, F32),
                    np.full(shape, 2, F32))


def cached_kernel():
    source = p.routes.HERE / "routes.cpp"
    stamp = hashlib.sha256(source.read_bytes() + " ".join(p.routes.KERNEL_FLAGS).encode()).hexdigest()[:20]
    return (p.routes.HERE.parents[4] / ".tmp" / "e006" / "route_tmp" / f"routes-{stamp}.so").is_file()


class LimitPathTest(unittest.TestCase):
    def test_raster_tie_is_strict_for_earlier_rival(self):
        strict = rivals(True)
        beta, previous, count, step = p.minimum_certificate(strict, "fixed", 2.0, 3)
        self.assertEqual(previous, 0.5)
        self.assertEqual(beta, float(np.nextafter(F32(0.5), F32(1))))
        self.assertEqual((count, step), (1, 1))
        self.assertTrue(strict.violations(p.schedule("fixed", previous, 3)).any())
        self.assertFalse(strict.violations(p.schedule("fixed", beta, 3)).any())

        late = rivals(False)
        beta, previous, count, _ = p.minimum_certificate(late, "fixed", 2.0, 3)
        self.assertLessEqual(beta, 0.5)
        self.assertEqual(count, 1)
        self.assertFalse(late.violations(p.schedule("fixed", 0.5, 3)).any())
        self.assertTrue(late.violations(p.schedule("fixed", previous, 3)).any())

    def test_linear_knot_uses_fp64_progress_then_fp32(self):
        pressure = rivals(True, steps=(1, 2))
        beta, previous, count, step = p.minimum_certificate(pressure, "linear", 2.0, 3)
        self.assertEqual(previous, 1.0)
        self.assertEqual(beta, float(np.nextafter(F32(1), F32(2))))
        self.assertEqual((count, step), (1, 2))
        self.assertEqual(p.schedule("linear", beta, 3)[1], np.nextafter(F32(0.5), F32(1)))

    def test_empty_rival_set_has_zero_bound(self):
        for mode in p.MODES:
            self.assertEqual(p.minimum_certificate(rivals(False, ()), mode, 0.0, 4),
                             (0.0, None, None, None))

    def test_unverified_upper_is_rejected(self):
        with self.assertRaises(ValueError):
            p.minimum_certificate(rivals(True), "fixed", 0.5, 3)
        with self.assertRaises(ValueError):
            p.minimum_certificate(rivals(True), "fixed", np.inf, 3)

    def test_edge_below_the_proof_can_still_favor_real_winner(self):
        r = rivals(True)
        _, previous, _, _ = p.minimum_certificate(r, "fixed", 2.0, 3)
        score = p._priority(np.array([0., 2.], F32), np.array([1., 1.], F32),
                            np.array([1., .25], F32), p.schedule("fixed", previous, 2))
        self.assertEqual(score.argmax(), 1)
        self.assertTrue(r.violations(p.schedule("fixed", previous, 3)).any())

    def test_order_and_set_changes_have_separate_denominators(self):
        limit = np.array([2, 1, 4, 3])
        same = p.difference(np.array([2, 4, 1, 3]), limit)
        new = p.difference(np.array([2, 1, 8, 3]), limit)
        self.assertEqual(same, dict(same_order=0, same_set=1, different_cells=0, first_different_step=2))
        self.assertEqual(new, dict(same_order=0, same_set=0, different_cells=1, first_different_step=3))
        self.assertIsNone(p.difference(limit, limit)["first_different_step"])

    def test_compact_receipt_hash_covers_all_prefix_states(self):
        from dataclasses import replace

        prefix = p.Prefix(np.ones((2, 6), F32), np.zeros((2, 6), F32), np.array([1, 2], F32))
        order = np.array([2, 5])
        a = np.zeros(6, F32)
        record = p.trace_receipt(prefix, order, a)
        decoded = np.frombuffer(base64.b64decode(record["order_i16le"]), dtype="<i2")
        np.testing.assert_array_equal(decoded, order)
        modified = prefix.cover.copy()
        modified[-1, -1] = 1.0
        other = p.trace_receipt(replace(prefix, cover=modified), order, a)
        self.assertNotEqual(record["prefix_dc_sha256"], other["prefix_dc_sha256"])
        self.assertEqual(record["saturated_pivots_sha256"], other["saturated_pivots_sha256"])

    def test_suffix_reports_only_sampled_levels(self):
        rows = [dict(level=i, flag=good) for i, good in enumerate((1, 0, 1, 1))]
        self.assertEqual(p._suffix_level(rows, "flag"), 2)
        rows[-1]["flag"] = 0
        self.assertIsNone(p._suffix_level(rows, "flag"))

    def test_anchor_grouping_preserves_scale_and_missing_first_step(self):
        row = dict(dataset="VisA", category="pcb1", arm="ST", mode="fixed", level=0.,
                   image=3, id="image", same_order=1, same_set=1, different_cells=0,
                   first_different_step=None, max_cpu_a0_error=0.00001)
        groups = list(p._summaries([row], ("arm", "mode", "level")))
        self.assertEqual(len(groups), 3)
        self.assertTrue(all(r["mode"] == "fixed" and r["level"] == 0 for r in groups))
        self.assertTrue(all(r["same_order_count"] == 1 for r in groups))
        self.assertTrue(all(r["first_different_step_n"] == 0 for r in groups))

    @unittest.skipUnless(cached_kernel(), "requires the pre-existing frozen C++ kernel")
    def test_prefix_and_wide_sweep_against_frozen_cpp(self):
        rng = np.random.default_rng(321)
        unit = rng.normal(size=(p.CELLS, 19)).astype(F32)
        unit /= np.linalg.norm(unit, axis=1, keepdims=True)
        gram = unit @ unit.T
        a0 = rng.uniform(.13, .81, size=p.CELLS).astype(F32)
        gram, distance, a0 = p.routes._image_scores(gram, a0)
        outputs = {}
        for name, mode, level in p.ANCHORS:
            order = p.routes._trajectory(gram, distance, a0, k=p.K, lam=4.,
                                         beta=p.schedule(mode, level))[0]
            outputs[name] = dict(selection_order=order)
        bounds, scans, anchors, prefix, limit = p.analyze_image(gram, a0, outputs)
        self.assertEqual(len(limit), p.K)
        self.assertEqual(prefix.cover.shape, (p.K, p.CELLS))
        self.assertFalse(prefix.cover[0].any())
        self.assertTrue(all(row["same_order"] for row in anchors))
        self.assertTrue(all(row["prefix_bound"] <= row["all_edge"] for row in bounds))
        self.assertTrue(all(row["previous_failed_pairs"] > 0 for row in bounds))
        self.assertTrue(all(row["same_order"] for row in scans if row["certified"]))
        self.assertTrue(all(row["same_order"] for row in scans if row["level"] == 2 ** 30))


if __name__ == "__main__":
    unittest.main()
