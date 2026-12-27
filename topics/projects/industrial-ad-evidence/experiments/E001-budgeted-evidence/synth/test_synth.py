import unittest

import numpy as np
from PIL import Image

from synth.edits import TEMPLATES, base_image, cheap_features, layouts, triplet


class SyntheticChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        arr = np.random.default_rng(1).integers(0, 256, size=(378, 447, 3), dtype=np.uint8)
        cls.base = base_image(Image.fromarray(arr))

    def test_pair(self):
        for t in range(len(TEMPLATES)):
            images, meta = triplet(self.base, t)
            self.assertEqual(meta, triplet(self.base, t)[1])
            self.assertTrue(0.99 < meta["l2"][0] / meta["l2"][1] < 1.01)
            cx, cy = meta["xy"]
            for im in images[1:]:
                y, x = np.where((np.asarray(images[0]) != np.asarray(im)).any(2))
                self.assertLessEqual(max(abs(x - cx).max(), abs(y - cy).max()), 16)
            self.assertNotEqual(meta["hashes"], triplet(self.base, t, seed=11)[1]["hashes"])

    def test_extreme_brightness(self):
        for val in (0, 255):
            _, meta = triplet(Image.new("RGB", (672, 672), (val,) * 3), 1)
            self.assertEqual(meta["sign"], 1 if val == 0 else -1)

    def test_nested_and_exchange(self):
        for t in range(len(TEMPLATES)):
            actions = layouts(t)
            a, b, c, f = [set(actions[k][0]) for k in ("k72", "k144", "k288", "full")]
            self.assertTrue(a < b < c < f)
            for name, (rows, pos) in actions.items():
                self.assertEqual(len(pos), dict(k72=72, k288=288, full=576).get(name, 144))
                self.assertEqual(len(set(pos)), len(pos))
                if rows is not None:
                    self.assertEqual(len(set(rows)), len(rows))
            self.assertSetEqual(set(actions["content"][1]), b)
            self.assertSetEqual(set(actions["coords"][0]), b)
            self.assertTrue((set(actions["swap"][0]) ^ b).isdisjoint(set(actions["sham"][0]) ^ b))
            self.assertEqual(cheap_features(self.base, t), cheap_features(self.base, t ^ 1))
            for k in actions:
                for lhs, rhs in zip(actions[k], layouts(t ^ 1)[k]):
                    np.testing.assert_equal(lhs, rhs)

    def test_measure_grid(self):
        from synth.measure import measure, utility, summarize
        import torch

        class StandIn:
            calls = reads = 0

            def prepare(self, image, **kwargs):
                self.calls += 1
                pixels = np.asarray(image).astype(np.float32).reshape(24, 28, 24, 28, 3)
                return dict(visual=torch.from_numpy(pixels.mean((1, 3)).reshape(576, 3)))

            def read(self, prep, rows, coords):
                self.reads += 1
                score = float(rows.max()) - 130
                return dict(k=len(rows), first_length=len(rows) + 5, text=5, yes=score, no=0.0, score=score)

        engine = StandIn()
        row = dict(id="dummy", product="bottle_cap", width=672, height=672)
        records = list(measure(engine, self.base, row, [0, 1], 123))
        self.assertEqual(engine.calls, 5)
        self.assertEqual(engine.reads, 45)
        self.assertEqual(summarize(records)["items"], 1)
        with self.assertRaises(AssertionError):
            summarize(records * 2)
        for rec in records:
            obs = utility(rec, "swap")
            self.assertEqual(obs["j"], obs["d"] - max(obs["n"], 0))


class LearnChecks(unittest.TestCase):
    def test_ridge(self):
        from synth.learn import fit, predict

        x = np.arange(16).reshape(-1, 1)
        y = np.stack((2 * x[:, 0], -x[:, 0]), 1)
        p = predict(fit(x, y), x)
        self.assertTrue((np.diff(p[:, 0]) > 0).all())
        np.testing.assert_allclose(p.mean(0), y.mean(0))

    def test_reassignment(self):
        from synth.learn import report

        low = np.zeros((6, 3))
        high = low.copy()
        high[:2, 1] = 1
        chosen = np.zeros_like(low, dtype=bool)
        chosen[:2] = True
        summary = report(low, high, chosen, 2)
        self.assertEqual(summary["win"], 2)
        self.assertEqual(summary["shuffled_win"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
