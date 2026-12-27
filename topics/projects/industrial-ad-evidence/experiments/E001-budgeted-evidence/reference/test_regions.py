import unittest
import numpy as np
from reference.regions import descriptors, replace_center, retrieve, rows, windows


class RegionsTest(unittest.TestCase):
    def test_disjoint(self):
        for k in range(576):
            score = np.zeros(576)
            score[k] = 1.
            a, b = map(rows, windows(score))
            self.assertIn(k, a)
            self.assertEqual(len(set(a) | set(b)), 48)

    def test_central_flip(self):
        gen = np.random.default_rng(8)
        for h, w in ((192,192), (277,361), (672,672)):
            rgb = gen.integers(0, 256, size=(h,w,3), dtype=np.uint8)
            q = descriptors(rgb)
            for window in ((0,0), (0,18), (20,18), (20,0), (6,7), (19,17)):
                r = descriptors(replace_center(rgb, window))
                np.testing.assert_array_equal(np.flatnonzero(np.any(q != r, -1)), rows(window))
                bank = np.stack([q, r])
                self.assertEqual(retrieve(q, bank, window), retrieve(r, bank, window))
                self.assertEqual(retrieve(q, bank, window, use_center=True)[0].rid, 0)
                self.assertEqual(retrieve(r, bank, window, use_center=True)[0].rid, 1)

    def test_translation(self):
        gen = np.random.default_rng(5)
        q = gen.random((24,24,48))
        bank = np.stack([q*0.75, np.roll(q, (1,-1), axis=(0,1))])
        match = retrieve(q, bank, (9,9))[0]
        self.assertEqual((match.rid, match.y, match.x, match.mse), (1,10,8,0.))


if __name__ == "__main__":
    unittest.main()
