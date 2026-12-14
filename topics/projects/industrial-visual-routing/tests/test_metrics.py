"""CPU protocol checks using distance, rank, image and ID counterexamples."""

from shared.specs import *
from shared.scoring import *
from sklearn.metrics import roc_auc_score, average_precision_score
import unittest
import cv2
from defects import areas, cc_areas, sparsify, nonzero
from trodo import extract, project


class TestMeasures(unittest.TestCase):
    def test_readout(self):
        gold = "000111.2"
        row = {"raw": gold, "gold": gold, "numeric": "111.2", "stop": "eos"}
        self.assertEqual(reading(row)["ok"], 1)
        self.assertEqual(reading({**row, "raw": " ０００１１１．２\n"})["ok"], 1)
        for text in (
            "I see 000111.2",
            "000111,2",
            "",
            ".10",
            "12.",
            "0011km",
            "NA",
            "000111.2 000111.2",
            "-111.2",
            "1e4",
        ):
            v = reading({**row, "raw": text})
            self.assertEqual((v["valid"], v["edits"], v["ok"]), (0, len(gold), 0))
        self.assertEqual(reading({**row, "stop": "limit"})["ok"], 0)
        self.assertEqual(reading({**row, "raw": "111.2"})["numeric_ok"], 1)
        self.assertEqual(reading({**row, "raw": "111.2"})["edits"], 3)
        self.assertEqual(reading({**row, "raw": "00011.12"})["point_shift"], 1)
        self.assertEqual(reading({**row, "raw": "0001112"})["point_missing"], 1)
        self.assertEqual(edit("kitten", "sitting"), 3)
        self.assertEqual(edit("AB", "BA"), 2)

    def test_xml(self):
        chars = [
            ("0", [0, 0, 6, 10]),
            ("1", [8, 0, 14, 10]),
            (",", [14, 8, 16, 10]),
            ("2", [16, 0, 22, 10]),
        ]
        self.assertEqual(extract(chars, "1.2")[:2], ([0, 1, 2, 3], "verified"))
        self.assertEqual(extract(chars, "12")[1], "no_matching_complete_row")
        self.assertEqual(extract(chars, "2")[1], "no_matching_complete_row")
        self.assertEqual(extract([("X", [0, 0, 8, 8])], "0")[1], "no_digits")
        self.assertEqual(np.sum(project([0, 0, 24, 24], 24, 24)), 576)

    def test_scores(self):
        self.assertEqual(cutoff(list(range(1, 21))), 19)
        self.assertEqual(cutoff([1, 1, 1, 2]), 2)
        self.assertEqual(sum(v > cutoff([0] * 19 + [1]) for v in [0] * 19 + [1]), 1)
        x = [dict(source="x", category="b", split="cal", official="train", gold=0, id="b")]
        self.assertEqual(calibrate(x, [0.03]), 0.03)
        with self.assertRaises(AssertionError):
            calibrate([{**x[0], "split": "test"}], [0.2])
        with self.assertRaises(AssertionError):
            calibrate([{**x[0], "gold": 1}], [0.2])
        y = np.array([1, 0, 0, 1, 1, 0, 1, 1, 1])
        p = np.array([0.5, 0.5, 0.5, 0.1, 0.1, 0.2, 0.4, 0.8, 0.9])
        items = [
            dict(group_id=str(j // 2), category="cat1" if j < 4 else "cat2") for j in range(len(y))
        ]
        w = weights(items, 200)
        self.assertTrue(np.array_equal(w, weights(items, 200)))
        for j in range(0, len(y) - 1, 2):
            self.assertTrue(np.array_equal(w[:, j], w[:, j + 1]))
        auc, ap = rank_scores(y, p, w)
        for i, z in enumerate(w):
            if z @ y and z @ (1 - y):
                self.assertAlmostEqual(roc_auc_score(y, p, sample_weight=z), auc[i])
                self.assertAlmostEqual(average_precision_score(y, p, sample_weight=z), ap[i])
        self.assertTrue(np.isnan(rank_scores(y * 0, p, w)[0]).all())
        self.assertEqual(transfer([1, 0, 1, 0], [0, 0, 1, 1])["loss"], 1)
        self.assertEqual(transfer([1, 0, 1, 0], [0, 0, 1, 1])["gain"], 1)

    def test_union(self):
        rects = ((0, 0, 12, 12), (6, 6, 18, 18), (8, 8, 10, 10), (4, 20, 11, 22))
        a = union_map(24, 24, rects)
        self.assertAlmostEqual(sum(a[1]), 2 * 12 * 12 - 6 * 6 + 7 * 2)
        expected = set(y * 24 + x for l, t, r, b in rects for x in range(l, r) for y in range(t, b))
        self.assertEqual(set(a[0]), expected)
        self.assertEqual(a, union_map(24, 24, rects[::-1]))
        ids, v = union_map(311, 301, ((0.2, 2, 2.5, 3.2), (0.8, 2.4, 10, 4)))
        self.assertAlmostEqual(sum(v), 2.3 * 1.2 + 9.2 * 1.6 - 1.7 * 0.8)

    def test_support(self):
        a = np.zeros((333, 701), np.uint8)
        a[40, 117] = 1
        a[260, 700] = 1
        vals = areas(a)
        ref = project([117, 40, 118, 41], 701, 333) + project([700, 260, 701, 261], 701, 333)
        self.assertTrue(np.allclose(vals, ref, atol=0.00001))
        a[115:119, 25:233] = 1
        n, img, st, _ = cv2.connectedComponentsWithStats(a, connectivity=8)
        self.assertEqual(n, 4)
        self.assertTrue(np.allclose(areas(a).sum(), a.sum()))
        parts = cc_areas(img, st[1:])
        self.assertEqual(len(parts), 3)
        fine = {"target": sparsify(areas(a)), "components": parts, "source": "VisA"}
        self.assertAlmostEqual(
            coverage(fine, dict(n=576, k=576, selected=list(range(576))))["coverage"], 1.0
        )
        self.assertAlmostEqual(
            coverage(fine, dict(n=576, k=192, selected=list(range(192)), focus=[0]))["coverage"], 0.0
        )

    def test_id(self):
        expected = [
            dict(id="A/test/00", source="VisA", group_id="A", sha256="a", gold=1),
            dict(id="B/test/00", source="VisA", group_id="B", sha256="b", gold=0),
        ]
        items = [
            dict(id=v["id"], image=v["sha256"], group_id=v["group_id"], gold=v["gold"])
            for v in expected
        ]
        self.assertEqual(aligned(items[::-1], expected), items)
        with self.assertRaises(AssertionError):
            aligned(items[:1] * 2, expected)
        with self.assertRaises(AssertionError):
            aligned([{**v, "gold": 1 - v["gold"]} for v in items], expected)
        with self.assertRaises(AssertionError):
            aligned(items[:1], expected)


if __name__ == "__main__":
    unittest.main()
