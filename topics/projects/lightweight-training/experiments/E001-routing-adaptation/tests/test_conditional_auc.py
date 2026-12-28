import unittest

import numpy as np

from lt import conditional_auc as ca


class ConditionalTest(unittest.TestCase):
    def test_menu_reversal(self):
        # The positive originally has "A. Yes", the normal originally has "A. No".
        import unittest.mock as mock
        panels = {"dev1": [], "dev1_rev": []}
        predictions = {}
        for i, state in enumerate(("visible", "normal")):
            for rev, name in enumerate(panels):
                a = "Yes" if i == rev else "No"
                qid = name+str(i)
                q = dict(question_id=qid, prompt=a, option_ids={"A": a, "B": "No" if a=="Yes" else "Yes"})
                score = (4.-i if a == "Yes" else 1.-i)
                predictions[qid] = dict(option_order=list(q["option_ids"].values()), pred="A",
                                        logits=[score, 0.] if a == "Yes" else [0., score])
                panels[name].append(dict(group_id=str(i), view_id=str(i), support_view_ids=["x"],
                    visibility=state, category="p", camera="c", mask_pixels=10 if not i else 0,
                    questions={"vis": q}))
        reverse = {v["view_id"]: v for v in panels["dev1_rev"]}
        with mock.patch.object(ca.fo, "validate_menus", return_value=reverse):
            rows, scores, _, _ = ca.aligned(panels, {"a": predictions}, ("dev1",))
        np.testing.assert_array_equal(scores[:, 0], [[4., 1.], [3., 0.]])
        _, _, meta = ca.coverage(rows, [0], [1])
        self.assertEqual((meta["original_same"], meta["cell_pairs"]), (0, 1))
        rows[1]["support"] = "wrong"
        with self.assertRaisesRegex(ValueError, "support"):
            ca.coverage(rows, [0], [1])

    def test_product_only_score(self):
        # Good global AUC from different product frequencies, constant score inside product.
        p, n = np.array([1, 1, 0]), np.array([1, 0, 0])
        diff = p[:, None]-n[None]
        mask = diff == 0
        w = np.ones((1, 3))
        out = ca.auc(w, w, mask, mask, np.repeat(diff[:, :, None, None], 2, axis=3), True)
        self.assertAlmostEqual(out["all_auc"].item(), 2/3)
        self.assertEqual(out["cell_auc"].item(), .5)
        self.assertEqual(out["cell_both_strict"].item(), 0.)
        self.assertEqual(out["remix_auc"].item(), .5)

    def test_bootstrap_weights_and_missing(self):
        mask = np.eye(2, dtype=bool)
        left, right = np.array([[2., 1.], [1., 0.]]), np.array([[3., 1.], [0., 1.]])
        values = np.array([[1., 0.], [0., 0.]])[:, :, None]
        prod = ca.matched(left, left, mask, values, True)
        unit = ca.matched(left, right, mask, values, False)
        self.assertAlmostEqual(prod[0, 0], 2/3)
        self.assertAlmostEqual(unit[0, 0], 6/7)
        self.assertTrue(np.isnan(unit[1, 0]))
        self.assertEqual(ca.intervals(unit, "x")[0]["x_valid"], 0)

    def test_remix_matches_explicit_expansion(self):
        mask = np.array([[1, 1], [0, 1]], bool)
        left, right = np.array([[2., 1.]]), np.array([[1., 3.]])
        x, y = ca.endpoints(left, right, mask, False)
        cells = [(0, 0)]*2 + [(0, 1)]*6 + [(1, 1)]*3
        values = np.array([[1., .5], [0., 1.]])[:, :, None]
        expected = np.mean([values[i, j] for i, _ in cells for _, j in cells])
        self.assertAlmostEqual(ca.cross(x, y, values).item(), expected)

    def test_alarms_shared_and_independent(self):
        w, cell = np.ones((1, 2)), np.eye(2, dtype=bool)
        alarms = np.array([[[1., 1.]], [[0., 0.]]])
        self.assertEqual(ca.repeat(w, w, cell, alarms, alarms, True)["excess_joint_alarm"].item(), .25)
        same = np.ones_like(alarms)
        self.assertEqual(ca.repeat(w, w, cell, alarms, same, True)["excess_joint_alarm"].item(), 0.)

    def test_grid(self):
        pairs = list(ca.contrasts())
        self.assertEqual(len(pairs), 14)
        self.assertEqual(len(set(pairs)), 14)
        for family, ad, ref in pairs:
            ka, a = ca.GRID[ad]
            kb, b = ca.GRID[ref]
            self.assertEqual((ka != kb, a[0] != b[0], a[1:] != b[1:]),
                             (family in ("deploy", "both"), family=="feature", family in ("train", "both")))


if __name__ == "__main__":
    unittest.main()
