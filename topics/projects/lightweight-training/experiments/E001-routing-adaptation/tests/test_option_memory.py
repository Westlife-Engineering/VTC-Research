"""Synthetic tests only. No model, prediction archive or holdout needed."""
import copy
import unittest

import numpy as np

from lt import option_memory as om


class LetterEffects(unittest.TestCase):
    def test_target_loss_and_common_shifts_do_not_imply_preference(self):
        # Imbalanced letter and semantic frequencies. Add arbitrary per-item constants.
        rng = np.random.default_rng(43)
        n = 80
        letters = np.stack([rng.permutation(5)[:3] for _ in range(n)])
        semantics = np.stack([rng.permutation(4)[:3] for _ in range(n)])
        delta = np.zeros((n, 4, 3))
        delta[:, 0] = -2
        delta[:, 1:, 1:] += (letters + semantics * .75)[..., None]
        delta[:, 1, 2] += .125
        delta += rng.normal(size=(n, 1, 3))
        draws = rng.integers(n, size=(25, n))
        result = om.estimates(letters, semantics, delta, draws)
        np.testing.assert_allclose(result[0, 0], -2, atol=1e-12)
        np.testing.assert_allclose(result[1, 0], 0, atol=1e-12)
        self.assertGreater(abs(result[1, 1, 0]), .01)
        np.testing.assert_allclose(result[2, :2], 0, atol=1e-12)
        np.testing.assert_allclose(result[2, 2], .125, atol=1e-12)

    def test_matches_explicit_regression_on_resampled_items(self):
        rng = np.random.default_rng(4)
        n = 30
        z = rng.normal(size=(n, 4, 2))
        x = np.stack([rng.permutation(5)[:3] for _ in range(n)])
        s = np.stack([rng.permutation(4)[:3] for _ in range(n)])
        draw = rng.integers(n, size=n)
        got = om.estimates(x, s, z, [draw])
        design = np.column_stack((np.tile([1, 0, 0], n), np.repeat(np.eye(n), 3, axis=0),
                                  np.eye(5)[x[draw].ravel()], np.eye(4)[s[draw].ravel()]))
        ref = np.linalg.lstsq(design, z[draw, 1:].reshape(-1, 2), rcond=None)[0][0]
        np.testing.assert_allclose(got[2, :, 1], ref, atol=1e-12)

    def test_aliased_letter_rejected(self):
        letters = np.tile([0, 1, 2], (8, 1))
        with self.assertRaisesRegex(ValueError, "not identifiable"):
            om.estimates(letters, letters, np.zeros((8, 4, 1)), [np.arange(8)])


def fixture():
    q = dict(question_id="a", prompt="old", semantic_answer="x", letters=list("ABCDE"),
             target=0, answer="A", option_ids=dict(zip("ABCDE", ["x", "y", "z", "w", om.NONE])))
    row = dict(group_id="g", object_id="g", category="c", view_id="g/1", support_view_ids=["u"],
               questions={"loc": q})
    changed = copy.deepcopy(row)
    changed["questions"]["loc"].update(answer="C", target=2, prompt="new",
                                       option_ids=dict(zip("ABCDE", ["w", "y", "x", "z", om.NONE])))
    return row, changed


class Alignment(unittest.TestCase):
    def test_cutoff_and_old_null(self):
        old, new = fixture()
        self.assertEqual(om.subset([old], {"g": (1536, new)}, 576, "loc", False), ([], 0, 0))
        rows, count, dropped = om.subset([old], {"g": (1536, new)}, 672, "loc", False)
        self.assertEqual((count, dropped), (1, 0))
        self.assertEqual(rows[0]["letters"], [2, 1, 3])
        self.assertEqual(rows[0]["semantics"], ["z", "y", "w"])
        old["questions"]["loc"]["option_ids"].update(C=om.NONE, E="z")
        self.assertEqual(om.subset([old], {"g": (0, new)}, 576, "loc", False), ([], 1, 1))

    def test_semantic_mismatch(self):
        old, new = fixture()
        new["questions"]["loc"]["semantic_answer"] = "y"
        with self.assertRaisesRegex(ValueError, "re-exposure"):
            om.subset([old], {"g": (0, new)}, 576, "loc", False)

    def test_archived_order_logits_and_mapping(self):
        old, _ = fixture()
        p = dict(index=0, layout_id=576, panel="fit_anchor192", run_id="r", adapter="a",
                 group_id="g", object_id="g", view_id="g/1", support_view_ids=["u"], route="global",
                 kq=64, kr=[16], kextra=0, field="loc", question_id="a", target=0,
                 option_order=["x", "y", "z", "w", om.NONE], prompt_sha256=om.digest(b"old"),
                 logits=[0]*5, ce=np.log(5), pred="A", first_id=32, length=157)
        om.validate_prediction(p, old, 0, "loc", "r", "a")
        for k, v in dict(index=1, target=1, panel="other", option_order=p["option_order"][::-1],
                         logits=[1]*4+[np.nan], ce=1, pred="B", route="pool").items():
            with self.subTest(k=k), self.assertRaises(ValueError):
                om.validate_prediction({**p, k:v}, old, 0, "loc", "r", "a")


if __name__ == "__main__":
    unittest.main()
