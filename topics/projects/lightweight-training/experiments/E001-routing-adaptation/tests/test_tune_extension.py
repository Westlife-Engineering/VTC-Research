"""CPU tests of frozen inputs, schedule controls and metadata-only diagnostics."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from lt import tune_extension as te


def obs(camera, loc, code="HS", vis="visible"):
    return dict(category="product", camera=camera, loc=loc, code=code, visibility=vis,
                support_view_ids=[camera], questions={"loc": {"prompt": "fixed"}})


class TuneExtension(unittest.TestCase):
    def test_locked_inputs(self):
        root = Path(os.environ["LT_ROOT"])/"manifests"
        p = te.inputs(root)
        query = [r["group_id"] for rows in p.values() for r in rows]
        self.assertEqual(len(set(query)), 2688 + 2304 + 384)
        self.assertTrue(set(query).isdisjoint(g for rows in p.values() for r in rows
                                              for g in r["support_group_ids"]))
        with patch.dict(te.A2, {"a2_random_768": "0"*64}):
            with self.assertRaises(AssertionError):
                te.inputs(root)

    def test_draft_only(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""):
            with self.assertRaises(ValueError):
                te.run("generate", "/x", "/x/manifests")

    def test_order_controls(self):
        plans = te.orders()
        self.assertEqual(plans, te.orders())
        original, random, mixed = (plans[f"tune_{k}_1536"] for k in ("plus", "random", "mixed"))
        self.assertEqual(original, list(range(1536)))
        self.assertEqual(random[:384], plans["tune_random_384"])
        self.assertNotEqual(random, original)
        for order in (random, mixed):
            self.assertEqual(sorted(order), original)
            for i in range(0, 1536, 4):
                self.assertEqual(len({j//4 for j in order[i:i+4]}), 1)
        for n in (384, 768, 1152, 1536):
            self.assertEqual(sorted(random[:n]), original[:n])
        self.assertNotEqual(sorted(mixed[:384]), original[:384])

    def test_prior_boundaries(self):
        train = [obs("a", "ul"), obs("a", "ur"), obs("b", "lr"), obs("c", "ll"), obs("c", "ll")]
        test = [obs(k, "ur") for k in "abcd"] + [obs("c", "ll", vis="normal")]
        stats = te.comparison(train, test, "loc")
        self.assertEqual((stats["n"], stats["seen"], stats["correct"]), (4, 1, 0))
        for s in ("tie", "singleton", "unique", "fallback"):
            self.assertEqual(stats["strata"][s], 1)
        self.assertEqual(stats, te.comparison(train[::-1], test[::-1], "loc"))

    def test_dominant_prior_changes(self):
        a = [obs("a", "ul"), obs("a", "ul")]
        b = a + [obs("a", "ur", "AK")]*3
        test = [obs("a", x) for x in ("ul", "ur", "ll")] + [obs("b", "ul")]
        other = te.disagreements(a, b, test, "loc")
        self.assertEqual((other["positive"], other["both_unique"], other["same_and_wrong"]), (4, 3, 0))
        for code in ("00", "01", "10"):
            self.assertEqual(other["correct_"+code], 1)
        cond = te.disagreements(a, b, test, "loc", "code")
        self.assertEqual((cond["same_and_wrong"], cond["correct_11"]), (2, 1))
        with self.assertRaises(AssertionError):
            te.disagreements(b, a, test, "loc")

    def test_pair_conditions(self):
        data = [obs("a", "ul"), obs("a", "ur"), obs("a", "ur", "AK"), obs("b", "ll")]
        self.assertEqual(te.contrasts(data, "loc"), dict(pairs=2, distinct_objects=3, same_type=1,
                                                          same_location=0, identical_prompt=2))
        data[0]["support_view_ids"] = ["wrong"]
        with self.assertRaises(ValueError):
            te.contrasts(data, "loc")


if __name__ == "__main__":
    unittest.main()
