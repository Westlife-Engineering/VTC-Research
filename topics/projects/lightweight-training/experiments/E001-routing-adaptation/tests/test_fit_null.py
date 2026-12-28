"""Tests for A6g loss identities, subset denominators and paired contrasts."""
import unittest

import numpy as np

from lt import fit_null as fn
from lt.score_io import NONE


class NullFactor(unittest.TestCase):
    def test_shift_permute_and_extreme(self):
        ids = ["x", NONE, "y"]
        z = np.log([.1, .7, .2])
        np.testing.assert_allclose(fn.factor(ids, z, 0, True), -np.log([.3, 1/3]))
        np.testing.assert_allclose(fn.factor(ids[::-1], z[::-1]+80, 2, True), -np.log([.3, 1/3]))
        np.testing.assert_allclose(fn.factor(ids, z, 1, False), [-np.log(.7), 0.])
        np.testing.assert_allclose(fn.factor(ids, [-2000, 3000, -2000], 0, True),
                                   [5000-np.log(2), np.log(2)])
        for bad in (["x", NONE, NONE], ["x", "z", "y"], [NONE, "x", "y"]):
            with self.assertRaises(ValueError):
                fn.factor(bad, z, 0, True)

    def test_identity(self):
        rows, preds, ref = [], [], {}
        menus = {"vis": (["Yes", "No"], [.25, .75]), "type": (["a", NONE, "b"], [.2, .5, .3]),
                 "loc": ([NONE, "a", "b"], [.6, .1, .3])}
        for i, (state, targets) in enumerate((("visible", (0, 0, 1)), ("normal", (1, 1, 0)))):
            qs = {}
            for (name, (ids, prob)), y in zip(menus.items(), targets):
                qid = str(i)+name
                qs[name] = dict(question_id=qid, letters=list(range(len(ids))), option_ids=ids, target=y)
                preds.append(dict(question_id=qid, field=name, option_order=ids, target=y, logits=np.log(prob)))
                ref.setdefault(name+"_ce", np.zeros(2))[i] = -np.log(prob[y])
            rows.append(dict(questions=qs, visibility=state))
        ref["ce"] = np.mean(list(ref.values()), axis=0)
        x, err = fn.decompose(rows, iter(preds), ref)
        self.assertLess(err, 1e-14)
        np.testing.assert_allclose(x[0, :5], -np.log([.25, .5, .4, .4, .25])/3)
        np.testing.assert_allclose(x[1, :5], -np.log([.75, .5, .6, 1., 1.])/3)
        ref["ce"] += np.array([.01, -.01])
        with self.assertRaisesRegex(ValueError, "identity"):
            fn.decompose(rows, iter(preds), ref)

    def test_paired(self):
        y = np.array(["visible", "normal", "visible", "invisible", "normal", "invisible"])
        w = np.array([[1]*6, [2, 2, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]])
        x = np.zeros((6, 8))
        x[:, 3] = x[:, 6] = x[:, 7] = [1, 0, 4, 0, 0, 0]
        stats, chosen = {}, {}
        for a in fn.fc.ARCHES:
            chosen[a, "original"], chosen[a, "repeat"] = 384, 192
            for phase, s in (("repeat", 96), ("repeat", 192), ("repeat", 384), ("original", 384)):
                k = fn.fc.key(a, phase, s)
                scale = 1 if phase == "repeat" else (4 if a == "t320" else 2)
                stats[k] = fn.estimates(scale*x, y, w)
        effects = list(fn.effects(stats, chosen))
        row, = [r for r in effects if r["metric"] == "conditional_per_question"
                and r["policy"] == "selected" and r["contrast"] == "relative_to_m512"]
        self.assertEqual((row["steps"], row["delta"], row["draws"]), ("384/192/384/192", 7.5, 2))
        np.testing.assert_allclose([row["lo"], row["hi"]], np.quantile([6, 7.5], [.025, .975]))


if __name__ == "__main__":
    unittest.main()
