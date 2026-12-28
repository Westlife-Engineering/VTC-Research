"""Small synthetic checks. No Real-IAD files or model dependencies."""
import json
import math
import unittest

import numpy as np

from lt import normal_transfer as nt


def triple():
    row = dict(object_id="x", view_id="x0", group_id="g", support_view_ids=["y0"],
               visibility="visible", questions={})
    predictions = []
    for field in nt.FIELDS:
        labels = ["Yes", "No"] if field == "vis" else ["target", nt.io.NONE, "other"]
        letters = list("ABC"[:len(labels)])
        q = dict(option_ids=dict(zip(letters, labels)), target=0, letters=letters, question_id=field,
                 semantic_answer=labels[0], prompt=field)
        row["questions"][field] = q
        predictions.append(dict(field=field, panel=nt.PANEL, run_id="run", adapter="a", index=0,
                                layout_id=0, route="global", object_id="x", view_id="x0", group_id="g",
                                kq=64, kr=[16], kextra=0, support_view_ids=["y0"], target=0,
                                option_order=labels, logits=[0.]*len(labels), question_id=field,
                                pred="A", ce=math.log(len(labels)), prompt_sha256=nt.digest(field.encode())))
    return row, predictions


class TestTransfer(unittest.TestCase):
    def test_exact_loss(self):
        scores = {"null": math.log(5), "a": math.log(3), "b": math.log(2)}
        m, b, c, win = nt.factor(scores, "a", "null")
        self.assertAlmostEqual(m, 0.)
        self.assertAlmostEqual(b, math.log(2))
        self.assertAlmostEqual(c, math.log(5/3))
        self.assertTrue(win)
        _, b, c, win = nt.factor(scores, "null", "null")
        self.assertEqual(c, 0.)
        self.assertAlmostEqual(b, math.log(2))
        self.assertFalse(win)

    def test_extreme_and_shift(self):
        scores = {"a": -2000., "b": -2001., "null": 1000.}
        a = nt.factor(scores, "b", "null")
        b = nt.factor({k:v+1000 for k, v in scores.items()}, "b", "null")
        self.assertEqual(a, b)
        self.assertAlmostEqual(a[1]+a[2], 3001.)
        self.assertFalse(a[3])

    def test_tie_and_denominator(self):
        row, p = triple()
        x, z = nt.decode([row], [json.dumps(k) for k in p], "run", "a")
        self.assertEqual(x["singles"][0], 1)
        self.assertEqual(x["joint_strict"][0], 0)
        self.assertAlmostEqual(x["specific"][0], 2*math.log(2)/3)
        self.assertAlmostEqual(x["ce"][0], (math.log(2)+2*math.log(3))/3)
        np.testing.assert_allclose(z, [[0., math.log(2), math.log(2)]])

    def test_misalignment(self):
        for key, v in (("panel","select"), ("route","pool"), ("target",1), ("group_id","bad"),
                       ("question_id","bad"), ("option_order",[]), ("support_view_ids",[]),
                       ("ce", 1.), ("logits", [0., float("nan")])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                row, p = triple()
                p[0][key] = v
                nt.decode([row], [json.dumps(k) for k in p], "run", "a")

    def test_pairs(self):
        group = np.array([0, 0, 0, 1, 1])
        state = np.array(["visible", "normal", "invisible", "visible", "normal"])
        route = np.array([0, 0, 1, 0, 1])
        z = np.array([[0., 1, 2], [1, 1, 1], [-1, 0, 1], [25, 25, 25], [30, 30, 30]])
        idx, gap, rank = nt.pairs(z, group, state, route, "negative")
        np.testing.assert_array_equal(idx, [0, 0, 1])
        np.testing.assert_allclose(gap, [0., 1., -5.])
        np.testing.assert_allclose(rank, [.5, 1., 0.])
        np.testing.assert_allclose(nt.pairs(z, group, state, route, "normal", True)[2], [.5])
        np.testing.assert_allclose(nt.pairs(z, group, state, route, "invisible")[2], [1.])
        shifted = z + group[:, None]*100 + np.arange(3)
        np.testing.assert_allclose(nt.pairs(shifted, group, state, route, "negative")[1:], [gap, rank])

    def test_unbalanced_products(self):
        group = np.array([0, 0, 1, 2])
        values = np.array([1., 2., 3., 5.])
        w = np.array([[1, 1, 1], [2, 0, 1], [1, 2, 0]])
        np.testing.assert_allclose(nt.average(group, values, w), [11/4, 11/5, 9/4])
        overlap = np.array([True, True, False])
        np.testing.assert_allclose(nt.average(group, values, w, overlap), [2.25, 1.5, 2.5])
        with self.assertRaises(ValueError):
            nt.average(group, values, np.array([[0, 0, 3]]), overlap)

    def test_paired_interaction(self):
        stats = {}
        for arch in nt.ARCHES:
            for arm in nt.ARMS:
                values = np.array([0., 1., 0.]) if arm == "camera" else np.array([1., 0., 1.])
                stats[arch, arm] = {("visible", "singles"): (3, np.r_[values.mean(), values], values)}
        m, t, interaction = nt.contrasts(1056, stats)
        self.assertEqual((m["up"], m["down"]), (2, 1))
        self.assertAlmostEqual(t["delta"], 1/3)
        self.assertEqual((interaction["delta"], interaction["lo"], interaction["hi"]), (0., 0., 0.))

    def test_source_digest(self):
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            nt.verified(nt.Path(__file__).resolve(), "0"*64)

    def test_signed_strength(self):
        z = np.array([[-1000., 80., 20.], [-1., 0., 2.]])
        signed, strength = nt.confidence(z, np.array([True, False]))
        expected = np.logaddexp(0., np.array([-z[0], z[1]])).mean(1)
        np.testing.assert_allclose(signed+strength, expected)
        np.testing.assert_allclose(nt.confidence(-z, np.array([True, False]))[1], strength)

    def test_first_answer_groups(self):
        z = np.zeros((4, 3))
        terms = nt.response_terms(z, np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))
        np.testing.assert_allclose(terms["vis_both_miss"], [math.log(2), 0, 0, 0])
        np.testing.assert_allclose(terms["vis_switch"], [0, math.log(2), math.log(2), 0])
        np.testing.assert_allclose(terms["vis_both_alarm"], [0, 0, 0, math.log(2)])
