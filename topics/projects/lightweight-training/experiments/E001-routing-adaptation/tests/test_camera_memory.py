"""CPU-only counterexamples for the DScale3u training diagnostic."""
import math
import unittest

from lt import camera_memory as cm

A, B, C, D = cm.io.QUADS
NONE = cm.io.NONE


def question(order):
    ids = dict(zip("ABCDE", order, strict=True))
    q = dict(option_ids=ids, letters=list(ids), target=order.index(A),
             question_id="qid", prompt="menu", semantic_answer=A)
    scores = {A: 1., B: 2., C: 0., D: 0., NONE: -3.}
    p = dict(option_order=order, target=order.index(A), question_id="qid", prompt_sha256=cm.digest(b"menu"),
             logits=[scores[k] for k in order], pred="ABCDE"[order.index(B)],
             ce=math.log(sum(math.exp(v) for v in scores.values()))-scores[A])
    return q, p


class CameraTest(unittest.TestCase):
    def test_semantics_under_permutation(self):
        x = cm.decode(*question([A, B, C, D, NONE]))
        y = cm.decode(*question([NONE, C, B, A, D]))
        self.assertEqual(x[:2], y[:2])
        self.assertEqual(x[1], B)
        self.assertAlmostEqual(x[2], y[2])

    def test_bad_prediction(self):
        q, p = question([A, B, C, D, NONE])
        for change in (dict(pred="A"), dict(option_order=[B, A, C, D, NONE]), dict(ce=0),
                       dict(prompt_sha256="other"), dict(target=1), dict(question_id="other")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                cm.decode(q, dict(p, **change))
        self.assertIsNone(cm.decode(q, dict(p, pred="?"))[1])

    def test_shift_and_null_do_not_change_differences(self):
        x = {A: 3., B: 1., C: 2., D: 0., NONE: 2.}
        y = {A: 4., B: 5., C: 4., D: 2., NONE: -40.}
        r = cm.contrasts(A, B, (x, A), (y, B))
        self.assertEqual((r["b_a"], r["b_u"], r["a_u"]), (3., 2., -1.))
        self.assertTrue(r["loss"] and r["correct_to_b"] and not r["wrong_to_b"])
        with self.assertRaises(ValueError):
            cm.contrasts(A, A, (x, A), (y, B))

    def test_tied_winners(self):
        scores = dict.fromkeys([A, B, C, D, NONE], 0.)
        for p in (A, B, C, NONE, None):
            for q in (A, B, D, NONE, None):
                row = cm.contrasts(A, B, (scores, p), (scores, q))
                self.assertEqual(row["accuracy_pp"], 100*(row["gain"]-row["loss"]))
                self.assertEqual(row["b_choice_pp"], 100*(row["correct_to_b"]+row["wrong_to_b"]-row["left_b"]))
        self.assertTrue(cm.contrasts(A, B, (scores, C), (scores, B))["wrong_to_b"])

    def test_clustered_bootstrap_and_item_mean(self):
        group = ["a", "a", "b"]
        obs = [dict(z=v, hit=v == 1.) for v in (1., -1., 2.)]
        out = cm.paired(group, obs)
        self.assertAlmostEqual(out["z"], 2/3)
        self.assertEqual((out["z_lo"], out["z_hi"], out["hit"]), (0., 2., 1))
        self.assertEqual(cm.paired(group, obs), out)
        with self.assertRaises(ValueError):
            cm.paired(["a"]*3, obs)

    def test_timing_and_filter(self):
        anchors = [dict(category=x, visibility="visible", loc=A) for x in "ababab"]
        visits = {0: 385, 1: 576, 2: 577, 3: 672, 4: 576}
        switches = dict.fromkeys(range(4), B)
        pred = [(dict.fromkeys([A, B, C, D, NONE], 0.), A)] * len(anchors)
        data = {(net, m, t): pred for net in cm.ARCHES for m in cm.MODES for t in cm.STEPS}
        data.update({(net, "original", 384): pred for net in cm.ARCHES})
        rows, counts = cm.analyze(anchors, visits, switches, data)
        self.assertEqual([d["changed"] for d in counts], [2, 4])
        self.assertTrue(all(r["n"] == (4 if r["group"] == "all" else 2) for r in rows))
        self.assertFalse(any(r["step"] == 576 and r["group"] == "all" for r in rows))

    def test_timing_interaction(self):
        anchors = [dict(category=x, loc=A) for x in "abab"]
        visits = {0: 385, 1: 576, 2: 577, 3: 672}
        switches = dict.fromkeys(range(4), B)

        def predictions(b):
            return [({A: 10., B: float(x), C: 0., D: 0., NONE: -1.}, A) for x in b]

        data = {}
        for net in cm.ARCHES:
            for step in cm.STEPS:
                data[net, "replay", step] = predictions([0]*4)
            data[net, "camera", 576] = predictions([2, 3, 0, 1])
            data[net, "camera", 672] = predictions([3, 4, 4, 5])
        rows = cm.timing(anchors, visits, switches, data)
        expected = dict(early_minus_late_576=2, early_change=1, late_change=4, late_minus_early_change=3)
        for r in rows:
            value = 0 if r["metric"] == "a_u" else expected[r["contrast"]]
            self.assertEqual((r["estimate"], r["lo"], r["hi"]), (value,)*3)
