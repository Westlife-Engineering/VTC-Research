"""V6. CPU-only synthetic inputs and a direct full-attention FP64 reference."""
import json
import unittest

import torch

from e002.inc_influence_op import _independent, joint_influence, window_influence


def pair(count=5, window=4, width=15):
    gen = torch.Generator().manual_seed(951)
    return [{k: torch.randn(count*window, width, generator=gen).bfloat16() for k in "qkv"}
            for _ in range(2)]


def explicit(a, b, sources, receivers, heads, window):
    """Rebuild K/V for each arm and form complete old and new attention matrices."""
    def indices(wins):
        return torch.tensor([w*window+i for w in wins for i in range(window)])

    src, recv = indices(sources), indices(receivers)
    rolled = src.view(-1, window).roll(window//2, 1).flatten()

    def split(t):
        return t.double().reshape(len(t), heads, -1).transpose(0, 1)

    q = split(a["q"])[:, recv]

    def endpoint(arm):
        k, v = a["k"].clone(), a["v"].clone()
        if "k" in arm:
            k[src] = b["k"][src]
        if "v" in arm:
            v[src] = b["v"][rolled if arm.endswith("_roll") else src]
        attn = torch.softmax((q @ split(k).transpose(1, 2)) / q.shape[-1]**0.5, -1)
        block = attn[:, :, src]
        if arm.endswith("_ind"):
            for i, head in enumerate(block):
                if head.sum() > 0:
                    attn[i, :, src] = torch.outer(head.sum(1), head.sum(0)) / head.sum()
        ctx = (attn @ split(v)).transpose(0, 1).reshape(len(recv), -1)
        return ctx, float(block.sum(-1).mean())

    base, old = endpoint("")
    control, _ = endpoint("_ind")
    result = {"mass_old": old, "mass_new": endpoint("k")[1]}
    for key in ("k", "v"):
        result[key+"_l2"] = float((b[key][src].double()-a[key][src].double()).norm(dim=-1).mean())
    for arm in ("k", "v", "kv", "k_ind", "v_ind", "kv_ind", "v_roll", "kv_roll"):
        out, _ = endpoint(arm)
        start = control if arm.endswith("_ind") else base
        result[arm] = float((out-start).norm(dim=-1).mean())
    return result


class TestInfluence(unittest.TestCase):
    def check_scores(self, actual, expected, i=0):
        self.assertEqual(set(actual), set(expected))
        for k, value in expected.items():
            self.assertAlmostEqual(actual[k][i], value, delta=3e-6*max(abs(value), .1), msg=(k, i))

    def test_every_source_and_head_batch(self):
        a, b = pair()
        expected = [explicit(a, b, [s], sorted(set(range(5))-{s}), 3, 4) for s in range(5)]
        for batch in (1, 2, 3):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                scores, checks = window_influence(a, b, heads=3, window=4, head_batch=batch)
            json.dumps((scores, checks), allow_nan=False)
            for i, row in enumerate(expected):
                self.check_scores(scores, row, i)
            self.assertEqual((checks["n_sources"], checks["n_receivers"]), (5, 16))
            self.assertEqual(checks["zero_mass_heads"], 0)
            self.assertLess(checks["max_norm_error"], 5e-7)
            self.assertLess(checks["max_row_error"], 5e-7)
            self.assertLess(checks["max_col_error_per_row"], 5e-7)
            self.assertEqual(checks["max_col_error"]/16, checks["max_col_error_per_row"])

    def test_joint_has_other_keys_and_joint_marginals(self):
        a, b = pair()
        src, recv = [3, 0], [2, 1]
        scores, checks = joint_influence(a, b, src, recv, heads=3, window=4)
        self.check_scores(scores, explicit(a, b, src, recv, 3, 4))
        self.assertEqual((checks["n_sources"], checks["n_receivers"]), (1, 8))
        # Unscored window 4 stays in all attention denominators.
        a["k"][-4:] *= 50
        changed, _ = joint_influence(a, b, src, recv, heads=3, window=4)
        self.assertNotEqual(scores["mass_old"], changed["mass_old"])
        self.check_scores(changed, explicit(a, b, src, recv, 3, 4))

    def test_source_marginals_each_head_and_zero_block(self):
        p = torch.randn(2, 3, 7, 4, generator=torch.Generator().manual_seed(3)).softmax(-1)
        mass = torch.linspace(0, 1, 42).reshape(2, 3, 7, 1)
        mass[0, 1] = 0
        mass[1, 2] *= 1e-24
        frac, row_err, col_err, zeros = _independent(p, mass)
        self.assertEqual(int(zeros), 1)
        before, after = p*mass, frac*mass
        for dim in (-1, -2):
            torch.testing.assert_close(before.sum(dim), after.sum(dim), atol=0., rtol=5e-7)
        self.assertEqual(float(row_err), float((before.sum(-1)-after.sum(-1)).abs().max()))
        self.assertEqual(float(col_err), float((before.sum(-2)-after.sum(-2)).abs().max()))

    def test_saturated_source_and_large_tied_peaks(self):
        a, b = pair(4, 2, 1)
        a["q"].fill_(1.)
        for key, levels in ((a, [2048, 4, 1, -2]), (b, [-2048, 4096, 1, -2])):
            key["k"][:, 0] = torch.tensor(levels).repeat_interleave(2)
        for tied in (False, True):
            if tied:
                a["k"].fill_(2**30)
                b["k"].fill_(2**30)
                b["k"][0] = 0.
            scores, checks = window_influence(a, b, heads=1, window=2)
            for i in range(4):
                self.check_scores(scores, explicit(a, b, [i], sorted(set(range(4))-{i}), 1, 2), i)
            if not tied:
                self.assertGreater(checks["zero_mass_heads"], 0)
                self.assertEqual(scores["mass_old"][0], 1.)
                self.assertEqual(scores["mass_new"][0], 0.)

    def test_large_conditional_on_vanishing_mass_has_no_effect(self):
        a, b = pair(2, 2, 1)
        a["q"].fill_(1.)
        a["k"].zero_()
        a["v"][2:] = 1.
        for absent, dominant in ((a, b), (b, a)):
            absent["k"][:2] = -200.
            dominant["k"][:2] = 200.
            absent["v"][:2] = 2**30
            dominant["v"][:2] = 3.
            scores, _ = window_influence(a, b, heads=1, window=2)
            self.check_scores(scores, explicit(a, b, [0], [1], 1, 2))
            self.assertEqual(scores["kv"][0], 2.)

    def test_saturation_preserves_tiny_change_in_outside_mass(self):
        a, b = pair(2, 2, 1)
        a["q"].fill_(1)
        a["k"].zero_()
        a["k"][:2] = 20.
        b["k"][:2] = 21.
        a["v"][:2] = 0.
        a["v"][2:] = 1.
        scores, _ = window_influence(a, b, heads=1, window=2)
        expected = explicit(a, b, [0], [1], 1, 2)
        self.assertGreater(expected["k"], 0.)
        self.assertAlmostEqual(scores["k"][0]/expected["k"], 1., places=5)

    def test_identity_and_no_input_mutation(self):
        a, _ = pair()
        preserved = {k: t.clone() for k, t in a.items()}
        scores, _ = window_influence(a, a, heads=3, window=4)
        for k in ("k", "v", "kv", "k_ind", "v_ind", "kv_ind", "k_l2", "v_l2"):
            self.assertEqual(scores[k], [0.]*5, k)
        self.assertEqual(scores["mass_old"], scores["mass_new"])
        self.assertGreater(min(scores["v_roll"]), 0.)
        self.assertTrue(all(torch.equal(a[k], t) for k, t in preserved.items()))

    def test_no_source_q_or_unrelated_support_leak(self):
        a, b = pair()
        scores, _ = window_influence(a, b, heads=3, window=4)
        b["q"].zero_()
        self.assertEqual(scores, window_influence(a, b, heads=3, window=4)[0])
        a["q"][:4] = 30.
        b["k"][4:] *= 11
        b["v"][4:] *= 19
        changed, _ = window_influence(a, b, heads=3, window=4)
        for key in scores:
            self.assertEqual(scores[key][0], changed[key][0], key)
        self.assertNotEqual(scores["kv"][1:], changed["kv"][1:])
        with self.assertRaises(TypeError):
            window_influence(a, b, heads=3, window=4, source_windows=[0])

    def test_fail_closed(self):
        a, b = pair()
        for src, recv in (([], [1]), ([1], []), ([1, 1], [2]), ([1], [1, 2]),
                          ([-1], [0]), ([0], [5]), ([True], [2])):
            with self.assertRaises(ValueError):
                joint_influence(a, b, src, recv, heads=3, window=4)
        for bad in (dict(b, mask=[]), dict(b, k=b["k"].float()), dict(b, v=b["v"][:-1])):
            with self.assertRaises(ValueError):
                window_influence(a, bad, heads=3, window=4)
        a["q"][0, 0] = torch.nan
        with self.assertRaises(ValueError):
            window_influence(a, b, heads=3, window=4)


if __name__ == "__main__":
    unittest.main()
