"""A10e. Enumerate hidden labels on synthetic menus and differentiate A10 on CPU."""
import math
import unittest

import torch

from lt.null_gradient import MODES, correction


def vec(*xs):
    return torch.tensor(xs, dtype=torch.float64)


def joint(p, q):
    return torch.cat((vec(1 - p), p * q))


def gradients(p, q, mode):
    """Rows = possible labels. Column zero = null. Approach boundaries from inside."""
    eps = 1e-13
    approx = q.clamp_min(eps)
    logits = joint(min(max(p, eps), 1 - eps), approx / approx.sum()).log().requires_grad_()
    rows = []
    for y in range(len(logits)):
        loss = -logits.log_softmax(0)[y]
        if isinstance(mode, torch.Tensor):
            # Shared allocation beyond the A10 arms. Stop the coefficient gradient.
            gap = logits.detach().softmax(0)[1:].sum() - int(y > 0)
            delta = gap * (mode - logits[1:].detach().softmax(0))
            loss = loss + (logits[1:] - logits[1:].detach()) @ delta
        elif mode == "both" or mode in (("positive",) if y else ("negative", "matched_negative")):
            loss = loss + correction(logits, 0, y > 0, mode == "matched_negative")
        else:
            assert mode == "ce" or mode in MODES
        rows.append(torch.autograd.grad(loss, logits)[0])
    return torch.stack(rows)


class Stationary(unittest.TestCase):
    def close(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=2e-12)

    def zero(self, a, r, p, q, mode):
        self.assertTrue(0 <= p <= 1 and q.min() >= 0)
        self.assertAlmostEqual(float(q.sum()), 1)
        self.close(joint(a, r) @ gradients(p, q, mode), vec(*([0] * (1 + len(r)))))

    def test_expected_gradients(self):
        gen = torch.Generator().manual_seed(41)
        for c in (1, 2, 4, 8):
            u = torch.ones(c, dtype=torch.double) / c
            for a, p in ((.3, .68), (.8, .09), (.5, .5)):
                r, q = torch.randn(2, c, dtype=torch.double, generator=gen).softmax(1)
                scale = math.sqrt((1 + q @ q) / (1 + 1 / c))
                for mode, neg, pos in [
                    ("ce", q, q), ("negative", u, q), ("positive", q, u),
                    ("both", u, u), ("matched_negative", scale * u, q),
                ]:
                    g = (1-a)*p*neg + a*(p-1)*pos + a*(q-r)
                    actual = joint(a, r) @ gradients(p, q, mode)
                    self.close(actual, torch.cat((-g.sum().view(1), g)))

    def test_internal_roots(self):
        a, r = .5, vec(.7, .3)
        for mode in ("ce", "both", vec(.6, .4)):
            self.zero(a, r, a, r, mode)
        self.zero(a, r, a, vec(.9, .1), "negative")
        self.zero(a, r, a, vec(19/30, 11/30), "positive")
        # At a=1/2, p + sqrt(p^2 + D) = 1.
        p = (1 - .08/1.5) / 2
        self.zero(a, r, p, .5 + (r-.5)/p, "matched_negative")
        for mode in ("negative", "positive", "matched_negative"):
            g = joint(a, r) @ gradients(a, r, mode)
            self.assertGreater(float(g.norm()), .05)
        for mode in ("ce", *MODES):
            self.zero(.2, vec(.5, .5), .2, vec(.5, .5), mode)

    def test_feasibility_thresholds(self):
        r, b = vec(.74, .26), .48
        self.zero(.5, r, .5, vec(.98, .02), "negative")
        self.zero(b, r, b, vec(1, 0), "negative")
        # At p=a even the minimum attainable rare coordinate gradient is positive.
        g = joint(.4, r) @ gradients(.4, vec(1, 0), "negative")
        self.assertGreater(float(g[2]), .01)
        D = float((r-.5).square().sum()) / 1.5
        t = math.sqrt(b*b + D)
        threshold = t / (1-b+t)
        self.zero(threshold, r, b, vec(1, 0), "matched_negative")
        self.assertGreater(threshold, .5)
        self.assertLess((1-D)/2, b)
        self.assertLess(.5 + (r[1]-.5)/((1-D)/2), 0)

    def test_boundary_limits(self):
        r, q = vec(1, 0), vec(.4, .6)
        for mode in ("ce", *MODES):
            self.zero(0, q, 0, r, mode)
            self.zero(1, r, 1, r, mode)
        for mode in ("ce", "both"):
            self.zero(.5, r, .5, r, mode)
        self.zero(.5, r, .5, vec(5/6, 1/6), "positive")

    def test_second_moment_and_projection(self):
        a, r = .5, vec(.8, .2)
        weights = joint(a, r)
        u, w = vec(.5, .5), vec(.95, .05)
        for mode, alloc in [("ce", r), ("both", u), (w, w)]:
            rows = gradients(a, r, mode)
            expected = a*(1-a)*(1+alloc@alloc) + a*(1-r@r)
            self.close(weights @ rows.square().sum(1), expected)
        J = vec(.8, 1, 0)
        ce, both = (gradients(a, r, mode) for mode in ("ce", "both"))
        self.assertLess(weights @ both.square().sum(1), weights @ ce.square().sum(1))
        diff = weights @ ((both @ J).square() - (ce @ J).square())
        self.assertAlmostEqual(float(diff), .0225)


if __name__ == "__main__":
    unittest.main()
