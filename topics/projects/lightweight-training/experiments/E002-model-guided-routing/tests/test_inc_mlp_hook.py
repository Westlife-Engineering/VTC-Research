"""Small CPU towers with real BF16 projections. No data, weights or GPU."""
import hashlib
import json
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from e002 import inc_mlp_hook as m


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(8, 16)
        self.up_proj = nn.Linear(8, 16)
        self.act_fn = nn.SiLU()
        self.down_proj = nn.Linear(16, 8)

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def tower():
    return SimpleNamespace(spatial_merge_unit=4, blocks=[
        SimpleNamespace(mlp=MLP().bfloat16().eval()) for _ in range(32)])


def shared(x):
    q = x[-2304:].unflatten(0, (576, 4))
    avg = q.float().mean(dim=1).bfloat16().repeat_interleave(4, dim=0)
    return torch.cat([x[:-2304], avg])


def dist(x, y):
    return (x[-2304:].float()-y[-2304:].float()).reshape(576, -1).norm(dim=1)


def digest(x):
    buf = x[:, ::x.size(1)//8].contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(buf).hexdigest()


def reference(mlp, x, mode):
    """Explicit branch equations. e/f share no inputs from a different pass."""
    gate = nn.functional.silu(mlp.gate_proj(x))
    up = mlp.up_proj(x)
    orig = mlp.down_proj(gate * up)
    gc = nn.functional.silu(mlp.gate_proj(shared(x)))
    uc = mlp.up_proj(shared(x))
    g = {"b":gc, "g":gc, "e":gc, "p":shared(gate)}.get(mode, gate)
    u = uc if mode in ("u", "f", "b") else up
    out = mlp.down_proj(g * u)
    doses = None
    if mode in ("e", "f"):
        raw = [mlp.down_proj(gc * up), mlp.down_proj(gate * uc)]
        a, b = [dist(y, orig) for y in raw]
        matched = []
        for y, d in zip(raw, (a, b)):
            target = torch.minimum(a, b)
            scale = torch.ones_like(d)
            mask = d > target
            scale[mask] = target[mask]/d[mask]
            q = orig[-2304:].float()
            # A unit multiplier must leave the BF16 projection intact.
            # Subtracting and restoring a larger original can lose low bits.
            v = y.clone()
            take = mask.repeat_interleave(4)
            dif = y[-2304:][take].float() - q[take]
            v[-2304:][take] = (q[take] + scale[mask].repeat_interleave(4)[:, None] * dif).bfloat16()
            matched.append(v)
        out = matched[int(mode == "f")]
        doses = [(a, b), [dist(y, orig) for y in matched]]
    parts = dict(input=x, gate=gate, up=up, product=gate*up, output=orig,
                 gate_new=g, up_new=u, product_new=g*u, output_new=out)
    return parts, doses


class HookTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1776)
            self.vi = tower()
            self.x = torch.randn(4608, 8).bfloat16()
            self.x[-4:] = 0  # A zero-dose cell must not participate in ratios.

    def check_balance(self, item, expected):
        if expected is None:
            self.assertIsNone(item)
            return
        for stage, (a, b) in zip(("before", "after"), expected):
            vals = item[stage]
            valid = (a > 0) & (b > 0)
            self.assertEqual(vals["zero_g"], int((a == 0).sum()))
            self.assertEqual(vals["zero_u"], int((b == 0).sum()))
            self.assertEqual(vals["n"], int(valid.sum()))
            ratio = torch.minimum(a, b)[valid]/torch.maximum(a, b)[valid]
            self.assertAlmostEqual(vals["ratio_mean"], float(ratio.mean()), places=5)
            self.assertAlmostEqual(vals["ratio_min"], float(ratio.min()), places=5)
            self.assertEqual(vals["within_1pct"], int((ratio >= .99).sum()))

    @torch.inference_mode()
    def test_stock_and_six_interventions(self):
        for ad in (False, True):
            first = {}
            for mode in m.MODES:
                with self.subTest(ad=ad, mode=mode), m.patch(self.vi, mode, ad) as trace:
                    x = self.x if ad else self.x[-2304:]
                    for layer in range(25, 32):
                        mlp = self.vi.blocks[layer-1].mlp
                        original = x.clone()
                        parts, doses = reference(mlp, x, mode)
                        y = mlp(x)
                        self.assertTrue(torch.equal(original, x))
                        self.assertTrue(torch.equal(y.view(torch.int16), parts["output_new"].view(torch.int16)))
                        rec = trace[-1]
                        self.assertEqual((rec["mode"], rec["calls"], rec["layer"]), (mode, 1, layer))
                        self.assertEqual((rec["rows"], rec["width"], rec["hidden"]), (len(x), 8, 16))
                        self.assertTrue(rec["support_equal"])
                        self.assertIs(rec["rebuilt_equal"], True if mode == "a" else None)
                        self.assertEqual(rec["sha256"], {k:digest(t) for k,t in parts.items()})
                        self.check_balance(rec["balance"], doses)
                        for key in ("product", "output"):
                            d = dist(parts[key], parts[key+"_new"])
                            self.assertEqual(rec[key]["changed"], int((d > 0).sum()))
                            self.assertAlmostEqual(rec[key]["l2"], float(d.norm()), places=5)
                            self.assertAlmostEqual(rec[key]["max_cell_l2"], float(d.max()), places=5)
                            scale = parts[key][-2304:].float().norm()
                            self.assertAlmostEqual(rec[key]["relative"], float(d.norm()/scale), places=5)
                        if ad:
                            self.assertTrue(torch.equal(y[:2304], parts["output"][:2304]))
                        if layer == 25:
                            self.assertEqual(rec["output"]["changed"], 0 if mode == "a" else 575)
                            first[mode] = rec["sha256"]["output_new"]
                        x = x + y
                    self.assertEqual(len(trace), 7)
                    json.dumps(trace, allow_nan=False)
                self.assert_clean()
            self.assertEqual(len(set(first.values())), 7)

    def assert_clean(self):
        self.assertFalse(any(block.mlp._forward_hooks for block in self.vi.blocks))

    @torch.inference_mode()
    def test_zero_dose_and_roundoff(self):
        q = torch.zeros_like(self.x[-2304:])
        for mode in ("e", "f"):
            with m.patch(self.vi, mode, False) as trace:
                for block in self.vi.blocks[24:31]:
                    block.mlp(q)
            for entry in trace:
                self.assertEqual(entry["output"]["changed"], 0)
                for stage in entry["balance"].values():
                    self.assertIsNone(stage["ratio_mean"])
                    self.assertIsNone(stage["ratio_min"])
                    self.assertEqual(stage["n"], 0)
        # If only one branch changes, the matched change is exactly zero.
        one = torch.ones_like(q)
        for mode in ("e", "f"):
            out, meta = m._balance(one, q, one, mode)
            self.assertTrue(torch.equal(out, one))
            self.assertEqual(meta["after"]["zero_g"], 576)
            self.assertEqual(meta["before"]["zero_g"], 0)
        # Match a large first-coordinate shift to a tiny shift at a zero
        # coordinate. BF16 erases only the former after it is rescaled.
        one[:, 1] = 0
        g, u = one.clone(), one.clone()
        g[:, 0], u[:, 1] = 2, .0001
        _, meta = m._balance(one, g, u, "e")
        self.assertEqual(int(meta["after"]["zero_g"]), 576)
        self.assertEqual(int(meta["after"]["zero_u"]), 0)

    @torch.inference_mode()
    def test_validation_and_cleanup(self):
        vi, q = self.vi, self.x[-2304:]
        for mode, ad, layers, x, reason in (
            ("bad", False, [], q, "mode"),
            ("g", False, [25, 26], q, "missing"),
            ("g", False, [26], q, "order"),
            ("g", False, [25, 25], q, "order"),
            ("g", True, [25], q, "shape"),
            ("a", False, [25], q[:-1], "shape"),
            ("u", False, [25], q.float().bfloat16().fill_(float("nan")), "nonfinite"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                with m.patch(vi, mode, ad):
                    for layer in layers:
                        vi.blocks[layer-1].mlp(x)
            self.assert_clean()
        # An independent earlier hook corrupts the original AD support.
        mlp = vi.blocks[24].mlp
        def corrupt(module, args, out):
            out[0, 0] += 10
        handle = mlp.register_forward_hook(corrupt)
        try:
            for mode, reason in (("a", "reconstruction"), ("g", "support changed")):
                with self.assertRaisesRegex(ValueError, reason), m.patch(vi, mode, True):
                    mlp(self.x)
                self.assertEqual(len(mlp._forward_hooks), 1)
        finally:
            handle.remove()
        self.assert_clean()
        self.assertFalse(m._same(torch.tensor([-0.], dtype=torch.bfloat16),
                                 torch.tensor([0.], dtype=torch.bfloat16)))
        with self.assertRaisesRegex(RuntimeError, "original"), m.patch(vi, "f", False):
            raise RuntimeError("original exception")
        self.assert_clean()


if __name__ == "__main__":
    unittest.main()
