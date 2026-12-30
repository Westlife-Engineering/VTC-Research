"""V7 CPU tests. Explicit FP64 attention by receiver and head, no model or data."""
import copy
import json
import unittest

import torch

from e002 import inc_compete_op as op
from e002.runlog import tensor_digest


def fixture(rows=96, width=15):
    generator = torch.Generator().manual_seed(1729)

    def value():
        return torch.randn(rows, width, generator=generator).bfloat16()

    banks = [{k: value() for k in "qkv"} for _ in range(3)]
    cells = torch.tensor([0, 4, 8, 13, 16, 21, 3, 7, 11, 15, 17, 22])
    indices = (cells[:, None]*4 + torch.arange(4)).flatten()
    # Deliberately distinct from the FP32 reconstruction, including -0.
    context = value()
    context[0, 0] = -0.
    return *banks, context, indices


def reference(query, ref, wrong, context, indices, *, heads, window):
    """Gather only outside keys, then split a *single* joint partition."""
    dim = context.size(1)//heads
    expected = {a: [] for a in op.ARMS}
    for h in range(heads):
        sl = slice(h*dim, (h+1)*dim)
        rows = []
        for i in indices.tolist():
            keep = [j for j in range(len(context)) if j//window != i//window]
            q = query["q"][i, sl].double()

            def scores(bank):
                return bank["k"][:, sl].double() @ q / dim**.5

            x, r, w = map(scores, (query, ref, wrong))
            p = x.softmax(0)[keep].sum()
            x, r, w = x[keep], r[keep], w[keep]
            a, b = torch.cat((x, r)).softmax(0).chunk(2)
            alpha = b.sum()
            u = (a/a.sum()) @ query["v"][keep, sl].double()
            v = (b/alpha) @ ref["v"][keep, sl].double()
            z = w.softmax(0) @ wrong["v"][keep, sl].double()
            wrong_alpha = torch.cat((x, w)).softmax(0).chunk(2)[1].sum()
            rows.append((p, alpha, v-u, z-u, wrong_alpha, x.logsumexp(0), r.logsumexp(0)))
        p, alpha, change, other, wa, lx, lr = map(torch.stack, zip(*rows))
        unit = p[:, None]*change
        rms = (unit*alpha[:, None]).norm()/unit.norm()
        shifted = torch.cat((alpha[24:], alpha[:24]))
        matched = other * (change.norm(dim=1)/other.norm(dim=1))[:, None]
        gates = dict(y=alpha, m=alpha.mean().expand(48), e=rms.expand(48),
                     s=shifted, q=(lr.mean()-lx).sigmoid(), w=wa, d=alpha)
        for arm, gate in gates.items():
            step = (p*gate)[:, None]*(matched if arm == "d" else change)
            result = context[indices, sl].double() + step
            expected[arm].append((result.bfloat16(), gate.sum(), (gate*p).sum(), step.square().sum()))
    return expected


class TestCompete(unittest.TestCase):
    kwargs = dict(heads=3, window=16)

    def test_all_controls_against_direct_fp64(self):
        sample = fixture()
        before = copy.deepcopy(sample)
        *_, context, idx = sample
        expected = reference(*sample, **self.kwargs)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            outputs, witness = op.build(*sample, **self.kwargs)
        saved = json.loads(json.dumps(witness, allow_nan=False))
        dose = op.validate(saved, idx.tolist(), rows=96, width=15, **self.kwargs)
        self.assertEqual(list(outputs), list("ymesqwd"))
        self.assertEqual(witness["base_sha"], tensor_digest(context[idx]))
        self.assertGreater(witness["stock_max_abs"], 1.)
        self.assertLess(witness["joint_max_abs"], 2e-6)
        self.assertEqual(witness["local_leak_max"], 0.)
        self.assertEqual(witness["d_skipped"], 0)
        self.assertEqual(len(set(d["sha"] for d in dose.values())), 7)
        for arm, obs in outputs.items():
            want, sums, masses, energy = zip(*expected[arm])
            target = torch.cat(want, dim=1)
            # Allow one BF16 rounding boundary for FP32 vs FP64 calculations.
            torch.testing.assert_close(obs, target, rtol=.008, atol=1e-6)
            d = dose[arm]
            self.assertEqual(d["sha"], tensor_digest(obs))
            self.assertEqual(d["changed_rows"], int((obs != context[idx]).any(1).sum()))
            for k, v in (("head_alpha_sum", sums), ("head_mass", masses), ("head_energy", energy)):
                torch.testing.assert_close(torch.tensor(d[k]).double(), torch.stack(v), atol=1e-6, rtol=2e-6)
            actual = (obs.double()-context[idx].double()).reshape(48, 3, 5)
            self.assertEqual(actual.square().sum((0, 2)).tolist(), d["head_actual_energy"])
        torch.testing.assert_close(sample, before, atol=0., rtol=0.)

    def test_identity_and_zero_direction(self):
        a, b, w, o, idx = fixture()
        outputs, witness = op.build(a, a, w, o, idx, **self.kwargs)
        self.assertEqual(witness["alpha"]["mean"], .5)
        self.assertEqual(witness["zero_energy_heads"], 3)
        self.assertEqual(witness["zero_true"], 144)
        for t in outputs.values():
            self.assertEqual(tensor_digest(t), tensor_digest(o[idx]))
        outputs, witness = op.build(a, b, a, o, idx, **self.kwargs)
        self.assertEqual(witness["d_skipped"], 144)
        self.assertEqual(witness["zero_wrong"], 144)
        self.assertEqual(tensor_digest(outputs["d"]), tensor_digest(o[idx]))
        self.assertAlmostEqual(witness["d_lost_energy"], sum(witness["dose"]["y"]["head_energy"]),
                               delta=1e-5)

    def test_only_unmatchable_heads_skip(self):
        a, b, w, o, idx = fixture()
        for key in "kv":
            w[key][:, :5] = a[key][:, :5]
        outputs, witness = op.build(a, b, w, o, idx, **self.kwargs)
        self.assertEqual(witness["d_skipped"], 48)
        self.assertEqual(witness["d_head_lost_energy"][1:], [0., 0.])
        self.assertEqual(tensor_digest(outputs["d"][:, :5]), tensor_digest(o[idx, :5]))
        self.assertGreater(witness["dose"]["d"]["head_energy"][1], 0.)

    def test_excluded_window_and_unused_sources(self):
        a, b, w, o, idx = fixture()
        out, record = op.build(a, b, w, o, idx, **self.kwargs)
        b["q"].fill_(3.)
        w["q"].fill_(-5.)
        self.assertEqual(op.build(a, b, w, o, idx, **self.kwargs)[1], record)
        w["v"].neg_()
        changed, _ = op.build(a, b, w, o, idx, **self.kwargs)
        self.assertEqual([k for k in out if not torch.equal(out[k], changed[k])], ["d"])
        # The row-local y and w gates cannot read their own physical window.
        # Across-row m/e/q/s are deliberately allowed to change.
        for key in "kv":
            b[key][:16].fill_(100.)
            w[key][:16].fill_(-10.)
        after, _ = op.build(a, b, w, o, idx, **self.kwargs)
        for arm in "yw":
            self.assertTrue(torch.equal(out[arm][idx < 16], after[arm][idx < 16]))
            self.assertFalse(torch.equal(out[arm][idx >= 16], after[arm][idx >= 16]))

    def test_tied_huge_logits_and_zero_mass(self):
        a, b, w, o, idx = fixture(width=1)
        a["q"].fill_(1.)
        a["k"].fill_(2**30)
        b["k"].fill_(2**30)
        b["k"][::2] = 0.
        _, record = op.build(a, b, w, o, idx, heads=1, window=16)
        self.assertAlmostEqual(record["alpha"]["mean"], 1/3, places=6)
        self.assertAlmostEqual(record["p"]["mean"], 5/6, places=6)
        a["k"][:16] = 2**31
        out, record = op.build(a, b, w, o, idx, heads=1, window=16)
        self.assertEqual(record["zero_p"], int((idx < 16).sum()))
        for t in out.values():
            self.assertEqual(tensor_digest(t[idx < 16]), tensor_digest(o[idx[idx < 16]]))

    def test_invalid_input_and_corruption(self):
        a, b, w, o, idx = fixture()
        for bad in (idx.float(), idx[:-1], idx.roll(1), idx*0, idx+96, idx.view(12, 4)):
            with self.assertRaises(ValueError):
                op.build(a, b, w, o, bad, **self.kwargs)
        for bad in (dict(a, q=a["q"].float()), dict(a, k=a["k"][:-1]), dict(a, extra=None)):
            with self.assertRaises(ValueError):
                op.build(bad, b, w, o, idx, **self.kwargs)
        _, record = op.build(a, b, w, o, idx, **self.kwargs)
        with self.assertRaises(ValueError):
            op.validate(record, idx.roll(4), rows=96, width=15, **self.kwargs)
        for k, value in (("mass_max_abs", .2), ("local_leak_max", .001), ("self_sha", "0"*64)):
            edited = dict(record)
            del edited["checksum"]
            edited[k] = value
            edited["checksum"] = op._checksum(edited)
            with self.assertRaises(ValueError):
                op.validate(edited, idx, rows=96, width=15, **self.kwargs)
        record["dose"]["s"]["changed_rows"] -= 1
        with self.assertRaises(ValueError):
            op.validate(record, idx, rows=96, width=15, **self.kwargs)
        a["v"][-1, -1] = torch.nan
        with self.assertRaises(ValueError):
            op.build(a, b, w, o, idx, **self.kwargs)

    def test_native_shape_and_raster_selection(self):
        a, b, w, o, _ = fixture(2304, 1280)
        starts = torch.tensor([0,64,128,192,256,320,16,80,144,208,272,336])
        idx = (starts[:, None] + torch.arange(4)).flatten()
        with self.assertRaises(ValueError):
            op.build(a, b, w, o, idx.sort().values)
        outputs, witness = op.build(a, b, w, o, idx)
        dose = op.validate(witness, idx)
        for arm, t in outputs.items():
            self.assertEqual(t.shape, (48, 1280))
            self.assertEqual(t.dtype, torch.bfloat16)
            self.assertEqual(len(dose[arm]["head_mass"]), 16)


if __name__ == "__main__":
    unittest.main()
