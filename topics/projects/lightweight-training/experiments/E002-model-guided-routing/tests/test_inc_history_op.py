"""O5 CPU tests. Real LM.answer and grouped SDPA over a small synthetic decoder."""
import copy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from e002 import inc_history_op as op


def pack(skip=0):
    lo, hi, u, stop = op.COLUMNS
    n = stop + 5
    slot = [op.VISION_START] + [op.IMAGE_TOKEN]*(hi-lo+skip) + [op.VISION_END]
    ids = torch.tensor([[0]*(lo-1)+slot*2+[0]*(n-stop-1)])
    x = torch.randn(1, n, op.HEADS*op.WIDTH, generator=torch.Generator().manual_seed(98))*.5
    return SimpleNamespace(input_ids=ids, embeds=x.bfloat16(), pos=torch.arange(n).repeat(3, 1, 1),
                           ref_rows=torch.arange(lo, hi), query_rows=torch.arange(u, stop), pred_row=n-1,
                           index=[torch.arange(lo, hi), torch.arange(u+skip, stop+skip)])


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation="sdpa")
        self.corrupt = False
        self.layers = [SimpleNamespace(self_attn=SimpleNamespace(
            layer_idx=i, is_causal=True, num_key_value_groups=op.HEADS//op.KV)) for i in range(op.LAYERS)]

    def forward(self, inputs_embeds, position_ids, past_key_values=None, **kwargs):
        if past_key_values is not None:
            assert self.config._attn_implementation == "sdpa"
            out = [(torch.cat((k, k[:, :, -1:]), 2), torch.cat((v, v[:, :, -1:]), 2))
                   for k, v in past_key_values]
            if self.corrupt:
                out[1][0][:, :, op.COLUMNS[0]].zero_()
            return SimpleNamespace(last_hidden_state=inputs_embeds, past_key_values=out)
        fn = op.engine.ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        self.trace, cache = [], []
        x = inputs_embeds.unflatten(-1, (op.HEADS, op.WIDTH))
        for layer in self.layers:
            q = x.transpose(1, 2)
            k = q[:, ::op.HEADS//op.KV].roll(1, -1)
            v = q[:, ::op.HEADS//op.KV].roll(-1, -1)
            cache.append((k, v))
            out = fn(layer.self_attn, q, k, v, scaling=op.WIDTH**-.5)[0]
            x = x + out*.25
            self.trace.append(x.clone())
        return SimpleNamespace(last_hidden_state=x.flatten(2), past_key_values=cache)


def tiny_lm():
    lm = op.engine.LM.__new__(op.engine.LM)
    lm.device = torch.device("cpu")
    lm.text = Decoder()
    vocab = op.YES + 1
    width = op.HEADS*op.WIDTH
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(57)
        head = torch.nn.Linear(width, vocab, bias=False).bfloat16()
        embed = torch.nn.Embedding(vocab, width).bfloat16()
    lm.model = SimpleNamespace(lm_head=head)
    lm.vl = SimpleNamespace(get_input_embeddings=lambda: embed)
    return lm


class History(unittest.TestCase):
    def setUp(self):
        small = patch.multiple(op, COLUMNS=(3, 11, 13, 21), LAYERS=5, HEADS=4, KV=2, WIDTH=16)
        small.start()
        self.addCleanup(small.stop)
        self.lm = tiny_lm()
        self.p = pack()

    def tearDown(self):
        self.assertFalse(self.lm.text._forward_hooks)
        self.assertIs(op.engine.ALL_ATTENTION_FUNCTIONS[op.engine.ATTENTION_NAME], op.engine._attention)
        self.assertIsNone(op.engine._REQUEST)
        self.assertEqual(self.lm.text.config._attn_implementation, "sdpa")

    def test_full_layout(self):
        with patch.multiple(op, COLUMNS=(15, 591, 593, 1169), HEADS=28, WIDTH=128):
            for skip in (0, 100):
                p = pack(skip)
                self.assertEqual(op._layout(p), 1174)
                # Accidentally point at a discarded comparison row or reorder cells.
                p.index[1][-1] += 1
                with self.assertRaises(ValueError):
                    op._layout(p)

    def test_independent_oracle(self):
        lo, hi, u, stop = op.COLUMNS
        rng = torch.Generator().manual_seed(512)
        q = torch.randn(1, 4, 26, 16, generator=rng)
        k, v = torch.randn(2, 1, 2, 26, 16, generator=rng)
        # Arbitrary stock residual makes replacement by the FP32 path fail.
        stock = torch.randn(q.transpose(1, 2).shape, generator=rng)
        for arm in op.ARMS:
            out, dose, ok = op.history_layer(stock, q, k, v, lo, hi, arm, op.masks(lo, hi, "cpu"), True)
            self.assertTrue(ok)
            expected = stock.double()
            for i in range(lo, hi):
                for h in range(4):
                    def row(cols, replace=False):
                        keys = k[0, h//2, cols].double()
                        vals = v[0, h//2, cols].double()
                        if replace:
                            vals[lo:i] = v[0, h//2, i].double()
                        return ((keys @ q[0, h, i].double())/4).softmax(-1) @ vals
                    original = list(range(i+1))
                    cols = dict(a=original, s=original, b=list(range(lo))+[i],
                                r=list(range(lo))+list(range(i, hi)))[arm]
                    expected[0, i, h] += row(cols, arm == "s") - row(original)
            torch.testing.assert_close(out.double(), expected, atol=6e-7, rtol=2e-6)
            self.assertEqual(torch.equal(out, stock), arm == "a")
            if arm in ("b", "s"):
                self.assertTrue(torch.equal(out[:, lo], stock[:, lo]))
            # The support cannot see either separator, the query, or text after the image.
            q2, k2, v2 = [x.clone() for x in (q, k, v)]
            for t in (q2, k2, v2):
                t[:, :, hi:] = torch.nan
            again = op.history_layer(stock, q2, k2, v2, lo, hi, arm, op.masks(lo, hi, "cpu"), True)[0]
            self.assertTrue(torch.equal(out, again))

    def test_replay_writes_only_query(self):
        lo, hi, u, stop = op.COLUMNS
        rng = torch.Generator().manual_seed(75)
        q = torch.randn(1, 4, 26, 16, generator=rng).bfloat16()
        k, v = torch.randn(2, 1, 2, 26, 16, generator=rng).bfloat16()
        original = torch.stack((k, v))
        donor = -original[:, :, :, lo:hi]

        def replay(a, b):
            return torch.nn.functional.scaled_dot_product_attention(
                q, a.repeat_interleave(2, 1), b.repeat_interleave(2, 1), is_causal=True).transpose(1, 2)

        stock = replay(k, v)
        other = original.clone()
        other[:, :, :, lo:hi] *= -1
        alt = replay(*other)
        out, dose, ok = op.delivery_layer(stock, q, k, v, donor, op.COLUMNS, replay, True)
        self.assertTrue(ok)
        self.assertTrue(torch.equal(original, torch.stack((k, v))))
        self.assertFalse(torch.equal(alt[:, stop:], stock[:, stop:]))
        self.assertTrue(torch.equal(out, torch.cat((stock[:, :u], alt[:, u:stop], stock[:, stop:]), 1)))
        self.assertEqual(dose[:3].tolist(), [8, 8, 8])

    def test_all_arms_and_reuse(self):
        # A different query can reuse a bank even with AD's uncompressed template offsets.
        p = pack(skip=100)
        p.embeds[:, 13:21].neg_()
        baseline = self.lm.answer(p, 3, candidates=[9454, 2753])
        trace = self.lm.text.trace
        hashes = {}
        for arm in op.ARMS:
            bank, cert = op.capture(self.lm, self.p, arm, True)
            self.assertEqual(bank.kv.shape, (5, 2, 1, 2, 8, 16))
            self.assertEqual(bank.kv.dtype, torch.bfloat16)
            op.validate_capture(json.loads(json.dumps(cert)), arm, True)
            hashes[arm] = cert["bank_sha"]
            with op.deliver(self.lm, p, arm, bank, True) as receipt:
                ans = self.lm.answer(p, 3, candidates=[9454, 2753])
            op.validate_delivery(json.loads(json.dumps(receipt)), arm, True)
            for field in ("prefix_sha", "bank_sha", "initial_sha", "columns", "arm"):
                self.assertEqual(cert[field], receipt[field])
            self.assertEqual(receipt["steps"], ans.steps)
            self.assertEqual(receipt["live_sha"], hashes["a"])
            for i, (old, new) in enumerate(zip(trace, self.lm.text.trace)):
                self.assertTrue(torch.equal(old[:, :13], new[:, :13]))
                self.assertEqual(torch.equal(old, new), i == 0 or arm == "a")
            if arm == "a":
                self.assertEqual(ans.ids, baseline.ids)
                self.assertTrue(torch.equal(ans.scores, baseline.scores))
        self.assertEqual(len(set(hashes.values())), 4)

    def test_corrupt_evidence(self):
        bank, cert = op.capture(self.lm, self.p, "s", True)
        with op.deliver(self.lm, self.p, "s", bank, False) as receipt:
            self.lm.answer(self.p, 2)
        for row, validate, direct, fields in (
                (cert, op.validate_capture, True, (0, 1, 5, 7, 8, 9, 10, 11)),
                (receipt, op.validate_delivery, False, (0, 1, 2, 3, 4, 6))):
            for j in fields:
                bad = copy.deepcopy(row)
                bad["doses"][0][j] = 0 if j == 7 else bad["doses"][0][j]+1
                with self.assertRaises(ValueError):
                    validate(bad, "s", direct)
            for changes in (dict(arm="r"), dict(cache_checked=False), dict(direct=not direct),
                            dict(steps=0), dict(columns=[3, 11, 14, 22])):
                with self.assertRaises(ValueError):
                    validate(dict(row, **changes), "s", direct)

    def test_reject_wrong_pack_bank_or_layer(self):
        bank, _ = op.capture(self.lm, self.p, "a", False)
        for field, index in (("embeds", (0, 0, 1)), ("embeds", (0, 10, 1)), ("pos", (1, 0, 6))):
            changed = pack()
            getattr(changed, field)[index] += 1
            with self.assertRaisesRegex(ValueError, "bank binding"):
                with op.deliver(self.lm, changed, "a", bank, False):
                    self.fail()
        with self.assertRaisesRegex(ValueError, "bank binding"):
            with op.deliver(self.lm, self.p, "b", bank, False):
                self.fail()
        bank.kv[1].zero_()
        with self.assertRaisesRegex(ValueError, "bank binding"):
            with op.deliver(self.lm, self.p, "a", bank, False):
                self.fail()
        self.lm.text.layers[1].self_attn.layer_idx = 0
        with self.assertRaisesRegex(ValueError, "ordered causal"):
            op.capture(self.lm, self.p, "a", False)

    def test_restore_and_cache_guards(self):
        bank, _ = op.capture(self.lm, self.p, "b", False)
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with op.deliver(self.lm, self.p, "b", bank, False):
                raise RuntimeError("abort")
        with self.assertRaisesRegex(ValueError, "different packed"):
            with op.deliver(self.lm, self.p, "b", bank, False):
                self.lm.answer(pack(), 1)
        self.lm.text.corrupt = True
        with self.assertRaisesRegex(ValueError, "scope, cache"):
            with op.deliver(self.lm, self.p, "b", bank, False):
                self.lm.answer(self.p, 2)


if __name__ == "__main__":
    unittest.main()
