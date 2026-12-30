"""O6 CPU guards. Synthetic inputs and a tiny randomly initialized Qwen text decoder."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLTextConfig, Qwen2_5_VLTextModel, apply_multimodal_rotary_pos_emb,
)

from e002 import inc_spacing_op as op
from e002.config import IMAGE_TOKEN, VISION_START, VISION_END


def packet(model):
    lo, hi, u, stop = op.COLUMNS
    n = stop+5
    offset = 100 if model == "ad" else 0
    width = 100 if model == "ad" else 24
    slot = [VISION_START]+[IMAGE_TOKEN]*(hi-lo+offset)+[VISION_END]
    rows = torch.arange(hi-lo)
    grid = torch.stack((rows*0, rows//op.SIDE, rows%op.SIDE))
    pos = torch.arange(n).repeat(3, 1)
    pos[:, lo:hi] = lo+grid
    pos[:, hi:] -= (hi-lo)-width
    pos[:, u:stop] = u-(hi-lo)+width+grid
    pos[:, stop:] -= (hi-lo)-width
    embeddings = torch.randn(1, n, op.HEADS*op.WIDTH, generator=torch.Generator().manual_seed(31))
    return SimpleNamespace(input_ids=torch.tensor([[0]*(lo-1)+slot*2+[0]*(n-stop-1)]),
                           embeds=embeddings.bfloat16(), pos=pos[:, None], pred_row=n-1,
                           ref_rows=rows+lo, query_rows=rows+u, index=[rows+lo, rows+u+offset])


def tiny_lm():
    lm = op.engine.LM.__new__(op.engine.LM)
    lm.device = torch.device("cpu")
    width = op.HEADS*op.WIDTH
    config = Qwen2_5_VLTextConfig(vocab_size=64, hidden_size=width, intermediate_size=96,
                                num_hidden_layers=op.LAYERS, num_attention_heads=op.HEADS,
                                num_key_value_heads=op.KV, attn_implementation="sdpa",
                                rope_scaling={"type": "mrope", "mrope_section": [16, 24, 24]})
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(242)
        lm.text = Qwen2_5_VLTextModel(config).eval().bfloat16()
        lm.text.rotary_emb.inv_freq = 1/(1e6**(torch.arange(0, 128, 2)/128))
        lm.model = SimpleNamespace(lm_head=torch.nn.Linear(width, 64, bias=False).bfloat16())
    lm.vl = SimpleNamespace(get_input_embeddings=lambda: lm.text.embed_tokens)
    return lm


class Layout(unittest.TestCase):
    def test_full_layout(self):
        for model in op.SPACING:
            p = packet(model)
            self.assertEqual(op._layout(p, model), 1174)
            with self.assertRaises(ValueError):
                op._layout(p, "qwen" if model == "ad" else "ad")
            for axis, row in ((0, 0), (1, 18), (2, 591), (1, 600), (0, 1169)):
                p.pos[axis, 0, row] += 1
                with self.assertRaises(ValueError):
                    op._layout(p, model)
                p.pos[axis, 0, row] -= 1
            p.index[1][-1] += 1
            with self.assertRaises(ValueError):
                op._layout(p, model)


class Spacing(unittest.TestCase):
    def setUp(self):
        small = dict(COLUMNS=(15, 159, 161, 305), HEADS=2, KV=1, LAYERS=3)
        for module, kwargs in ((op.history, small), (op, dict(small, SIDE=12))):
            cm = patch.multiple(module, **kwargs)
            cm.start()
            self.addCleanup(cm.stop)
        self.lm = tiny_lm()
        self.p = packet("qwen")

    def tearDown(self):
        self.assertFalse(self.lm.text._forward_hooks)
        self.assertFalse(self.lm.text.rotary_emb._forward_hooks)
        for layer in self.lm.text.layers:
            self.assertFalse(layer.self_attn.k_proj._forward_hooks)
            self.assertFalse(layer.self_attn.q_proj._forward_hooks)
        self.assertIsNone(op.engine._REQUEST)
        self.assertIs(op.engine.ALL_ATTENTION_FUNCTIONS[op.engine.ATTENTION_NAME], op.engine._attention)
        self.assertEqual(self.lm.text.config._attn_implementation, "sdpa")

    def run_one(self, p, model, arm, direct):
        with op.intervene(self.lm, p, model, arm, direct) as receipt:
            answer = self.lm.answer(p, 3, candidates=[17, 29])
        receipt = json.loads(json.dumps(receipt, allow_nan=False))
        op.validate(receipt, model, arm, direct)
        self.assertEqual(receipt["steps"], answer.steps)
        self.assertEqual(receipt["steps"], 3)
        return answer, receipt

    def test_native_decoder_and_cache(self):
        for model in op.SPACING:
            p = packet(model)
            original = self.lm.answer(p, 3, candidates=[17, 29])
            with torch.no_grad():
                out = self.lm.text(inputs_embeds=p.embeds, position_ids=p.pos, use_cache=True)
            stored = torch.stack([torch.stack(tuple(pair)) for pair in out.past_key_values])
            normal = op._digest(stored[..., 15:159, :])
            for arm in op.ARMS:
                answer, audited = self.run_one(p, model, arm, True)
                quick, light = self.run_one(p, model, arm, False)
                self.assertEqual(answer.ids, quick.ids)
                self.assertTrue(torch.equal(answer.scores, quick.scores))
                for receipt in (audited, light):
                    self.assertEqual(receipt["normal_sha"], normal)
                    self.assertEqual(receipt["prefix_sha"], op.prefix_sha(p))
                self.assertEqual(audited["cache_sha"] == op._digest(stored), arm == "a")
                self.assertEqual([x[:-7] for x in audited["doses"]], [x[:-7] for x in light["doses"]])
                if arm == "a":
                    self.assertEqual(original.ids, answer.ids)
                    self.assertTrue(torch.equal(original.scores, answer.scores))

    def test_bad_cache_rejected(self):
        def tamper(module, args, output):
            if output.last_hidden_state.size(1) == 1:
                output.past_key_values[0][0][:, :, 17].neg_()
        handle = self.lm.text.register_forward_hook(tamper)
        try:
            for direct in (False, True):
                with self.assertRaisesRegex(ValueError, "scope, rotation or cache"):
                    self.run_one(self.p, "qwen", "m", direct)
        finally:
            handle.remove()

    def test_wrong_scope_and_cleanup(self):
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with op.intervene(self.lm, self.p, "qwen", "a", True):
                raise RuntimeError("abort")
        with self.assertRaisesRegex(ValueError, "different packed input"):
            with op.intervene(self.lm, self.p, "qwen", "a", True):
                self.lm.answer(packet("qwen"), 1)
        with self.assertRaisesRegex(ValueError, "spacing configuration"):
            with op.intervene(self.lm, self.p, "qwen", "a", True):
                with op.intervene(self.lm, self.p, "qwen", "m", True):
                    self.fail()
        self.lm.text.layers[1].self_attn.layer_idx = 0
        with self.assertRaisesRegex(ValueError, "ordered causal"):
            self.run_one(self.p, "qwen", "i", False)

    def test_attention_and_rotary_tampering(self):
        def tamper(module, args, output):
            if output[0].size(2) > 1:
                output[0][0, :, 161, 0] *= -1
        handle = self.lm.text.rotary_emb.register_forward_hook(tamper)
        try:
            with self.assertRaisesRegex(ValueError, "scope, rotation or cache"):
                self.run_one(self.p, "qwen", "i", False)
        finally:
            handle.remove()
        self.lm.text.config.rope_scaling["mrope_section"] = [24, 24, 16]
        with self.assertRaisesRegex(ValueError, "configuration"):
            self.run_one(self.p, "qwen", "i", False)

    def test_receipt_rejections(self):
        for arm in op.ARMS:
            _, receipt = self.run_one(self.p, "qwen", arm, True)
            for changes in (dict(model="ad"), dict(direct=1), dict(steps=0), dict(sections=[24, 24, 16]),
                            dict(cache_checked=False), dict(spacing=[102, 26]), dict(normal_sha="bad")):
                with self.assertRaises(ValueError):
                    op.validate(dict(receipt, **changes), "qwen", arm, True)
            for key in ("mass_after", "changed", "sum_error", "phase_error", "new_error",
                        "prob_error", "mass_l1", "cond_tv", "tv", "actual_l2"):
                bad = deepcopy(receipt)
                j = op.MEASURES.index(key)
                bad["doses"][0][j] = 0 if key in ("changed", "actual_l2") and arm != "a" else 9999
                with self.assertRaises(ValueError, msg=(key, arm)):
                    op.validate(bad, "qwen", arm, True)

    def test_relative_phase_oracle(self):
        """FP64 complex relative coordinates, no Q/K rerotation or group-mass formula."""
        lo, hi, u, stop = op.COLUMNS
        rotary = self.lm.text.rotary_emb
        n = self.p.pred_row+1
        g = torch.Generator().manual_seed(983)
        q = torch.randn(1, 2, n, 128, generator=g).bfloat16()
        k, v = torch.randn(2, 1, 1, n, 128, generator=g).bfloat16()
        # Deliberately unrelated to full recomputation. The output must retain this baseline.
        stock = torch.randn(1, n, 2, 128, generator=g)
        inv = rotary.inv_freq.double()
        axis = [0]*16+[1]*24+[2]*24

        def complex_pairs(x):
            return torch.complex(*x.double().chunk(2, -1))

        for model, gap in (("qwen", 76), ("ad", -76)):
            pack = packet(model)
            cos, sin = rotary(pack.embeds, pack.pos)
            qr, kr = apply_multimodal_rotary_pos_emb(q, k, cos, sin, [16, 24, 24])
            snapshots = [x.clone() for x in (q, k, v, qr, kr, stock)]
            for arm in op.ARMS:
                tables = op._tables(pack, model, arm, rotary)
                out, _, ok = op._layer(stock, qr, kr, v, q[:, :, u:stop], k[:, :, lo:hi], tables, arm, True)
                self.assertTrue(ok)
                self.assertTrue(torch.equal(out[:, :u], stock[:, :u]))
                self.assertTrue(torch.equal(out[:, stop:], stock[:, stop:]))
                for i in (u, u+1, u+51, stop-1):
                    xyz = (pack.pos[:, 0, i, None]-pack.pos[:, 0, lo:hi]).T[:, axis]
                    phase = torch.exp(1j*inv*(xyz+gap))-torch.exp(1j*inv*xyz)
                    product = complex_pairs(q[0, :, i:i+1])*complex_pairs(k[0, :, lo:hi]).conj()
                    delta = (product*phase).real.sum(-1)*128**-.5
                    logits = (qr[0, :, i].double() @ kr[0, 0, :i+1].double().T)*128**-.5
                    target = logits.clone()
                    target[:, lo:hi] += delta
                    a, t = logits.softmax(-1), target.softmax(-1)
                    change = torch.zeros_like(a)
                    for cols in (slice(lo, hi), list(range(lo))+list(range(hi, i+1))):
                        group = (t if arm in ("m", "t") else a)[:, cols]
                        share = (t if arm in ("i", "t") else a)[:, cols]
                        new = group.sum(-1, keepdim=True)*share/share.sum(-1, keepdim=True)
                        change[:, cols] = new-a[:, cols]
                    expected = stock[0, i].double() + change @ v[0, 0, :i+1].double()
                    torch.testing.assert_close(out[0, i].double(), expected, atol=6e-6, rtol=1e-6)
                for tensor, original in zip((q, k, v, qr, kr, stock), snapshots, strict=True):
                    self.assertTrue(torch.equal(tensor, original))

    def test_causal_mask_and_spatial_shares(self):
        lo, hi, u, stop = op.COLUMNS
        _, regions, future = op._tables(self.p, "qwen", "t", self.lm.text.rotary_emb)
        n = hi-lo
        self.assertTrue(torch.equal(future, torch.arange(stop)[None, :] > torch.arange(u, stop)[:, None]))
        self.assertEqual([int(mask.sum()) for mask in regions], [n*36, n*16])
        # A shift by five cells inside one 6x6 region crosses a 4x4 window boundary.
        b = torch.eye(n)[None, None]
        b[0, 0, 0, 0] = 0
        b[0, 0, 0, 5] = 1
        c, r, w = op._shares(b, regions)
        self.assertAlmostEqual(float(c), 1-1/n)
        self.assertAlmostEqual(float(r), 1)
        self.assertAlmostEqual(float(w), 1-1/n)

    def test_zero_shift_saturation_and_leakage(self):
        lo, hi, _, stop = op.COLUMNS
        _, regions, future = op._tables(self.p, "qwen", "t", self.lm.text.rotary_emb)
        n = hi-lo
        logits = torch.zeros(1, 2, n, stop).masked_fill_(future, -torch.inf)
        # The non-image probability for head zero is positive even though p rounds to one.
        logits[:, 0, :, lo:hi] = 25
        logits[:, 1, :, lo:hi] = -40
        delta = torch.full((1, 2, n, n), 10.)
        for arm in op.ARMS:
            identity, *_ = op._weights(logits, delta*0, regions, arm)
            self.assertTrue((identity == 0).all())
        dw, _, errors = op._weights(logits, delta, regions, "m")
        self.assertTrue(torch.isfinite(dw).all() and (dw[..., future] == 0).all())
        self.assertTrue((dw[:, 0, :, :lo] < 0).all() and (dw[:, 1, :, lo:hi] > 0).all())
        self.assertTrue((torch.stack(errors) < 5e-6).all())


if __name__ == "__main__":
    unittest.main()
