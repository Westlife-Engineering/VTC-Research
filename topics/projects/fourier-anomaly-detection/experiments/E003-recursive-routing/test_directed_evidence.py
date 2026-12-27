"""Synthetic CPU checks. No checkpoints, images, model files or cached observations."""
import json
import math
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

import directed_evidence as de


def miniature():
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VLDecoderLayer, Qwen2_5_VLRotaryEmbedding)
    cfg = Qwen2_5_VLConfig(hidden_size=32, intermediate_size=48, num_hidden_layers=4,
                           num_attention_heads=4, num_key_value_heads=2,
                           rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]})
    cfg._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(104)
        layer = Qwen2_5_VLDecoderLayer(cfg, 3).bfloat16().eval()
        head = nn.Linear(32, de.YES+1, bias=False).bfloat16().eval()
        x = torch.randn(1, 613, 32).bfloat16()
    lm = SimpleNamespace(layers=[None]*3+[layer], rotary_emb=Qwen2_5_VLRotaryEmbedding(cfg))
    host = SimpleNamespace(lm=lm, model=SimpleNamespace(lm_head=head))
    qpos = torch.arange(576)+10
    pos = torch.arange(613).expand(3, 1, -1).clone()
    pos[0, 0, qpos] = 10
    pos[1, 0, qpos] = 10+torch.arange(576)//24
    pos[2, 0, qpos] = 10+torch.arange(576)%24
    pos[:, 0, 586:] = torch.arange(27)+34
    mask = torch.triu(torch.full((1, 1, 613, 613), torch.finfo(x.dtype).min, dtype=x.dtype), 1)
    return host, x, pos, qpos, mask


class Algebra(unittest.TestCase):
    def test_literal_deletion_with_output_projection_and_gqa(self):
        rng = np.random.default_rng(51)
        # Seven consecutive queries share a KV head as in the actual LM.
        h, g, d, n = 28, 4, 8, 17
        q = rng.normal(size=(h, d)).astype("f4")
        k = rng.normal(size=(g, n, d)).astype("f4")
        v = rng.normal(size=k.shape).astype("f4")
        o = rng.normal(size=(h*d, h*d))/math.sqrt(h*d)
        w = rng.normal(size=h*d)
        u = (o.T@w).reshape(h, d)
        idx = np.array([15, 1, 8, 3, 0, 7, 11])

        def projected(keep):
            states = []
            for i in range(h):
                t = q[i].astype(float)@k[i//7, keep].T/math.sqrt(d)
                a = np.exp(t-t.max())
                states.append((a/a.sum())@v[i//7, keep])
            return w@(o@np.concatenate(states))

        full = projected(np.arange(n))
        literal = [full-projected(np.delete(np.arange(n), j)) for j in idx]
        ref = de.reference(q, k, v, u, idx)
        np.testing.assert_allclose(ref["signed"], literal, atol=1e-12, rtol=0)
        logits, z = de._row(*(torch.tensor(a, dtype=torch.float32) for a in (q, k, v, u)))
        delta, alpha = de.contributions(logits, z)
        np.testing.assert_allclose(delta.sum(0).numpy()[idx], literal, atol=5e-6, rtol=1e-5)
        np.testing.assert_allclose(alpha.sum(0).numpy()[idx], ref["mass"], atol=2e-6, rtol=1e-5)
        self.assertAlmostEqual(float(alpha.sum()), h, places=4)

    def test_saturation_head_offsets_and_sign(self):
        logits = torch.tensor([[1.e4, 0., 0.], [0., 0., 0.]])
        values = torch.tensor([[10., 2., 4.], [2., 1., 12.]])
        diff, a = de.contributions(logits, values)
        self.assertTrue(bool(torch.isfinite(diff).all()))
        self.assertEqual(float(a[0, 0]), 1.)
        self.assertEqual(diff[0].tolist(), [7., 0., 0.])
        # The last (text) key must participate. Without it the first key looks positive.
        self.assertAlmostEqual(float(diff[1, 0]), -1.5, places=6)
        self.assertGreater(float(de.contributions(logits[:, :2], values[:, :2])[0][1, 0]), 0.)
        self.assertTrue(torch.equal(de.contributions(logits, -values)[0], -diff))
        self.assertTrue(torch.equal(de.contributions(logits, values+32)[0], diff))
        self.assertFalse(bool(de.contributions(logits, torch.full_like(values, 9.))[0].any()))

    def test_reject_malformed(self):
        z = torch.ones(4, 8)
        for a, v in ((z.double(), z), (z, z[:, :-1]), (z[0], z[0]), (z[:, :1], z[:, :1])):
            with self.assertRaises(ValueError):
                de.contributions(a, v)


class Layer(unittest.TestCase):
    @torch.inference_mode()
    def test_real_layer_capture_mrope_and_projection(self):
        host, x, pos, indices, mask = miniature()
        layer = host.lm.layers[3]
        refs = de.prepare(host)
        self.assertEqual(refs.shape, (4, 8))
        self.assertEqual(refs.dtype, torch.float32)
        rope = host.lm.rotary_emb(x, pos)
        expected = layer(x, attention_mask=mask, position_embeddings=rope)[0]
        with de.capture(host) as tap:
            actual = layer(x, attention_mask=mask, position_embeddings=rope)[0]
        self.assertTrue(torch.equal(actual, expected))
        self.assertIs(tap.x, x)
        orig, diagnostics = de.estimate(host, refs, tap.x, pos, indices, audit=True, captured=tap)
        json.dumps(diagnostics, allow_nan=False)
        self.assertEqual(diagnostics["masked_rows"], 576)
        self.assertIn("max_context_error", diagnostics)
        fresh, info = de.estimate(host, refs, x, pos, indices)
        self.assertFalse(info["audited"] or info["captured"])
        self.assertEqual(set(orig), {"signed", "mass"})
        for k, z in orig.items():
            self.assertTrue(torch.equal(z, fresh[k]))
            self.assertEqual(z.dtype, torch.float32)
            self.assertEqual(z.shape, (576,))
            self.assertTrue(bool(torch.isfinite(z).all()))
        self.assertTrue(0 < float(orig["mass"].sum()) < 4)
        wrong = pos[0:1].expand_as(pos).clone()
        altered, _ = de.estimate(host, refs, x, wrong, indices)
        self.assertFalse(torch.equal(orig["mass"], altered["mass"]))
        with self.assertRaises(ValueError):
            de.estimate(host, refs, x, wrong, indices, audit=True, captured=tap)
        # The hook handles are gone. A fresh forward must neither fail nor replace tap.x.
        layer(x.clone(), attention_mask=mask, position_embeddings=rope)
        self.assertIs(tap.x, x)

    @torch.inference_mode()
    def test_bad_inputs_and_exception_cleanup(self):
        host, x, pos, qpos, mask = miniature()
        refs = de.prepare(host)
        with self.assertRaises(RuntimeError):
            with de.capture(host) as failed:
                raise RuntimeError("intentional failure")
        with self.assertRaises(ValueError):
            with de.capture(host):
                pass
        layer = host.lm.layers[3]
        with de.capture(host) as tap:
            mask[..., -1, 2] = torch.finfo(mask.dtype).min
            layer(x, attention_mask=mask, position_embeddings=host.lm.rotary_emb(x, pos))
        self.assertFalse(hasattr(failed, "x"))
        with self.assertRaises(ValueError):
            de.estimate(host, refs, x, pos, qpos, audit=True, captured=tap)
        with self.assertRaises(ValueError):
            de.estimate(host, refs, x.clone(), pos, qpos, captured=tap)
        for u, z, p, idx in ((refs, x.float(), pos, qpos), (refs[:2], x, pos, qpos),
                              (refs, x, pos[:2], qpos), (refs, x, pos, qpos.flip(0)),
                              (refs, x, pos, qpos.float()), (refs, x, pos, qpos[:-1]),
                              (refs, x, pos, qpos-10), (refs, x, pos, qpos+27)):
            with self.assertRaises(ValueError):
                de.estimate(host, u, z, p, idx)


if __name__ == "__main__":
    unittest.main()
