"""V1. Full raster, actual Qwen SDPA blocks, tiny random channels. CPU only."""
from contextlib import contextmanager
import copy
from itertools import permutations, product
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as qwen

from e002 import adcopilot, inc_sender_vision as v, qwen as native, vision
from e002.runlog import tensor_digest

T, P = [35, 0, 13], [23, 7, 18]
BF = torch.bfloat16


@contextmanager
def tiny():
    with patch.multiple(v, HIDDEN=8, WIDTH=12, HEADS=2), \
            patch.object(native, "WIDTH", 12), patch.object(adcopilot, "WIDTH", 12):
        yield


def image():
    return torch.randn(2304, 1176).to(BF), torch.tensor([[1, 48, 48]])


class Compare(torch.nn.Module):
    """Self comparison for the first item, paired comparison for the second."""
    calls = 0

    def forward(self, pair):
        self.calls += 1
        x, y = pair
        return F.pad(torch.stack((x[:100] + x[:100], y[:100] + x[:100])), (0, 4))


class Paired(qwen.Qwen2_5_VisionTransformerPretrainedModel):
    """Synthetic comparison branch for machines without the local AD release."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.compare_visual_encoder = Compare()

    def forward(self, *args, **kwargs):
        compare = []

        def pre(module, inputs):
            compare.append(self.compare_visual_encoder(inputs[0].chunk(2)))

        with self.merger.register_forward_pre_hook(pre):
            z = super().forward(*args, **kwargs)
        return z, compare[0]


class Host:
    device = torch.device("cpu")
    features = native.QwenHost.features
    vision = adcopilot.ADHost.vision
    pair = adcopilot.ADHost.pair
    grid = adcopilot.ADHost.grid

    def __init__(self, ad):
        cfg = qwen.Qwen2_5_VLVisionConfig(hidden_size=8, intermediate_size=16, out_hidden_size=12,
                                         num_heads=2, attn_implementation="sdpa")
        cls = Paired if ad else qwen.Qwen2_5_VisionTransformerPretrainedModel
        self.vi = cls(cfg).eval().bfloat16()
        self.inverse = self.vi.get_window_index(self.grid(1))[0].argsort()


def layer8(vi, pixels, grid):
    """Recompute all Q, K, V from scratch, independent of the intervention hooks."""
    x, pos, full, local, order = vision.prefix(vi, pixels, grid)
    x = vision.blocks(vi, x, 0, 7, full, local, pos)
    b = vi.blocks[7]
    q, k, value = b.attn.qkv(b.norm1(x)).reshape(-1, 3, 2, 4).unbind(1)
    q, k = qwen.apply_rotary_pos_emb_vision(q, k, *pos)
    return dict(q=q, k=k, v=value), x, (pos, full, local, order)


def attend(q, k, v):
    result = []
    for query, key, value in zip(*[x.split(2304) for x in (q, k, v)]):
        heads = [x.transpose(0, 1).unsqueeze(0).contiguous() for x in (query, key, value)]
        result.append(F.scaled_dot_product_attention(*heads)[0].transpose(0, 1).reshape(2304, 8))
    return torch.cat(result)


def finish(vi, context, x, geometry):
    """Explicitly evaluate both residuals, then use the library for the other 24 blocks."""
    pos, full, local, order = geometry
    b = vi.blocks[7]
    y = x + b.attn.proj(context)
    data = dict(context=context, h8=y + b.mlp(b.norm2(y)))
    for i in (16, 24, 32):
        data[f"h{i}"] = vision.blocks(vi, data[f"h{i-8}"], i-8, i, full, local, pos)
    data["z"] = vi.merger(data["h32"])[order.argsort()][-576:]
    return data


class Sender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tiny(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(193)
            cls.ref = image()
            cls.queries = {r: image() for r in "VNO"}
            cls.u = [c for c in range(576) if 6*(c//96) + c%24//4 not in T + P]
            cls.records = {}
            for ad in (False, True):
                host = Host(ad)
                z, stocks, variants, trace = v.encode(host, cls.ref if ad else None, cls.queries, ad, T, P)
                cls.records[ad] = host, z, stocks, variants, json.loads(json.dumps(trace, allow_nan=False))

    def test_crossing(self):
        arms = {(r, d, g, k) for r, d in permutations("VNO", 2)
                for g, k in product("tp", ("k", "v", "kv"))}
        for ad, (host, z, stocks, variants, trace) in self.records.items():
            with tiny(), torch.no_grad():
                v.check_trace(trace, ad, T, P)
                self.assertEqual(trace["counts"], {"paired_tower" if ad else "query_vision": 3,
                                                  "replay_blocks": 975, "replay_merger": 39,
                                                  "replay_compare": 39 if ad else 0})
                if ad:
                    self.assertEqual(host.vi.compare_visual_encoder.calls, 42)
                    self.assertEqual(trace["ref_z"], tensor_digest(z))
                else:
                    self.assertIsNone(z)
                self.assertEqual(set(variants), arms)
                self.assertEqual(len(trace["variants"]), 36)
                for r, px in self.queries.items():
                    if ad:
                        pair = host.pair(self.ref[0], px[0], taps=())
                        self.assertTrue(torch.equal(z, pair["ref"]["z"]))
                        natural = pair["qry"]["z"]
                    else:
                        natural = host.features(*px, taps=())["z"]
                    self.assertTrue(torch.equal(stocks[r], natural))
                    self.assertEqual(trace["stocks"][r]["pixels"], tensor_digest(px[0]))
                    self.assertEqual(trace["stocks"][r]["u"], tensor_digest(natural[self.u]))
                    self.assertEqual(trace["identity"][r]["z"], tensor_digest(natural))
                for arm, y in variants.items():
                    proof = trace["variants"]["".join(arm)]
                    self.assertEqual(proof["z"], tensor_digest(y))
                    self.assertEqual(proof["u"], tensor_digest(y[self.u]))
                    for letter in "kv":
                        self.assertEqual(proof["dose"][letter]["changed_rows"], 192 if letter in arm[3] else 0)
                    for d in proof["delta"].values():
                        self.assertGreater(d["changed_rows"], 0)

    def verify_drift(self, record, actual, base):
        delta = actual.flatten(1).double() - base.flatten(1).double()
        self.assertEqual(record["changed_rows"], int((delta != 0).any(1).sum()))
        self.assertAlmostEqual(record["relative_l2"], float(delta.norm()/base.double().norm()), places=6)

    @torch.no_grad()
    def test_swap_after_rope_oracle(self):
        """Use post-RoPE substitution by coordinates. Restore T/P by masking."""
        for ad, (host, ref, stocks, variants, trace) in self.records.items():
            vi = host.vi
            px = lambda r: torch.cat([self.ref[0], self.queries[r][0]]) if ad else self.queries[r][0]
            a, x, geometry = layer8(vi, px("O"), host.grid(1+ad))
            b, _, _ = layer8(vi, px("V"), host.grid(1+ad))
            cells = geometry[-1]
            def selected(windows):
                mask = torch.zeros(24, 24, dtype=torch.bool)
                for win in windows:
                    i, j = divmod(win, 6)
                    mask[i*4:i*4+4, j*4:j*4+4] = True
                return F.pad(mask.flatten(), (576 if ad else 0, 0))[cells].repeat_interleave(4)
            u = selected(set(range(36)) - set(T + P))
            original = finish(vi, attend(**a), x, geometry)
            self.assertTrue(torch.equal(stocks["O"], original["z"]))
            for g, k in product("tp", ("k", "v", "kv")):
                src = selected(T if g == "t" else P)
                proof = trace["variants"]["OV"+g+k]
                qkv = {s: t.clone() for s, t in a.items()}
                for s in k:
                    qkv[s][src] = b[s][src]
                for s in "kv":
                    self.verify_drift(proof["dose"][s], qkv[s][src], a[s][src])
                ctx = torch.where(u[:, None], attend(**qkv), original["context"])
                target = finish(vi, ctx, x, geometry)
                self.assertTrue(torch.equal(target["z"], variants["O", "V", g, k]), (ad, g, k))
                for tap in v.TAPS:
                    use = u[-2304::4][host.inverse] if tap == "z" else u
                    self.verify_drift(proof["delta"][tap], target[tap][use], original[tap][use])

    def test_tamper(self):
        trace = self.records[True][-1]
        for path, value in [
            (("counts", "replay_blocks"), 900),
            (("layout", "rows", "t"), trace["layout"]["rows"]["p"]),
            (("stocks", "N", "cos"), trace["stocks"]["N"]["sin"]),
            (("identity", "V", "z"), "0"*64),
            (("identity", "V", "u"), "0"*64),
            (("variants", "VNtk", "sources", "k"), trace["stocks"]["V"]["sources"]["t"]["k"]),
            (("variants", "VNtk", "dose", "k", "changed_rows"), 191),
            (("variants", "VNtk", "delta", "context", "changed_rows"), 1921),
            (("variants", "VNtk", "delta", "z", "relative_l2"), float("nan")),
            (("variants", "VNtk", "u"), trace["stocks"]["V"]["u"]),
            (("variants", "VNtk", "fixed_rows"), 384),
            (("variants", "VNtk", "sdpa"), [4608]),
            (("variants", "VNtk", "boundaries", 1), [0, 4608]),
        ]:
            bad = node = copy.deepcopy(trace)
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path), tiny(), self.assertRaises(ValueError):
                v.check_trace(bad, True, T, P)

    def test_hook_failure_and_non_u_leak(self):
        host = self.records[False][0]
        layer = host.vi.blocks[7]
        def hooks():
            return [(list(m._forward_hooks), list(m._forward_pre_hooks)) for m in host.vi.modules()]

        for module, msg in [(layer, "non-U leak"), (layer.attn.qkv, "drift before swap")]:
            calls = []
            def corrupt(m, args, out):
                calls.append(1)
                if len(calls) == 4:
                    changed = out.clone()
                    changed[0] += 10
                    return changed
            clean = hooks()
            with module.register_forward_hook(corrupt), tiny():
                before = hooks()
                with self.assertRaisesRegex(ValueError, msg):
                    v.encode(host, None, self.queries, False, T, P)
                self.assertEqual(before, hooks())
            self.assertEqual(clean, hooks())

    def test_invalid_layout(self):
        for t, p in [([1], [1]), ([2], []), ([3], [-1]), ([36], [0]), ([1, 1], [4, 6])]:
            with self.assertRaisesRegex(ValueError, "invalid forbidden"):
                v.encode(None, None, {}, True, t, p)

    def test_wrong_backend_and_position(self):
        host = self.records[False][0]
        attn = host.vi.blocks[7].attn
        with tiny(), patch.object(attn, "config", SimpleNamespace(_attn_implementation="eager")):
            with self.assertRaisesRegex(ValueError, "vision tower"):
                v.encode(host, None, self.queries, False, T, P)
        with tiny(), patch.object(host, "inverse", host.inverse.roll(1)):
            with self.assertRaisesRegex(ValueError, "host inverse"):
                v.encode(host, None, self.queries, False, T, P)


if __name__ == "__main__":
    unittest.main()
