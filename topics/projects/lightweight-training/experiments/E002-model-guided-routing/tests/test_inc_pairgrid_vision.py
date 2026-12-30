"""Z4. Tiny random BF16 towers use the installed transformer blocks and full 48x48 grid."""
import copy
import json
import unittest
from unittest.mock import patch

import torch
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as qwen

from e002 import inc_pairgrid_vision as v
from e002.runlog import tensor_digest


def tiny():
    return patch.multiple(v, WIDTH=8, HIDDEN=16, OUTPUT=12, HEADS=2)


class PairGridVision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tiny(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(345)
            cfg = qwen.Qwen2_5_VLVisionConfig(
                hidden_size=v.WIDTH, intermediate_size=v.HIDDEN, out_hidden_size=v.OUTPUT,
                num_heads=v.HEADS, attn_implementation="sdpa")
            cls.vi = qwen.Qwen2_5_VisionTransformerPretrainedModel(cfg).eval().bfloat16()
            cls.pixels = torch.randn(2304, 1176).bfloat16(), torch.tensor([[1, 48, 48]])
            cls.features, info = v.encode(cls.vi, cls.pixels)
            cls.info = json.loads(json.dumps(info, allow_nan=False))

    def test_counts_and_features(self):
        with tiny():
            costs = v.validate(self.info)
        for m, row in costs.items():
            expected = 73728 if m in ("a", "w") else 57600
            self.assertEqual(row["attention_rows"], 73728)
            for name in ("qkv_rows", "proj_rows", "mlp_rows", "layer_inputs"):
                self.assertEqual(row[name], expected)
            for key, out in self.features[m].items():
                self.assertEqual(tensor_digest(out), self.info["modes"][m]["hashes"][key])
                for ref in ("a", "w"):
                    origin = self.features[ref][key].double()
                    diff = out.double() - origin
                    prefix = f"{key}_vs_{ref}_"
                    self.assertEqual(int((diff != 0).any(-1).sum()), row[prefix+"changed_rows"])
                    self.assertAlmostEqual(float(diff.norm()/origin.norm()), row[prefix+"relative_l2"], places=6)
        self.assertEqual(costs["f"]["h8_group_changes_vs_w"], 0)
        self.assertGreater(costs["f"]["z_vs_a_relative_l2"], 0)

    @torch.no_grad()
    def test_native_after_all_modes(self):
        captured = []
        with self.vi.blocks[15].register_forward_hook(lambda m, a, y: captured.append(y)), \
                self.vi.blocks[23].register_forward_hook(lambda m, a, y: captured.append(y)):
            px, grid = self.pixels
            z = self.vi(px, grid_thw=grid)
        native = self.features["a"]
        self.assertTrue(torch.equal(z, native["z"]))
        window, _ = self.vi.get_window_index(grid)
        for key, rows in zip(("h16", "h24"), captured):
            self.assertTrue(torch.equal(rows.reshape(576, 4, 8), native[key][window]))

    @torch.no_grad()
    def test_independent_sdpa_and_restore(self):
        """Rebuild group means by scatter, SDPA by window, and the residual stream explicitly."""
        vi = self.vi
        h0, phase, full, local, window = v.vision.prefix(vi, *self.pixels)
        h8 = v.vision.blocks(vi, h0, 0, 8, full, local, phase)
        for m in v.MODES[1:]:
            proof = self.info["modes"][m]
            x = h8
            for k in (8, 16):
                span = proof["spans"][str(k)]
                hashes = span["hashes"]
                self.assertEqual(tensor_digest(x), hashes["entry"])
                labels = assignment(m, span["group"]["choices"])
                y0 = average(x, labels)
                self.assertEqual(tensor_digest(y0), hashes["y0"])
                state = y0[labels] if m == "w" else y0
                for layer in range(k, k+7):
                    state = step(vi.blocks[layer], state, labels, phase)
                    self.assertEqual(tensor_digest(state.reshape(36, -1, 8)[:, 0]), proof["probes"][layer])
                y1 = average(state, labels) if m == "w" else state
                self.assertEqual(tensor_digest(y1), hashes["y1"])
                restored = (x.float() + (y1.float() - y0.float())[labels]).bfloat16()
                self.assertEqual(tensor_digest(restored), hashes["exit"])
                x = vi.blocks[k+7](restored, cu_seqlens=full, position_embeddings=phase)
                self.assertTrue(torch.equal(x.reshape(576, 4, 8), self.features[m][f"h{k+8}"][window]))

    def test_aborted_forward_removes_only_own_hooks(self):
        block = self.vi.blocks[8]
        seen = []

        def fail(module, args, out):
            seen.append(len(out))
            raise RuntimeError("interrupt")

        def signatures():
            return [(list(m._forward_pre_hooks), list(m._forward_hooks)) for m in self.vi.modules()]

        clean = signatures()
        with tiny(), block.attn.qkv.register_forward_hook(fail):
            before = signatures()
            with self.assertRaisesRegex(RuntimeError, "interrupt"):
                v._forward(self.vi, *self.pixels, "p")
            self.assertEqual(before, signatures())
        self.assertEqual(clean, signatures())
        self.assertEqual(seen, [1152])

    def test_reject_tampering(self):
        def tamper(path, bad):
            record = copy.deepcopy(self.info)
            item = record["modes"]
            for key in path[:-1]:
                item = item[key]
            item[path[-1]] = bad
            with tiny(), self.assertRaises((AssertionError, ValueError), msg=path):
                v.validate(record)

        for col in range(len(v.COLUMNS)):
            row = self.info["modes"]["f"]["calls"][8]
            tamper(("f", "calls", 8, col), 3456-row[col])
        tamper(("w", "calls", 22, 3), 1152)
        tamper(("p", "calls", 15, 3), 1152)
        tamper(("q", "windows", 1), 32)
        tamper(("a", "full", 1), 15)
        tamper(("f", "probes", 7), "0"*64)
        tamper(("f", "spans", "8", "hashes", "y0"), "0"*64)
        tamper(("w", "spans", "8", "group", "choices_sha256"), "1"*64)
        tamper(("q", "spans", "16", "group", "width"), 1280)
        tamper(("q", "spans", "16", "hashes", "entry"),
               self.info["modes"]["a"]["spans"]["16"]["hashes"]["entry"])
        tamper(("f", "vs_w", "h24", "relative_l2"), float("inf"))
        tamper(("w", "vs_w", "h16"), dict(changed_rows=1, relative_l2=0.1))
        tamper(("p", "hashes", "sin"), "0"*64)
        tamper(("p", "hashes", "xy"), "0"*64)


def assignment(mode, choices):
    slots = torch.arange(4)[None]
    chosen = torch.tensor(choices)[:, None]
    first = ((slots == 0) | (slots == 1+chosen)) if mode in ("p", "q") else slots == chosen
    return (2*torch.arange(576)[:, None] + (~first).long()).flatten()


def average(x, labels):
    sums = torch.zeros((1152, x.size(1))).index_add_(0, labels, x.float())
    return (sums / labels.bincount()[:, None]).bfloat16()


def step(block, state, labels, phase):
    short = len(state) == 1152
    qkv = block.attn.qkv(block.norm1(state))
    if short:
        qkv = qkv[labels]
    query, key, value = qkv.reshape(2304, 3, 2, 4).unbind(1)
    query, key = qwen.apply_rotary_pos_emb_vision(query, key, *phase)
    chunks = [t.reshape(36, 64, 2, 4).transpose(1, 2).contiguous() for t in (query, key, value)]
    context = torch.nn.functional.scaled_dot_product_attention(*chunks).transpose(1, 2).reshape(2304, 8)
    pooled = average(context, labels)
    hidden = state + block.attn.proj(pooled if short else pooled[labels])
    return hidden + block.mlp(block.norm2(hidden))
