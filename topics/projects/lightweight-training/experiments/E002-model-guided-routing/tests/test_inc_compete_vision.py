"""V7. Compare the tail replay to an intervention inside the native forward."""
import copy
import json
import unittest
from unittest.mock import patch

import torch
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as qwen

from e002 import inc_compete_vision as v, qwen as native, vision
from e002.runlog import tensor_digest

CELLS = [0, 2, 4, 23, 24, 25, 96, 144, 252, 401, 552, 575]


class Host:
    device = torch.device("cpu")
    features = native.QwenHost.features

    def __init__(self):
        cfg = qwen.Qwen2_5_VLVisionConfig(hidden_size=8, intermediate_size=16, out_hidden_size=12,
                                         num_heads=2, attn_implementation="sdpa")
        self.vi = qwen.Qwen2_5_VisionTransformerPretrainedModel(cfg).eval().bfloat16().requires_grad_(False)
        self.inverse = self.vi.get_window_index(torch.tensor(vision.GRID))[0].argsort()


class Compete(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for p in (patch.multiple(v.sender, HIDDEN=8, WIDTH=12, HEADS=2),
                  patch.multiple(native, HIDDEN=8, WIDTH=12)):
            p.start()
            cls.addClassCleanup(p.stop)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(705)
            cls.host = Host()

            def image():
                return torch.randn(2304, 1176).bfloat16(), torch.tensor(vision.GRID)

            cls.query = image()
            cls.ref = v.stock.stock(cls.host, image())
            cls.wrong = v.stock.stock(cls.host, image())
            cls.args = cls.host, cls.query, cls.ref, cls.wrong

    def test_full_forward_oracle(self):
        vi = self.host.vi
        proj = vi.blocks[31].attn.proj
        shapes, calls = [], []
        with proj.register_forward_hook(lambda m, a, y: shapes.append(list(a[0].shape))), \
                vi.register_forward_hook(lambda *args: calls.append(1)):
            values, trace = v.encode(*self.args, CELLS)
        self.assertEqual(calls, [1])
        self.assertEqual(shapes, [[2304, 8]]*9)
        self.assertEqual(tuple(values), tuple("aymesqwd"))
        v.check_trace(json.loads(json.dumps(trace, allow_nan=False)), CELLS)
        observed = []
        with proj.register_forward_hook(lambda m, a, y: observed.append(a[0])):
            feats, banks, proof = v.stock.stock(self.host, self.query)
        self.assertEqual(trace["query"], proof)
        self.assertEqual(trace["ref"], self.ref[2])
        self.assertEqual(trace["wrong"], self.wrong[2])
        order, _ = vi.get_window_index(self.query[1])
        rows = torch.tensor([4*order.tolist().index(c)+s for c in CELLS for s in range(4)])
        self.assertFalse(torch.equal(rows, rows.sort().values))
        edits, expected = v.op.build(banks[32], self.ref[1][32], self.wrong[1][32],
                                     observed[0], rows, heads=2)
        self.assertEqual(trace["op"], expected)
        self.assertGreater(expected["dose"]["y"]["changed_rows"], 0)
        outside = [i for i in range(576) if i not in CELLS]
        for arm, actual in values.items():
            def replace(module, args):
                context = args[0].clone()
                context[rows] = edits[arm]
                return (context,)

            if arm == "a":
                target = feats
            else:
                with proj.register_forward_pre_hook(replace):
                    target = self.host.features(*self.query)
            for name in ("z", "h32"):
                self.assertEqual(tensor_digest(target[name][outside]), tensor_digest(feats[name][outside]))
            self.assertEqual(actual.dtype, torch.bfloat16)
            self.assertEqual(actual.shape, (12, 12))
            self.assertEqual(tensor_digest(actual), tensor_digest(target["z"][CELLS]), arm)
            self.assertEqual(trace["rows"][arm], tensor_digest(actual))
            self.assertEqual(trace["full"][arm], tensor_digest(target["z"]))

    def test_identical_bank_and_trace(self):
        same = v.stock.stock(self.host, self.query)
        values, trace = v.encode(self.host, self.query, same, same, torch.tensor(CELLS))
        self.assertEqual(len(set(trace["full"].values())), 1)
        for result in values.values():
            self.assertEqual(tensor_digest(result), tensor_digest(same[0]["z"][CELLS]))
        for path in [("projected", "q"), ("rows", "s"), ("full", "a"), ("op", "base_sha"),
                     ("query", "pixels"), ("ref", "z"), ("wrong", "layers", "32", "k")]:
            bad = node = copy.deepcopy(trace)
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = "0"*64
            with self.subTest(path=path), self.assertRaises(ValueError):
                v.check_trace(bad, CELLS)
        with self.assertRaises(ValueError):
            v.check_trace(trace, [1] + CELLS[1:])

    def test_wrong_support_and_cells(self):
        foreign = self.ref[0], self.wrong[1], self.ref[2]
        with self.assertRaisesRegex(ValueError, "support q"):
            v.encode(self.host, self.query, foreign, self.wrong, CELLS)
        for cells in [CELLS[1:], CELLS[::-1], CELLS[:-1]+[552], CELLS[:-1]+[576], [False]+CELLS[1:]]:
            with self.assertRaisesRegex(ValueError, "distinct cells"):
                v.encode(*self.args, cells)

    def test_detect_leak_and_cleanup(self):
        vi = self.host.vi
        proj = vi.blocks[31].attn.proj

        def hooks():
            return [(list(m._forward_hooks), list(m._forward_pre_hooks)) for m in vi.modules()]

        clean = hooks()
        for module, error in [(proj, "unselected projection"), (vi.merger, "unselected merger")]:
            calls = []

            def wrong_row(module, args, out):
                calls.append(1)
                if len(calls) == 3:  # stock, identity, y
                    changed = out.clone()
                    changed[4 if module is proj else 1] += 10
                    return changed

            if module is proj:
                handle = proj.register_forward_pre_hook(lambda m, a: wrong_row(m, a, a[0]))
            else:
                handle = module.register_forward_hook(wrong_row)
            with handle, self.assertRaisesRegex(ValueError, error):
                v.encode(*self.args, CELLS)
            self.assertEqual(clean, hooks())


if __name__ == "__main__":
    unittest.main()
