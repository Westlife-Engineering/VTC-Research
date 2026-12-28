"""Synthetic CPU checks, no real images, historical fits or CUDA."""
import ast
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from lt import timing_bank as b
from lt.routes_r69 import E003


def reference():
    # Exercise only the pure historical decision. Loading the study imports its runner.
    path = E003 / "simple_medoid.py"
    node = next(x for x in ast.parse(path.read_text()).body if isinstance(x, ast.FunctionDef)
                and x.name == "classify")
    policy = b._dependencies()[-1]
    env = dict(np=np, math=math, base=SimpleNamespace(bg=SimpleNamespace(old=policy)))
    exec(compile(ast.Module([node], []), str(path), "exec"), env)
    return env["classify"]


class TimingBankTest(unittest.TestCase):
    def test_fit_and_cache(self):
        rng = np.random.default_rng(44)
        maps = rng.random((32, 4, 576), dtype=np.float32)
        maps[0, :, :2] = 2  # both highest cells count
        index = rng.integers(4, size=(3, 32, 576), dtype=np.uint8)
        gate = b._fit(maps)
        prior = reference()
        scores = np.array([prior(row, 0.)[2]["pool"] for row in maps])
        self.assertEqual(scores[0], 128.)
        med = np.median(scores)
        mad = np.median(abs(scores-med))
        self.assertEqual(gate["cut"]*8, med+1.255*1.4826*mad)
        data = b._pack(index, maps, "mock")
        actual, meta = b._unpack(data, "mock", maps[:, 0])
        np.testing.assert_array_equal(actual, index)
        self.assertEqual(meta["gate"], gate)
        with self.assertRaises(ValueError):
            b._unpack(data, "other", maps[:, 0])
        with self.assertRaises(ValueError):
            b._unpack(data, "mock", maps[::-1, 0])
        index[1, 3, 85] = 4
        with self.assertRaises(ValueError):
            b._unpack(b._pack(index, maps, "mock"), "mock", maps[:, 0])
        for value in (np.nan, 0., 2.1):
            with self.assertRaises(ValueError):
                b._fit(np.full_like(maps, value))

    def test_whole_image_loo(self):
        _, _, router, subset, _ = b._dependencies()
        torch.manual_seed(101)
        full = torch.randn(32, 4*5, 8).bfloat16()
        compact, _ = subset.compact(full, "typical")
        actual = b._loo(full, compact, router)
        for i, q in enumerate(full):
            sim = router.normalize(q) @ router.normalize(compact.flatten(0, 1)).T
            sim[:, i*5:(i+1)*5] = -torch.inf
            check = (1.-sim.amax(1).clamp(-1, 1)).view(5, 4).amax(1)
            np.testing.assert_allclose(actual[i], check.numpy(), atol=1e-6)

    def test_r69_actions_and_positions(self):
        _, native, router, _, _ = b._dependencies()
        prior = reference()
        torch.manual_seed(778)
        # Keep full geometry. Narrow the feature width and reference count for CPU.
        z = torch.randn(576, 12).bfloat16()
        blocks = {t: torch.randn(2304, 8).bfloat16() for t in b.TAPS}
        short = dict(merger=torch.randn(4*576, 12).bfloat16(),
                     **{f: torch.randn(4*576, 8).bfloat16() for f in b.LAYERS})
        x, normal = router.normalize(z), router.unit_rows(short["merger"])
        anomaly, distances = router._similarities(x, normal)
        layers = [router.patch_scores(blocks[t], short[f"layer{t}"], 576)[0] for t in b.TAPS]
        maps = torch.stack([anomaly, *layers]).numpy()
        score = prior(maps, 0.)[2]["pool"]/8
        residual = router._residual_gram(x, normal, router._nearest(distances)).numpy()
        for cut, k in ((score, 192), (np.nextafter(score, np.inf), 72)):
            branch, action, signals = prior(maps, cut)
            expected, _ = native.select(action, b.GRID, k, (x @ x.T).numpy(), maps[0],
                                        residual if branch == "L" else None)
            ids, info = b._r69(z, blocks, short, cut, k)
            self.assertEqual((info["branch"], info["action"], info["signals"]), (branch, action, signals))
            self.assertEqual(info["residual_used"], cut > score)
            self.assertEqual(info["bank_bytes"], sum(t.nbytes for t in short.values()))
            self.assertEqual(ids, sorted(expected.tolist()))

    def test_query_and_output_guards(self):
        scalar = torch.tensor(1., dtype=torch.bfloat16)
        q = dict(z=scalar.expand(576, 3584), hw=b.GRID,
                 **{f"h{t}": scalar.expand(576, 4, 1280) for t in b.TAPS})
        router = Mock()
        router.bank.raw = {"window3": torch.ones(2, 576)}
        bank = b.TimingBank(scalar.device, {"cat": (router, None, 0)},
                            dict(products={"cat": dict(p61_tensor_bytes=698356224)}))
        for inputs in ((q, "other", b.P61, 192), (q, "cat", b.P61, 64), (q, "cat", "lf", 192),
                       (dict(q, hw=(16, 16)), "cat", b.R69, 72), (dict(q, h8=None), "cat", b.P61, 72)):
            with self.assertRaises(ValueError):
                bank.select(*inputs)
        for branch, size in (("B", 698356224), ("U", 698351616), ("L", 698351616)):
            info = dict(branch=branch, method=b.P61, bank_bytes=size, signals={}, bank_references=32)
            router.route.return_value = torch.arange(192), info
            self.assertEqual(bank.select(q, "cat", b.P61, 192)[0], list(range(192)))
            self.assertEqual(router.route.call_args.kwargs["blocks"][16].shape, (2304, 1280))
            info["bank_bytes"] -= 1
            with self.assertRaises(ValueError):
                bank.select(q, "cat", b.P61, 192)
            info["bank_bytes"] = size
            router.route.return_value = torch.zeros(192), info
            with self.assertRaises(ValueError):
                bank.select(q, "cat", b.P61, 192)
