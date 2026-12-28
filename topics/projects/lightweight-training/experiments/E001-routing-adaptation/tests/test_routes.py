"""CPU-only shape, semantics, determinism and historical parity checks for E001."""
import ast
import json
import sys
import tempfile
import unittest
from itertools import combinations, product
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from lt.routes import route, Routes, _diversity

from lt.routes_r69 import PROJECTS
LEGACY = PROJECTS / "industrial-ad-evidence/experiments/E001-budgeted-evidence"


def features(h=16, w=16, width=48, d=24, dtype=torch.float16):
    return dict(hw=(h, w), z=torch.randn(h*w, width).to(dtype),
                h16=torch.randn(h*w, 4, d).to(dtype))


def old_operators():
    # Select pure functions from historical scripts. Avoid loading their model,
    # dataset, CLI and CUDA initializers in this model-free CPU check.
    env = dict(torch=torch, np=np, F=F, combinations=combinations, product=product)
    paths = {
        "multitask/read.py": ("distance", "selectors"),
        "multitask/regions.py": ("cells",),
        "reallocateqa/automatic.py": ("decide",),
        "reallocateqa/multiread.py": ("locations",),
        "reallocateqa/plan.py": ("pieces",),
        "reallocateqa/measure.py": ("pooling",),
    }
    for rel, names in paths.items():
        path = LEGACY / rel
        tree = ast.parse(path.read_text())
        body = [s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name in names]
        if rel == "reallocateqa/automatic.py":
            src = path.read_text()
            body = ast.parse(src[src.index("GRID ="):src.index("def decide")]).body + body
        exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), env)
    return env


class TestRoutes(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261228)

    def test_legacy_b0_b1_detail(self):
        op = old_operators()
        q, r = [features(14, 14, 3584, 1280) for _ in range(2)]
        for tie in (False, True):
            if tie:
                q["h16"].zero_()
            run = Routes(q, [r])
            d = op["distance"](q["h16"], r["h16"])
            self.assertEqual(run.deviation, d.tolist())
            ids, tiles, grid, pick, glob = op["selectors"](d)
            for name, idx in (("full", ids), ("pool", grid), ("global", glob), ("partition", pick)):
                out = run.route(name, 49)
                self.assertTrue(torch.equal(out["idx"], idx))
                expected = q["z"][tiles].float().mean(1).half() if name == "pool" else q["z"][idx]
                self.assertTrue(torch.equal(out["z"], expected))
            layout = op["locations"](d.tolist())["own"]
            spans = op["pieces"](layout, "hot")
            (fine, repeat), ix, area = op["pooling"](q["z"], spans)
            normal = op["pooling"](r["z"], spans)[0][0]
            for arm, expected in (("detail", fine), ("detail_repeat", repeat), ("detail_normal", normal)):
                out = run.route(arm, 49)
                self.assertEqual(out["meta"]["hot"], layout["hot"])
                self.assertEqual(out["meta"]["coarse"], layout["coarse"])
                self.assertEqual(area.tolist(), list(map(len, out["sources"])))
                self.assertTrue(torch.equal(out["idx"], ix))
                self.assertTrue(torch.equal(out["z"], expected))

    def test_legacy_div(self):
        legacy = PROJECTS / "efficient-industrial-vtc/experiments/E001-lightweight-routing"
        sys.path.insert(0, str(legacy))
        try:
            from ivt.route import diversity, native
        finally:
            sys.path.remove(str(legacy))
        with tempfile.TemporaryDirectory() as tmp:
            original = native.R
            try:
                native.R = Path(tmp)
                for size, k in ((16, 64), (24, 36), (16, 256)):
                    q = features(size, size, 3584)
                    if k == 256:
                        q["z"].zero_()
                    order = diversity(q["z"], q["hw"], k)
                    self.assertEqual(order.tolist(), _diversity(q["z"], k))
                    self.assertTrue(torch.equal(order.sort().values, route("div", q, [], k)["idx"]))
            finally:
                native.R = original

    def test_2shot_max_then_min(self):
        # Different references explain different patches. No single reference
        # explains this whole cell, so swapping max/min would give a false zero.
        q, a, b = [features(1, 1, 2, 2) for _ in range(3)]
        q["h16"][0] = torch.eye(2).repeat(2, 1)
        a["h16"][:] = torch.tensor([1., 0.])
        b["h16"][:] = torch.tensor([0., 1.])
        self.assertEqual(Routes(q, [a, b]).deviation, [1.])
        self.assertEqual(Routes(q, [a, q]).deviation, [0.])

    def test_rank_rounds(self):
        q = features(4, 4)
        q["h16"].zero_()
        run = Routes(q, [q])
        self.assertEqual(run.route("partition", 6)["idx"].tolist(), [0, 1, 2, 3, 8, 10])
        self.assertEqual(run.route("global", 6)["idx"].tolist(), list(range(6)))
        run.deviation = [3., 9., 4., 10.] + [0.] * 12
        self.assertEqual(run.route("partition", 3)["idx"].tolist(), [1, 3, 8])
        self.assertEqual(run.route("partition", 5)["idx"].tolist(), [1, 2, 3, 8, 10])

    def test_pool_bins(self):
        q = features()
        for k in (8, 16, 36, 64, 144):
            out = route("pool", q, [], k)
            self.assertEqual(sorted(i for s in out["sources"] for i in s), list(range(256)))
            self.assertEqual(out["idx"].tolist(), [s[0] for s in out["sources"]])
            expected = torch.stack([q["z"][s].float().mean(0) for s in out["sources"]])
            self.assertTrue(torch.equal(out["z"], expected.half()))
        self.assertEqual(route("pool", q, [], 8)["idx"].tolist(), [0, 4, 8, 12, 128, 132, 136, 140])

    def test_shapes_and_values(self):
        for edge, k, dtype in ((16, 64, torch.bfloat16), (24, 144, torch.float16), (16, 37, torch.float32)):
            q, a, b = [features(edge, edge, 3584, 1280, dtype) for _ in range(3)]
            run = Routes(q, [a, b])
            for name in ("global", "partition", "merger", "div", "detail", "detail_peak",
                         "detail_repeat", "detail_normal"):
                out = run.route(name, k)
                self.assertEqual(out["z"].shape, (k, 3584))
                self.assertEqual(out["z"].dtype, dtype)
                self.assertEqual(out["idx"].dtype, torch.long)
                self.assertEqual(out["idx"].tolist(), sorted(set(s[0] for s in out["sources"])))
                self.assertTrue(torch.isfinite(out["z"]).all())
                json.dumps(out["meta"], allow_nan=False)
                if name.startswith("detail"):
                    self.assertEqual(sorted(i for s in out["sources"] for i in s), list(range(edge**2)))
                    if name == "detail_peak":
                        picks = [max(s, key=run.deviation.__getitem__) for s in out["sources"]]
                        self.assertTrue(torch.equal(out["z"], q["z"][picks]))
                else:
                    self.assertTrue(torch.equal(out["z"], q["z"][out["idx"]]))
            if edge == 24:
                self.assertTrue(torch.equal(run.route("detail", 36)["z"], run.route("pool", 36)["z"]))

    def test_express(self):
        q, a, b = [features(dtype=torch.float32) for _ in range(3)]
        run = Routes(q, [a, b])
        sel = run.route("global", 64)
        matches = []
        for i in sel["idx"].tolist():
            local = [j for j in range(256) if max(abs(i//16-j//16), abs(i%16-j%16)) <= 1]
            matches.append([local[int(F.cosine_similarity(q["z"][i], r["z"][local]).argmax())]
                            for r in (a, b)])
        for name in ("enhance", "residual", "enhance_shuffle"):
            out = run.route(name, 64)
            self.assertTrue(torch.equal(out["idx"], sel["idx"]))
            expected = matches[32:] + matches[:32] if name.endswith("shuffle") else matches
            self.assertEqual(out["meta"]["support_matches"], expected)
            normal = torch.stack([(a["z"][i]+b["z"][j])/2 for i, j in expected])
            src = sel["z"]
            target = F.normalize(src * (1 if name == "residual" else 2) - normal, dim=1)
            torch.testing.assert_close(out["z"], src.norm(dim=1, keepdim=True) * target)
        own = route("residual", q, [q], 64)
        self.assertTrue(torch.equal(own["z"], q["z"][own["idx"]]))

    def test_missing_normal_landmark(self):
        # A missing part becomes indistinguishable from plain background in
        # forward nearest-neighbor search. The support predicts where it was.
        q, r = [features(9, 9, 6, 4) for _ in range(2)]
        for item in (q, r):
            item["z"][:] = torch.eye(6)[0]
        for dim, i in enumerate((13, 37, 40, 43, 67), 1):
            r["z"][i] = torch.eye(6)[dim]
            if i != 40:
                q["z"][i+1] = r["z"][i]
        run = Routes(q, [r])
        self.assertNotIn(41, run.route("merger", 6)["idx"].tolist())
        for name in ("expected", "expected_center", "expected_shuffle"):
            out = run.route(name, 6)
            indices = out["idx"].tolist()
            self.assertIn(41, indices)
            self.assertEqual(len(set(indices)), 6)
            self.assertEqual(out["meta"]["landmarks"][0]["peak"], 40)
            self.assertTrue(torch.equal(out["z"], q["z"][indices]))
        main = run.route("expected", 6)
        self.assertTrue({14, 38}.issubset(main["idx"].tolist()))
        self.assertTrue({44, 68}.issubset(run.route("expected_shuffle", 6)["idx"].tolist()))
        self.assertFalse({14, 38}.intersection(run.route("expected_center", 6)["idx"].tolist()))
        self.assertEqual(route("expected", q, [q, q], 6)["meta"]["landmarks"], [])

    def test_invalid_and_border(self):
        q = features(5, 5)
        out = route("detail", q, [q], 13)
        self.assertEqual(sorted(i for s in out["sources"] for i in s), list(range(25)))
        self.assertEqual(sum(len(s) == 1 for s in out["sources"]), 9)
        q = features()
        for arm, refs, k in (("detail", [q], 36), ("global", [], 64), ("pool", [], 37),
                             ("div", [], 257), ("merger", [q, q, q], 64)):
            with self.assertRaises(ValueError):
                route(arm, q, refs, k)


if __name__ == "__main__":
    unittest.main()
