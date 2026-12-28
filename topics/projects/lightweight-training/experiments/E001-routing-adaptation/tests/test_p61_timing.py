"""CPU-only parity with the historical P61 bank, using synthetic single-reference features."""
import copy
import hashlib
import json
import unittest

import numpy as np
import torch

from lt import p61_timing as p
from lt.routes import Routes
from lt.routes_r69 import TAPS, _digest, _upstream


def image():
    return dict(hw=(16, 16), z=torch.randn(256, 3584).bfloat16(),
                **{f"h{t}": torch.randn(256, 4, 1280).bfloat16() for t in TAPS})


def signed(record):
    data = {k: v for k, v in record.items() if k != "sha256"}
    return dict(data, sha256=_digest(data))


class TestP61(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(20261228)
        cls.q, cls.r = image(), image()
        cls.maps = np.random.default_rng(42).random((192, 4, 256), dtype=np.float32)
        cls.fit = json.loads(json.dumps(p._calibrate(cls.maps, {str(i): "mock" for i in range(295)})))

    def test_location_scale_and_boundary_windows(self):
        g = p.prepare(self.fit)
        maps = self.maps.astype(np.float64)
        med = np.median(maps, axis=(0, 2), keepdims=True)
        mad = np.median(abs(maps-med), axis=(0, 2), keepdims=True)
        f = np.sort(((maps-med)/mad).mean(axis=1), axis=1)
        top = f[:, -2:].mean(axis=1)
        for key, values in (("PKB0131", 1.375*top - .375*f[:, -1] + .0625*f.mean(axis=1)),
                            ("MS0297", top + .5*f.mean(axis=1))):
            center = np.median(values)
            np.testing.assert_allclose(np.ravel(g.stats[key]), [center, np.median(abs(values-center))])
        a = maps[:, 0].reshape(192,16,16)
        for i, win in ((0, a[:, :2, :2]), (17, a[:, :3, :3]), (255, a[:, -2:, -2:])):
            np.testing.assert_allclose(g.window[:, i], (win.mean(), win.std()), atol=1e-6)

    def test_guards(self):
        g = self.fit
        pair = Routes(self.q, [self.r])
        for bad in (dict(g, sha256=""), signed(dict(g, shot=2)), signed(dict(g, hw=[24,24])),
                    signed(dict(g, window3=[])), signed(dict(g, manifest_sha256=""))):
            with self.assertRaises(ValueError):
                p.prepare(bad)
        for k in (1, 257, 64.5):
            with self.assertRaises(ValueError):
                p.select(pair, k, g)
        for refs in ([], [self.q, self.r], [dict(self.r, h8=None)],
                     [dict(self.r, h16=self.r["h16"][:, :1])]):
            with self.assertRaises(ValueError):
                p.select(Routes(self.q, refs), 64, g)

    def test_original_router_parity(self):
        native, router, _ = _upstream()
        from bank.assets import HostBank, P61, MODEL_REVISION
        from bank.policy import carried
        actions = set()
        for branch in ("L-fixed", "L-linear", "B", "U", "U-ties"):
            q, r = self.q, self.r
            if branch == "U":
                rng = torch.Generator().manual_seed(1)
                def low_rank():
                    z = torch.randn(256, 24, generator=rng).bfloat16()
                    return torch.nn.functional.pad(z, (0, 3584-24))
                q, r = dict(q, z=low_rank()), dict(r, z=low_rank())
            if branch == "U-ties":
                q = dict(q, z=torch.eye(256, 3584, dtype=torch.bfloat16))
                r = dict(r, z=torch.zeros_like(q["z"]))
            # Move calibration centers solely to exercise each path on a small deterministic input.
            cfg = copy.deepcopy(self.fit)
            stats = cfg["stats"]
            stats["PKB0131"][0] = [100. if branch.startswith("L") else -100.]
            stats["MS0297"][0] = [-100. if branch == "L-fixed" else 100.]
            pair = Routes(q, [r])
            maps = p._FullFields(pair).maps
            if branch.startswith("U"):
                peaks = maps[1:].astype(np.float64).mean(axis=0)
                level = float(np.sort(peaks)[-2])
                stats["layers"] = [[[[level]] * 4], [[[1.]] * 4]]
            cfg = signed(cfg)
            g = p.prepare(cfg)
            raw = {"merger": r["z"], "window3": torch.tensor(cfg["window3"]),
                   **{f"layer{t}": r[f"h{t}"].flatten(0, 1) for t in TAPS}}
            bank = HostBank(pair.hw, raw, g.stats, MODEL_REVISION, "synthetic", 1, None)
            reference = router.BankRouter(P61, bank)
            blocks = {t: q[f"h{t}"].flatten(0, 1) for t in TAPS}
            for k in (16, 64):
                with self.subTest(branch=branch, k=k):
                    order, meta = p.select(pair, k, g if k == 64 else cfg)
                    ids, target = reference.route(q["z"], shape=pair.hw, k=k, blocks=blocks, trace=True)
                    self.assertEqual(target["maps_sha"], hashlib.sha256(maps.tobytes()).hexdigest())
                    self.assertEqual(target["selection_order"], order)
                    self.assertEqual(ids.tolist(), sorted(order))
                    self.assertEqual(meta["branch"], branch[0])
                    for name in ("signals", "action", "branch", "x", "steps", "tracks"):
                        self.assertEqual(meta[name], target[name])
                    if branch.startswith("U"):
                        self.assertEqual(meta["steps"], k+carried(178, k))
                    actions.add(meta["action"])
        self.assertEqual(actions, set(native.PARAMETERS))


if __name__ == "__main__":
    unittest.main()
