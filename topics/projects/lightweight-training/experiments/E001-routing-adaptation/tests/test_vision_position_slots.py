import unittest
import torch

from lt.host import slot_info
from lt.learn import inputs
from lt.routes import Routes
from lt.vision_position_slots import ROUTES


def pair_fixture(identity=False):
    g = torch.Generator().manual_seed(206)
    def view():
        return dict(hw=(16, 16), z=torch.randn(256, 32, generator=g).bfloat16(),
                    h16=torch.randn(256, 4, 48, generator=g).bfloat16())
    base = Routes(view(), [view()])
    q = Routes(base.q if identity else view(), base.refs)
    q.native = base
    q.vision_position = "identity" if identity else "all_h"
    return q


def config(pair, k=64, feature="map"):
    return dict(action="eval", vision_position=pair.vision_position, k=k, ref_k=[16],
                side=448, slots=[0], taps=[16], deterministic=True, require_cache=True,
                panels=["dev1", "dev2"], feature=feature, routes=list(ROUTES),
                fields=["vis", "type", "loc", "binding"], micro_eval=4)


class PositionReadout(unittest.TestCase):
    def test_replacing_features(self):
        q = pair_fixture()
        for k in (16, 64):
            for feature in ("map", None):
                c = config(q, k, feature)
                native = inputs(q.native, "wide", k, dict(ref_k=[16], feature=feature))
                active = inputs(q, "wide", k, dict(ref_k=[16], feature=feature))
                self.assertFalse(torch.equal(native[1]["idx"], active[1]["idx"]))
                expected = slot_info(native)
                native[1]["z"] = q.z[native[1]["idx"]]
                self.assertNotEqual(expected[1]["feature_sha256"], slot_info(native)[1]["feature_sha256"])
                for name, oracle in zip(ROUTES, (native, active)):
                    self.assertEqual(slot_info(oracle), slot_info(inputs(q, name, k, c)))

    def test_identity(self):
        q = pair_fixture(True)
        for feature in ("map", None):
            c = config(q, feature=feature)
            oracle = inputs(q.native, "wide", 64, dict(ref_k=[16], feature=feature))
            for name in ROUTES:
                self.assertEqual(slot_info(oracle), slot_info(inputs(q, name, 64, c)))

    def test_reject_mixing(self):
        q = pair_fixture()
        c = config(q)
        for overwrite in (dict(routes=["vp_fixed"]), dict(coordinate_edit=1),
                          dict(vision_position="identity"), dict(k=16), dict(micro_eval=1)):
            with self.assertRaises(ValueError):
                inputs(q, "vp_fixed", 64, {**c, **overwrite})
        q.native = pair_fixture()
        with self.assertRaises(ValueError):
            inputs(q, "vp_fixed", 64, c)
