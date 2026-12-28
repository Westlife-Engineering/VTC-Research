"""Coverage sanity checks. These use no Real-IAD manifest, images or weights."""
from collections import defaultdict
import unittest

from lt.window_training import activity, tally


def slot(name, k):
    ids = list(range(0, 256, 256 // k))
    return dict(meta=dict(name=name, k=k, hw=[16, 16]), idx=ids,
                sources=[list(range(i, i + 256 // k)) if name == "pool" else [i] for i in ids],
                feature_sha256="a"*64)


def sample(camera=1, source="001", route="global"):
    planned = dict(view_id=f"p/NG/AK/004/C{camera}.jpg", supports=[f"p/OK/{source}/C1.jpg"],
                   k=16, route=route, qids=[f"{camera}/{i}" for i in range(3)])
    return dict(**planned, step=7, ce=[.3]*3, lengths=[93]*3,
                slots=[slot("pool", 16), slot(route, 16)]), planned


class WindowTraining(unittest.TestCase):
    def test_active_and_zero(self):
        self.assertEqual(activity(dict(lr=0, grad=2)), (False, False))
        self.assertEqual(activity(dict(lr=.001, grad=2)), (True, True))

    def test_mixed_parameter_groups(self):
        groups = dict(M=dict(lr=0, grad=.5, update_norm=0), C=dict(lr=.1, grad=.7, update_norm=.2))
        self.assertEqual(activity(dict(grad=1, lr=0, groups=groups)), (True, False))
        groups["M"]["update_norm"] = 1
        with self.assertRaises(ValueError):
            activity(dict(grad=1, lr=0, groups=groups))

    def test_invalid_step(self):
        for g, rate in ((0,1), (1,-1), (float("nan"),0)):
            with self.assertRaises(ValueError):
                activity(dict(lr=rate, grad=g))

    def test_distinct_views_and_inputs(self):
        store = defaultdict(set)
        for a, p in (sample(), sample(), sample(2), sample(1, "002"), sample(1, "001", "div")):
            tally(store, a, p, 7)
        self.assertEqual({k:len(s) for k, s in store.items()},
                         dict(objects=1, images=2, refs=2, ref_objects=2, qids=6, route_views=4,
                              pairs=3, query_inputs=2, visual_inputs=3))

    def test_actual_matches_plan(self):
        a, p = sample()
        with self.assertRaises(ValueError):
            tally(defaultdict(set), a, p, 8)
        with self.assertRaises(ValueError):
            tally(defaultdict(set), a, dict(p, route="div"), 7)
        a["qids"][1] = a["qids"][0]
        with self.assertRaises(ValueError):
            tally(defaultdict(set), a, p, 7)
