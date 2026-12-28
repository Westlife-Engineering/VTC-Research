from collections import defaultdict
from io import BytesIO
import unittest

import numpy as np
from PIL import Image

from lt import selection_audit as audit


class TestSelection(unittest.TestCase):
    def test_pixels_and_quadrants(self):
        a = np.zeros((1024, 1024), dtype=np.uint8)
        a[511:514, 511:515] = 255
        out = BytesIO()
        Image.fromarray(a).save(out, format="PNG")
        with Image.open(out) as image:
            row = dict(mask_pixels=12, quadrant_counts=[1, 3, 2, 6])
            p = audit.mask_grid(image, row)
            np.testing.assert_array_equal(p[[119, 120, 135, 136]], row["quadrant_counts"])
            self.assertEqual(audit.footprint(p, [136])["mass"], .5)
            with self.assertRaisesRegex(ValueError, "quadrant"):
                audit.mask_grid(image, dict(row, quadrant_counts=[1, 2, 3, 6]))

    def test_ring_and_no_wrap(self):
        p = np.zeros(256, int)
        p[15] = 2
        self.assertEqual(audit.footprint(p, [16])["near_mass"], 0.)
        near = audit.footprint(p, [14, 30, 31])
        self.assertEqual((near["ring"], near["hit"], near["near_only"]), (3, 0, 1))
        direct = audit.footprint(p, [15, 31])
        self.assertEqual((direct["ring"], direct["near_only"], direct["half"]), (1, 0, 1))
        self.assertEqual(audit.state(near, direct), "new")
        self.assertEqual(audit.state(direct, near), "lost")

    def test_integrity(self):
        idx = list(range(16))
        slot = dict(idx=idx, sources=[[i] for i in idx], feature_sha256="a",
                    meta=dict(k=16, hw=[16, 16], name="innovation", selected_innovation=[1.]*16))
        sc = dict(slot, extra_sha256="b", meta=dict(slot["meta"], evidence="map", control="aligned",
                                                   selected_wide=[.5]*16))
        trace = defaultdict(dict)
        audit.audit_slot(slot, 16, "innovation", "v", False, trace)
        audit.audit_slot(sc, 16, "innovation", "v", True, trace)
        with self.assertRaisesRegex(ValueError, "query layout"):
            audit.audit_slot(dict(sc, feature_sha256="c"), 16, "innovation", "v", True, trace)
        with self.assertRaisesRegex(ValueError, "source"):
            audit.audit_slot(dict(sc, sources=[[1, 2]]*16), 16, "innovation", "v", True, trace)
        with self.assertRaisesRegex(ValueError, "wide value"):
            other = dict(sc, meta=dict(sc["meta"], name="wide", selected_wide=[1.]*16))
            audit.audit_slot(other, 16, "wide", "v", True, trace)

    def test_strict_forced(self):
        row = dict(visibility="visible", loc="tl", code="HS", questions={})
        pred = {}
        for f, truth in zip(audit.FIELDS, ("Yes", "HS", "tl", "HS@tl")):
            option_ids = dict(A="No" if f == "vis" else audit.NONE, B=truth, C="fake")
            row["questions"][f] = dict(question_id=f, option_ids=option_ids, target=1,
                                       letters=list(option_ids))
            pred[f] = dict(pred="A", logits=[3., 2., 1.])
        out = audit.outcome(row, pred)
        self.assertTrue(out["forced_both"])
        self.assertFalse(out["alarm"] or out["loc"] or out["type"] or out["singles"])

    def test_transitions_and_group_counts(self):
        panels = {name: [dict(group_id=i, category=str(i), visibility="visible", view_id=str(i),
                              mask_pixels=1) for i in (2*j, 2*j+1)] for j, name in enumerate(audit.DEVS)}
        pixels = np.zeros(256, int)
        pixels[0] = 1
        trace = defaultdict(dict)
        answers = {}
        for k in (16, 64):
            for route in audit.ROUTES:
                answers[k, "m", route] = {}
                for i in range(4):
                    hit = i in ((1, 2) if route == "wide" else (0, 2))
                    yes = i in ((1,) if route == "wide" else (0, 3))
                    trace["query"][k, route, str(i)] = list(range(1-hit, 1-hit+k)), None, None
                    answers[k, "m", route][i] = dict(alarm=yes, loc_response=yes, loc=yes, type=yes,
                                                     singles=yes, forced_loc=True, forced_type=True)
        result = audit.summarize(panels, trace, answers, 16, 42, lambda _: pixels)
        cond = dict(panel="pooled", subset="tiny", route="innovation", base="wide", k=16,
                    adapter="m", metric="loc")
        def keep(row):
            return all(row[k] == v for k, v in cond.items())
        effect, = filter(keep, result["effects"])
        self.assertEqual((effect["up"], effect["down"], effect["up_new"], effect["down_lost"]),
                         (2, 1, 1, 1))
        flow = [r for r in filter(keep, result["flow"]) if r["condition"] not in ("both_alarm","both_loc_response")]
        self.assertEqual(sum(r["n"] for r in flow), 4)
        self.assertEqual(sum(r["up"] for r in flow), 2)
        self.assertEqual(effect["delta"], .25)


if __name__ == "__main__":
    unittest.main()
