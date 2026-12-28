"""CPU checks of reference identities, frozen query content and the format control."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import unittest

import torch

from lt.reference_panels import (DEV, MODES, SLOTS, add_references, allocation, make, read_inputs,
                                 validate_bank, verify, wire)
from lt.routes import Routes


class TestPanels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, _, cls.bank, cls.items = read_inputs(Path(os.environ["LT_ROOT"]))
        cls.panels, cls.report = make(cls.old, cls.bank)

    def test_locked_support(self):
        self.assertEqual(len(self.bank), 24*32)
        for mode in MODES:
            groups = {}
            for name in DEV:
                for r in self.panels[name+"_"+mode]:
                    category = r["category"]
                    self.assertEqual(groups.setdefault(category, r["support_group_ids"]), r["support_group_ids"])
                    for j, group in enumerate(r["support_group_ids"]):
                        ref = self.bank[group][r["camera"]]
                        self.assertEqual(ref["view_id"], r["support_view_ids"][j])
                        self.assertEqual(ref["category"], category)
            self.assertEqual(len(groups), 24)

    def test_unchanged_questions_and_reversal(self):
        for name in DEV:
            for a, b, c in zip(self.old[name], self.panels[name+"_refswap"], self.panels[name+"_ref2027"], strict=True):
                self.assertEqual(wire([a["questions"]]), wire([b["questions"]]))
                self.assertEqual(wire([a["questions"]]), wire([c["questions"]]))
                self.assertEqual(b["group_id"], a["group_id"])
                for field in SLOTS:
                    self.assertEqual(a[field][::-1], b[field])

    def test_seed_is_not_rejection_sampling(self):
        choices = allocation(self.bank, 2027)
        for cat, selected in choices.items():
            candidates = [g for g, v in self.bank.items() if v["C1"]["category"] == cat]
            candidates.sort(key=lambda g: sha256(("2027/"+cat+"/"+g).encode()).digest())
            self.assertEqual(selected, candidates[:2])
        self.assertEqual(self.report["cross"]["old_1_new_1"], ["end_cap", "woodstick"])
        self.assertEqual(sum(map(len, self.report["cross"].values())), 7)
        self.assertEqual(Counter(v["panel"] for v in add_references(self.items, self.bank, self.report).values())["bank"], 445)

    def test_bad_bank_rejected(self):
        for field, value in (("role", "train"), ("visibility", "invisible"), ("mask_pixels", 1),
                             ("camera", "C2"), ("object_defect_code", "QS"), ("mask_sha256", "x")):
            views = deepcopy(next(iter(self.bank.values())))
            views["C1"][field] = value
            with self.assertRaises(AssertionError):
                validate_bank(views)

    def test_drift_rejected(self):
        source = self.old["dev2"]
        for item in ("prompt", "question_id", "duplicate", "seed", "view_id"):
            data = deepcopy(self.panels["dev2_ref2027"])
            row = data[0]
            if item in ("prompt", "question_id"):
                row["questions"]["loc"][item] += "x"
            elif item == "duplicate":
                for field in SLOTS:
                    row[field][1] = row[field][0]
            else:
                row[item] = "changed"
            with self.assertRaises(AssertionError):
                verify(source, data, "dev2", "ref2027", self.bank)

    def test_synthetic_permutation_and_duplicate(self):
        rng = torch.Generator().manual_seed(17)

        def image():
            return dict(hw=(4, 4), z=torch.randn(16, 8, generator=rng),
                        h16=torch.randn(16, 4, 8, generator=rng))

        q, a, b = image(), image(), image()
        ab, ba = Routes(q, [a, b]), Routes(q, [b, a])
        aa, one = Routes(q, [a, a]), Routes(q, [a])
        for x, y in ((ab, ba), (aa, one)):
            self.assertEqual(x.wide, y.wide)
            self.assertEqual(x.deviation, y.deviation)
            for route in ("wide", "global"):
                self.assertTrue(torch.equal(x.route(route, 4)["idx"], y.route(route, 4)["idx"]))
        self.assertEqual(Routes(a, []).route("pool", 8)["meta"]["grid"], [2, 4])


if __name__ == "__main__":
    unittest.main()
