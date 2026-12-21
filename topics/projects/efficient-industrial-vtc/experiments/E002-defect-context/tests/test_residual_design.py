"""Roster and branch checks for the design-only residual diagnostics."""
import unittest

from diagnostics import residual_design as rd


class Panel:
    n = 96
    sealed = False

    def __init__(self):
        self.pairs = {v: {"pair_id": v//2} for v in range(192)}
        self.quick = list(range(8))

    def selected(self, scope, index, total):
        if scope == "quick":
            return self.quick
        if scope != "rest":
            raise ValueError("out of scope")
        return [v for v in range(8, 192) if (v//2-4) % total == index]


class DesignOnly(unittest.TestCase):
    def test_cover(self):
        groups = rd.groups(Panel(), list(range(192)))
        self.assertEqual(list(map(len, groups)), [12]*12 + [10]*4)
        self.assertEqual(sorted(sum(groups, [])), list(range(8, 192)))

    def test_no_sealed_or_repeated_pilot(self):
        p = Panel()
        p.sealed = True
        with self.assertRaises(ValueError):
            rd.groups(p, list(range(192)))
        p.sealed = False
        p.quick[0] = 8
        with self.assertRaises(ValueError):
            rd.groups(p, list(range(192)))

    def test_pairs_keep_both_sides(self):
        p = Panel()
        p.pairs[9], p.pairs[11] = p.pairs[11], p.pairs[9]
        with self.assertRaises(ValueError):
            rd.groups(p, list(range(192)))

    def test_run_identities(self):
        self.assertEqual(len({rd.tag(k, i) for k in ("local", "global") for i in range(rd.TOTAL)}), 32)
        for k, i in (("pointwise", 1), ("local", -1), ("global", 16)):
            with self.assertRaises(ValueError):
                rd.protocol(None, None, None, None, k, i)
