"""R122 synthetic point checks. No registered results or timing inputs."""
import unittest
from unittest.mock import patch

import resolution_screen as s


def transfers(q):
    rows = []
    for i, d in enumerate(s.f.DB):
        n = s.f.DEN[3*i]
        old, new, _ = s.half(q, 3*i)
        # Synthetic extreme where every tiny image belongs to the first product.
        for j in range(-1, s.PRODUCTS[d]):
            m, u, v = (n, old, new) if j != 0 else (0, 0, 0)
            twice = 2*v - u
            rows.append(dict(dataset=d, removed="*" if j == -1 else str(j),
                             n=str(m), gain672=str(u), gain616=str(v), twice_margin=str(twice),
                             half_point_ok=str(int(twice >= 0)) if m else "",
                             gain672_pp=format(100*u/m, ".7g") if m else "",
                             gain616_pp=format(100*v/m, ".7g") if m else "",
                             point=format(50*twice/m, ".7g") if m else ""))
    return rows


def quality(q):
    for a, hits in q.items():
        for d, start in zip(s.f.DB, (0, 3), strict=True):
            r = dict(dataset=d, arm=a)
            for j, m in enumerate(s.f.METRICS, start):
                n = s.f.DEN[j]
                r[m+"_n"] = str(n)
                r[m+"_hits"] = str(hits[j])
                r[m+"_point"] = format(100*hits[j]/n, ".7g")
            yield r


class Screen(unittest.TestCase):
    def setUp(self):
        base = (230, 443, 23, 43, 443, 6)
        self.q = {a: base for a in (*s.CANDIDATES, *s.REPLAYS, *s.ORIGINAL, s.R)}
        self.q[s.f.M] = (196, 408, 27, 37, 429, 9)
        self.q[s.f.P] = (228, 447, 20, 44, 439, 5)
        self.q[s.FULL] = (196, 402, 27, 35, 425, 10)
        self.q[s.V] = (194, 394, 34, 33, 413, 11)

    def row(self, a):
        return next(r for r in s.check(self.q) if r["arm"] == a)

    def test_direct_parents_and_offline_replays(self):
        rows = s.check(self.q)
        self.assertEqual([r["arm"] for r in rows], [*s.CANDIDATES, *s.REPLAYS])
        for r in rows[:6]:
            self.assertEqual(r["direct_parent"], s.R if r["arm"] == s.MATCH else s.MATCH)
            self.assertTrue(r["own_points"] and r["system_quality_necessary"])
            self.assertEqual(r["r69_gain_pp"], 0.)
            self.assertLess(r["m_fpr_delta_pp"], 0.)
        for r in rows[6:]:
            self.assertEqual(r["role"], "offline")
            self.assertIsNone(r["direct_parent"])
            self.assertIsNone(r.get("system_quality_necessary"))
            self.assertIsNone(r.get("own_points"))

    def test_half_exact_and_separate_from_system(self):
        self.q[s.MATCH] = (211, 443, 23, 37, 443, 6)
        r = self.row(s.MATCH)
        self.assertTrue(r["half_ok"])
        self.assertFalse(r["own_points"])
        self.assertEqual((r["VisA_twice_margin"], r["MVTec_twice_margin"]), (0, 0))
        self.q[s.MATCH] = self.q[s.R]
        self.q[s.V] = (194, 394, 34, 40, 413, 11)
        r = self.row(s.MATCH)
        self.assertTrue(r["VisA_half_ok"] and r["system_quality_necessary"])
        self.assertFalse(r["MVTec_half_ok"] or r["own_points"])
        self.assertTrue(self.row(s.STATIC)["own_points"])
        self.q[s.V] = (194, 460, 34, 33, 413, 11)
        self.assertFalse(self.row(s.MATCH)["resize616_recall_fpr_ok"])

    def test_no_compensation_across_datasets_or_parents(self):
        self.q[s.FRACTION] = (250, 443, 23, 43, 443, 8)
        r = self.row(s.FRACTION)
        self.assertTrue(r["own_points"] and r["vs_r69"])
        self.assertFalse(r["vs_p"] or r["system_quality_necessary"])
        self.q[s.MATCH] = (241, 443, 23, 43, 443, 6)
        r = self.row(s.CROSS)
        self.assertTrue(r["vs_r69"])
        self.assertFalse(r["vs_direct"] or r["own_points"] or r["system_quality_necessary"])
        self.q[s.MATCH] = (225, 443, 23, 43, 443, 6)
        self.q[s.LOW] = (219, 443, 23, 43, 443, 6)
        r = self.row(s.LOW)
        self.assertTrue(r["vs_direct"])
        self.assertFalse(r["vs_r69"] or r["own_points"] or r["system_quality_necessary"])

    def test_merger_progress_uses_equal_weight(self):
        self.q[s.f.M] = (210, 443, 35, 43, 443, 9)
        r = self.row(s.HIGH)
        self.assertTrue(r["vs_m"] and r["m_fpr_ok"])
        self.assertFalse(r["m_gain_ok"] or r["system_quality_necessary"])
        self.assertAlmostEqual(r["m_gain_pp"], 50*20/506)
        self.q[s.f.M] = (209, 443, 35, 43, 443, 9)
        self.assertTrue(self.row(s.HIGH)["system_quality_necessary"])

    def test_transfer_and_witness_mismatches(self):
        table = transfers(self.q)
        s.verify_transfer(self.q, table)
        with self.assertRaises(AssertionError):
            s.verify_transfer(self.q, table[:-1])
        with self.assertRaises(AssertionError):
            s.verify_transfer(self.q, [dict(table[0], half_point_ok="0"), *table[1:]])
        with self.assertRaises(AssertionError):
            s.verify_transfer(self.q, [*table, table[0]])
        alt = dict(self.q)
        alt[s.R] = (229, 443, 23, 43, 443, 6)
        with self.assertRaises(AssertionError):
            s.verify_transfer(alt, table)

        historical = dict(self.q)
        historical["r66_typical_uen_mad"] = historical.pop(s.R)
        def read(ev, tag, key):
            if key == "transfer":
                return table
            return list(quality(self.q if tag == "S122" else historical))
        with patch.object(s, "_read", read):
            self.assertEqual(s.load()[1], self.q)
            historical["r66_typical_uen_mad"] = alt[s.R]
            with self.assertRaises(AssertionError):
                s.load()


if __name__ == "__main__":
    unittest.main()
