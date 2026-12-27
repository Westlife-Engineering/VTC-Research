"""D109j. Signs, hard floors, guard precedence and simple-policy priority."""
from unittest import TestCase
import budget_screen as b


class Screen(TestCase):
    def setUp(self):
        one=(230,443,23,43,443,6)
        self.q={a:one for a in (*b.VARIABLE,*b.FIXED,b.PARENT,b.f.P)}
        self.q[b.f.M]=(196,408,27,37,429,9)
        self.refs={a:(229,443,23,42,443,6) for a in b.VARIABLE}
        for side in b.VARIABLE.values():
            for edge in ("lo","hi"):
                self.q["b109_"+side+edge]=one

    def test_strict_comparison_in_each_dataset(self):
        self.assertTrue(all(r["system_quality_necessary"] for r in b.check(self.q,self.refs)))
        self.refs["b109_H_short"]=(205,443,23,43,443,6)
        self.refs["b109_L_short"]=(223,443,23,42,443,3)
        h,l,*_=b.check(self.q,self.refs)
        self.assertFalse(h["tiny_vs_shuffle"])
        self.assertTrue(l["tiny_vs_shuffle"])
        self.assertFalse(l["vs_shuffle"])
        self.assertFalse(h["own_points"] or l["own_points"])

    def test_do_not_treat_average_as_an_entry_test(self):
        self.q["b109_Hhi"]=(205,443,23,45,443,6)
        self.q["b109_Lnormal"]=(205,443,23,45,443,6)
        h,l,*_=b.check(self.q,self.refs)
        self.assertFalse(h["vs_ceil"] or h["own_points"])
        self.assertTrue(l["own_points"])
        self.assertFalse(l["vs_normal"])

    def test_shorter_only_if_competitive(self):
        self.q["b109_L_short"]=(241,443,23,44,443,6)
        self.q["b109_short"]=(220,443,23,42,443,6)
        h,l,s,*_=b.check(self.q,self.refs)
        self.assertTrue(h["own_points"] and l["own_points"])
        self.assertTrue(s["vs_p"] and s["vs_r69"])
        self.assertFalse(s["vs_viable_dynamic"] or s["own_points"])
