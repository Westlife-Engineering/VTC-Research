import unittest
from unittest.mock import patch

from ivt.alarm_check import formats, shifts


class SupplementChecks(unittest.TestCase):
    def setUp(self):
        self.images = [dict(id=x, source="test", category="demo") for x in range(3)]
        self.a = [dict(id=i, generated_ids=[i,13,151645], nt=3, fixed=False,
                       stop="eos", s=s, raw_response=answer)
                  for i,(s,answer) in enumerate(((0., "No."),(.00002,"Yes."),(-.05,"No")))]

    def test_punctuation_does_not_erase_no_or_other(self):
        counts = formats(self.a,self.images)
        self.assertEqual((counts["strict_invalid"],counts["period_invalid"]), (2,0))
        self.assertEqual((counts["other"],counts["period_zero_disagree"]), (1,0))
        self.a[1]["raw_response"] = "Yes.."
        self.assertEqual(formats(self.a,self.images)["period_invalid"],1)

    @patch("ivt.alarm_check.historical_cutoff",return_value=0.)
    def test_two_sided_near_and_id_only_change(self, _):
        other = [dict(r, generated_ids=[73,13,151645]) for r in self.a]
        other[0].update(s=.00003,raw_response="Yes.")
        other[2].update(s=.00001)
        changes = shifts(self.a,other,self.images)
        self.assertEqual(changes["id_only"],2)
        self.assertEqual(changes["period_changes"],1)
        self.assertEqual((changes["common_changes"],changes["common_near_both"]), (2,1))
        self.assertEqual(changes["max_cutoff_distance"],.05)
        with self.assertRaises(AssertionError):
            shifts(self.a,other[::-1],self.images)
