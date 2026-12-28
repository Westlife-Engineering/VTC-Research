"""Synthetic checks for the post-hoc V7b readout."""
from collections import Counter
import unittest

from lt import exchange_validity as ev
from lt.score_io import NONE


def sample():
    row = dict(visibility="visible", questions={})
    arm = {}
    for f in ("vis","type","loc"):
        choices = ("Yes","No") if f=="vis" else ("X","Y",NONE)
        row["questions"][f] = dict(question_id=f, letters=list("ABC"[:len(choices)]),
                                 option_ids=dict(zip("ABC", choices)), answer="A", target=0)
        arm[f] = dict(pred="A",first_id=32,logits=[3,1,0][:len(choices)])
    return row,arm


class ValidityTest(unittest.TestCase):
    def test_invalid_and_menu(self):
        row, arm = sample()
        arm["vis"].update(pred="<eos>",first_id=42)
        counts=Counter()
        v=ev.measure(row,arm,counts)
        self.assertEqual(counts,{("vis",42,"<eos>"):1})
        self.assertFalse(v["actual"] or v["valid"] or v["vis_alarm"])
        self.assertTrue(v["menu"] and v["menu_alarm"] and v["strict_attrs"])

    def test_null_and_tie(self):
        row,arm=sample()
        arm["loc"].update(logits=[1,0,3],pred="C")
        scores=ev.measure(row,arm,Counter())
        self.assertFalse(scores["menu"])
        self.assertTrue(scores["strict_attrs"])
        arm["loc"].update(logits=[3,3,1],pred="B")
        tie=ev.measure(row,arm,Counter())
        self.assertTrue(tie["menu"])
        self.assertFalse(tie["strict_attrs"] or tie["actual"])
        arm["type"].update(pred="C")
        with self.assertRaisesRegex(ValueError,"nonmaximal"):
            ev.measure(row,arm,Counter())

    def test_strata_order_and_negatives(self):
        row,arm=sample()
        negative,bad=sample()
        negative["visibility"]="invisible"
        negative["questions"]["vis"]["answer"]="B"
        bad["vis"].update(pred="B",logits=[1,2])
        n=ev.measure(negative,bad,Counter())
        self.assertIsNone(n["strict_attrs"])
        self.assertEqual(ev.summarize([n],[n],[0])["strict_attrs"],"")
        _,wrong=sample()
        wrong["type"].update(pred="X")
        tables=dict(invalid=[],exchange=[])
        ev.panel([row],{"swap":arm,"base":wrong},"base",tables,section="exchange")
        s=tables["exchange"]
        self.assertEqual(len(s),4)
        self.assertEqual(s[2]["baseline_three"],"invalid")
        self.assertEqual((s[2]["actual_gain"],s[2]["menu_gain"],s[2]["valid_gain"]),(1,0,1))
        self.assertEqual(s[3]["valid"],0)

    def test_both_directions(self):
        row,arm=sample()
        base=ev.measure(row,arm,Counter())
        arm["vis"].update(pred="B",logits=[1,2])
        fail=ev.measure(row,arm,Counter())
        t=ev.summarize([base,fail],[fail,base],[0,1])
        self.assertEqual((t["vis_alarm_gain"],t["vis_alarm_loss"],t["actual"]),(1,1,1))

