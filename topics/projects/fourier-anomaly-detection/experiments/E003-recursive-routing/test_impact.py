from dataclasses import replace
from unittest import TestCase
from impact import Value,attributes,thresholds,check_primary


class ImpactTest(TestCase):
    def value(self):
        return Value(1.0,7,b"x","pos","view",1,2,"L","a",0.5,None)

    def test_flip_under_equal_set(self):
        x=self.value()
        row=attributes(x,x,.7,1.0,True)
        self.assertTrue(row["rescued"] and row["threshold_only_flip"] and row["same_set_alarm_flip"])
        self.assertTrue(row["same_set_rescued"] and not row["same_set_lost"])
        back=attributes(x,x,1.0,.7,True)
        self.assertTrue(back["same_set_alarm_flip"] and back["same_set_lost"] and not back["same_set_rescued"])
        self.assertFalse(row["set_change"] or row["fixed_alarm_flip"])
        normal=replace(x,hit=None,defect=None)
        other=attributes(normal,normal,.7,1.0,False)
        self.assertTrue(other["lost"] and not other["complete_and_missed"])
        self.assertTrue(other["same_set_lost"] and not other["same_set_rescued"])
        for bad in (replace(x,position="pos2"),replace(x,visual="view2"),replace(x,score=2.0)):
            with self.assertRaises(AssertionError):
                attributes(x,bad,.7,1.0,False)

    def test_gained_all_but_lost(self):
        y=self.value()
        x=replace(y,score=.1,selection=14,hit=2,order=b"y",risk=1)
        row=attributes(x,y,.3,.7,True)
        self.assertTrue(row["gained_all_and_lost_alarm"] and row["all_gain"] and row["complete_and_missed"])
        self.assertEqual(row["displaced"],1)
        self.assertTrue(row["risk_higher"] and row["lost"] and row["fixed_alarm_flip"])
        self.assertFalse(row["threshold_effect"])
        self.assertFalse(row["same_set_alarm_flip"] or row["same_set_lost"] or row["same_set_rescued"])

    def test_order(self):
        y=self.value()
        x=replace(y,order=b"z")
        row=attributes(x,y,.5,.5,True)
        self.assertTrue(row["order_change"] and not row["set_change"])

    def test_threshold(self):
        rows={i:{"id":i,"dataset":"a","product":"b","role":"calibration"} for i in range(20)}
        values={(i,"x"):replace(self.value(),score=float(i)) for i in rows}
        detail=dict(products=[dict(dataset="a",product="b",calibration=20,thresholds={"x":{"point":18}})])
        self.assertEqual(thresholds(rows,detail,values,["x"]),{("a/b","x"):18.0})
