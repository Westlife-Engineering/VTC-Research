"""R114 readout adapter and identity against D114j, synthetic inputs only."""
import copy
import csv
import io
import unittest

import deletion_stats as ds
from deletion_study import reconcile
from propagation_effects import drop_scores
import propagation_stats as ps
from test_deletion_stats import image
from test_propagation_stats import cal


class Adapter(unittest.TestCase):
    def test_readout(self):
        hits=dict(R=96, M=0, F=96)
        def view(k):
            return dict(k=k, **{t:dict(yes=2., no=1., score=1., position_hash="hash") if k else None
                                for t in ("base","treated","control")})
        views=dict(R=view(0), M=view(192), F=view(384))
        flat=drop_scores(views,hits,"ok")
        self.assertEqual(flat["M"],dict(k=192,base=1.,treated=1.,control=1.))
        self.assertEqual(flat["R"],dict(k=0,base=None,treated=None,control=None))
        self.assertIsNone(drop_scores(None,hits,"insufficient_controls"))
        with self.assertRaises(AssertionError):
            drop_scores(views,hits,"insufficient_controls")
        for arm,side,field,value in [
            ("R",None,"k",1),("R",None,"treated",{}),("F",None,"control",None),
            ("M","treated","position_hash","other"),("F","control","score",2.)]:
            wrong=copy.deepcopy(views)
            row=wrong[arm] if not side else wrong[arm][side]
            row[field]=value
            with self.assertRaises(AssertionError):
                drop_scores(wrong,hits,"ok")

    def test_original_and_both_donors(self):
        for empty in (False,True):
            data=cal("a")+cal("b")+[image("a",0),image("b",0,fail=True),
                  image("b",1,reverse=True,hits=(96 if empty else 4,0,96))]
            a=ds.analyze(data,reps=29)["effects"]
            b=ps.analyze(data,reps=29)["effects"]
            stream=io.StringIO()
            w=csv.DictWriter(stream,fieldnames=list(b[0]))
            w.writeheader()
            w.writerows(b)
            rows=list(csv.DictReader(io.StringIO(stream.getvalue())))
            self.assertEqual(reconcile(a,rows),dict(common_sums=6,common_intervals=4 if empty else 6,empty_layouts=2 if empty else 0))
            r=next(x for x in rows if x["component"]=="common" and x["arm"]=="M")
            for k in ("alarm_net","score_sum","score_hi","treated_shift","control_alarm_shift_pp_lo","treated_shift_hi","n"):
                old=r[k]
                r[k]="731"
                with self.assertRaises(AssertionError):
                    reconcile(a,rows)
                r[k]=old
            with self.assertRaises(AssertionError):
                reconcile(a,rows+[r])


if __name__=="__main__":
    unittest.main()
