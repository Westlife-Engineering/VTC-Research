"""Artificial negative controls for incident detection before opening any score key."""
import copy
import unittest
from blind.checks import validate
from blind.guard import COUNTS,SIZES


def fixture():
    panel,online,reverse = [],[],[]
    ticket = lambda b,j:f"{b*1000+j:032x}"
    for b,n in enumerate(COUNTS,1):
        ids = [ticket(b,j) for j in range(sum(SIZES)+n)]
        panel.append(dict(batch=ticket(b,999),items=ids))
        anchor = dict(train=[[1.,1.]]*16,history=[[1.,1.]]*16,cuts=[0.,0.])
        a,z = [],[]
        for t in ids[sum(SIZES):]:
            event = dict(ticket=t,fixed=dict(y=-3.,alert=False),
                         adaptive=dict(x=2.,y=None,alert=True,call=False))
            a.append(event)
            z.append(dict(**event,oracle=dict(x=2.,y=-3.,alert=True,call=False)))
        online.append(dict(batch=ticket(b,999),anchors=anchor,predictions=a))
        reverse.append(dict(batch=ticket(b,999),anchors=anchor,predictions=z[::-1]))
    return copy.deepcopy(panel),copy.deepcopy(online),copy.deepcopy(reverse[::-1])


class FailClosed(unittest.TestCase):
    def test_complete(self):
        self.assertEqual(len(validate(*fixture())),506)

    def test_incomplete_and_duplicate(self):
        for edit in ("missing","repeat","extra","reorder","missing-arm","unblind"):
            p,a,b = fixture()
            t = a[0]["predictions"]
            if edit=="missing":
                t.pop()
            if edit=="repeat":
                t[1] = t[0]
            if edit=="extra":
                t.append(t[0])
            if edit=="reorder":
                t.reverse()
            if edit=="missing-arm":
                del t[1]["adaptive"]
            if edit=="unblind":
                t[0]["label"] = 1
            with self.assertRaises(ValueError,msg=edit):
                validate(p,a,b)

    def test_both_copies_bad(self):
        for edit in ("unpaid","cut","wrong","nonfinite"):
            p,a,b = fixture()
            for event in (a[0]["predictions"][0],b[-1]["predictions"][-1]):
                if edit=="unpaid":
                    event["adaptive"]["y"] = -3.
                if edit=="wrong":
                    event["adaptive"]["alert"] = False
                if edit=="nonfinite":
                    event["adaptive"]["x"] = float("nan")
            if edit=="cut":
                for batch in (a[0],b[-1]):
                    batch["anchors"]["cuts"][1] = 0.01
            with self.assertRaises(ValueError,msg=edit):
                validate(p,a,b)
