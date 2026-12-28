"""Synthetic A13f checks. No predictions or checkpoints required."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

import numpy as np

from lt import specialist_retention as sr


def triplet(state="visible", null=0., tie=False):
    visible = state == "visible"
    group = "p/OK/S1" if state == "normal" else "p/NG/AK/S1"
    rows = []
    for field in sr.FIELDS:
        ids = list(sr.NAMES[field])
        empty = "No" if field == "vis" else sr.NONE
        other = [x for x in ids if x != empty]
        t = ids.index(other[0] if visible else empty)
        z = np.zeros(len(ids))
        z[ids.index(empty)] = null
        z[ids.index(other[0])] = 1
        if tie and field == "type":
            z[ids.index(other[1])] = 1
        rows.append(dict(field=field,group_id=group,object_id=group,view_id="q",support_view_ids=["s"],
                         target=t,option_order=ids,logits=z.tolist(),pred=chr(65+int(z.argmax())),
                         ce=np.logaddexp.reduce(z-z[t])))
    return rows


class TestSpecialistRetention(unittest.TestCase):
    def test_null_shift(self):
        (_,state),x = sr.item(triplet())
        _,y = sr.item(triplet(null=2000))
        self.assertEqual(state,"visible")
        self.assertAlmostEqual(x["specific"],y["specific"])
        self.assertAlmostEqual(y["binary"]-x["binary"],y["ce"]-x["ce"])
        self.assertEqual(y["type_null_minus_truth"],1999)
        self.assertTrue(y["joint_strict"] and not y["vis_alarm"])
        self.assertFalse(sr.item(triplet(tie=True))[1]["joint_strict"])

    def test_empty_truth(self):
        for state in ("normal","invisible"):
            tag,x = sr.item(triplet(state,null=4.))
            self.assertEqual(tag,("p",state))
            self.assertEqual(x["specific"],0)
            self.assertAlmostEqual(x["ce"],x["binary"])
            self.assertTrue(x["singles"])

    def test_alignment(self):
        rows = triplet()
        rows[1]["target"] = rows[1]["option_order"].index(sr.NONE)
        with self.assertRaises(ValueError):
            sr.item(rows)
        rows = triplet()
        rows[1]["group_id"] = "other"
        with self.assertRaises(ValueError):
            sr.item(rows)
        with self.assertRaises(ValueError):
            sr.item(list(reversed(triplet())))

    def test_weighting(self):
        a,b,c = ("p","normal"),("p","visible"),("q","visible")
        wa,ws,wc,wm = sr.product_weights([a,b,b,c],[a,a,b,c,c,c],draws=50)
        np.testing.assert_array_equal(wa[:,0],ws[:,2])
        np.testing.assert_array_equal(wa[:,3],ws[:,5])
        np.testing.assert_allclose(wm[0],[.5,.5,2,1/3,1/3,1/3])
        np.testing.assert_allclose(wa.sum(1),wm.sum(1))
        self.assertGreater(np.ptp(wa.sum(1)),0)
        np.testing.assert_array_equal(wa,wc)
        _,_,wc,wm = sr.product_weights([a,b,c],[b,c,c],draws=50)
        np.testing.assert_allclose(wc[0],[0,1,1])
        np.testing.assert_allclose(wm[0],[1,.5,.5])
        with self.assertRaises(ValueError):
            sr.product_weights([a,b,c],[a,b])

    def test_contribution_and_flips(self):
        items = [sr.item(triplet(y,null=z)) for y,z in zip((*sr.STATES,"visible"),(0.,2.,3.,4.))]
        meta = [tag for tag,_ in items]
        w = np.array([[1,1,1,1],[2,1,1,2],[1,2,2,1]])
        data = {f:np.array([d[f] for _,d in items]) for f in items[0][1]}
        stats = sr.estimates(meta,data,w,w)
        np.testing.assert_allclose(stats["visible","ce_contribution"][0],
                                   w[:,[0,3]] @ data["ce"][[0,3]]/w.sum(1))
        row = {}
        x,y = np.array([0,1,0,0]),np.array([1,0,0,1])
        delta = sr.contrast((w@x/w.sum(1),x,4),(w@y/w.sum(1),y,4),"a",row)
        self.assertEqual((row["a_up"],row["a_down"],delta[0]),(2,1,.25))
        np.testing.assert_allclose(delta,w@(y-x)/w.sum(1))

    def test_digest(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"x"
            f.write_bytes(b"one")
            h = sha256(b"one").hexdigest()
            self.assertEqual(sr.verified(f,h),["one"])
            f.write_bytes(b"two")
            with self.assertRaises(ValueError):
                sr.verified(f,h)


if __name__ == "__main__":
    unittest.main()
