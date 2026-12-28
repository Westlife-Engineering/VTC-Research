import unittest
from itertools import product

import numpy as np

from lt import carry_components as cc
from lt.network_rank import observation
from lt.score_io import FIELDS, NONE


class CarryComponents(unittest.TestCase):
    def test_actual_tie_and_empty_option(self):
        # Synthetic candidate scores with a tied concrete class or a stronger empty option.
        q, p = {}, {}
        for f in FIELDS:
            opts = ["Yes","No"] if f=="vis" else ["target","other",NONE]
            q[f] = dict(question_id=f,answer="A",option_ids=dict(zip("ABC",opts)))
            p[f] = dict(option_order=opts,pred="A",logits=[2,1] if f=="vis" else [2,1,0])
        row = dict(visibility="visible",questions=q)
        p["type"]["logits"] = [2,2,1]
        tied = observation(row,p)
        p["type"].update(pred="C",logits=[2,1,3])
        empty = observation(row,p)
        self.assertEqual([tied["singles"],tied["joint_strict"]],[1,0])
        self.assertEqual([empty["singles"],empty["joint_strict"]],[0,1])
        result = cc.components(*(np.array([[tied[k],empty[k]]]) for k in ("singles","vis_alarm","joint_strict")))
        self.assertEqual(result["retained_nonstrict"].tolist(),[[True,False]])
        self.assertEqual(result["alarm_strict_loss"].tolist(),[[False,True]])

    def test_every_state_pair(self):
        states = [(h,a,s) for h,a,s in product((0,1),repeat=3) if h<=a]
        hit,alarm,strict = np.array(list(product(states,repeat=2))).transpose(2,0,1)
        z = cc.components(hit,alarm,strict)
        self.assertEqual([z[m][:,0].sum() for m in z],[12,12,6,6,6,6,18])
        np.testing.assert_array_equal(z["retained"],hit)
        np.testing.assert_array_equal(z["no_alarm"],1-alarm)
        np.testing.assert_array_equal(z["alarm_strict_loss"],(1-hit)*alarm*strict)
        np.testing.assert_array_equal(z["strict16"],strict)

    def test_reject_invalid_pair(self):
        a = np.array([[0,1]])
        for bad in (np.array([[1,1]]),np.array([[0,-1]]),np.array([1,0])):
            with self.assertRaises(ValueError):
                cc.components(bad,a,a)

    def test_product_pairing(self):
        # All three items of product A move together. B contributes one opposite sign.
        x = np.array([[1,0],[1,0],[1,0],[0,1]],dtype=bool)
        a,b = cc.paired({},"S",np.array(["A","A","A","B"]),dict(one=x,two=x[:,::-1]))
        self.assertEqual((a["n"],a["products"],a["wide_only"],a["div_only"]),(4,2,3,1))
        self.assertEqual((a["delta"],a["lo"],a["hi"]),(.5,-1.,1.))
        self.assertEqual((a["net"],b["net"]),(2,-2))

    def test_reject_identity_drift(self):
        r = dict(arch="m512",mode="base",step="384",k="16",panel="dev1",product="toy",
                 group_id="toy/NG/X",visibility="visible")
        r.update({a+"_"+k:"1" for a in cc.ROUTES for k in ("singles","joint_strict","vis_alarm")})
        for change in ({},dict(k="64",panel="dev2"),dict(k="64",product="a"),dict(k="64",wide_singles="")):
            with self.assertRaises(ValueError):
                cc.bc.unpack([r,{**r,**change}],("base",))

    def test_fixed_cohorts(self):
        identity,cells = {},{}
        for panel,prod,state in product(("dev1","dev2"),("a","b"),("visible","normal","invisible")):
            for i in range(3):
                g = f"{prod}/{panel}/{state}/{i}"
                identity[g] = panel,prod,state
                for arch,k in product(cc.bc.sd.NETS,(16,64)):
                    row = {}
                    for r in cc.ROUTES:
                        hit = (k==64 and i!=2) or (k==16 and r=="wide")
                        strict = (k==64 and i==0) or (k==16 and r=="div")
                        row.update({r+"_singles":int(hit),r+"_joint_strict":int(strict),r+"_vis_alarm":1})
                    cells.setdefault((arch,"base",k),{})[g] = row
        rows,details,_ = cc.analyze(identity,cells,("base",))
        self.assertEqual(len(details),16)
        data = {r["metric"]:r for r in rows if r["panel"]=="pooled" and r["arch"]=="m512"}
        self.assertEqual((data["retained"]["n"],data["retained"]["net"]),(8,8))
        self.assertEqual((data["strict_retained"]["n"],data["strict_retained"]["net"]),(4,-4))
        self.assertEqual(data["strict16"]["net"],-8)
        self.assertEqual(data["fp16"]["n"],12)
