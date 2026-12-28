from copy import deepcopy
import unittest

import numpy as np

from lt import remainder_train_audit as audit


class TestRemainderTraining(unittest.TestCase):
    def test_content_at_fixed_order(self):
        effect=audit.components(np.array([.1,.3,.4,.45]))
        self.assertAlmostEqual(effect["deploy_x"],.2)
        self.assertAlmostEqual(effect["deploy_y"],.05)
        self.assertAlmostEqual(effect["train_y"],.15)
        self.assertAlmostEqual(effect["interaction"],-.15)
        self.assertAlmostEqual(effect["joint"],.35)

    def test_ties_same_intersection(self):
        keys=range(4)
        values=[]
        for i in range(5):
            obs={k:{m:float(k==3) for m in ("alarm","margin","type_gate","loc_gate","singles","first_both",
                     "forced_both","strict_both","share_both","type_margin","loc_margin","strict_type",
                     "strict_loc")} for k in keys}
            for k in keys:
                obs[k]["untied"]=float(i!=k or i>1)
            values.append(("dev1",dict(category=i//2),obs))
        out={k:(g,r) for k,g,r in audit.measurements(values,keys,"visible",100,1)}
        self.assertEqual(out["joint_clean"][0],[1,1,2])
        self.assertEqual(out["joint_clean"][1]["joint_up"],3)
        self.assertEqual(out["strict_both"][1]["joint_up"],5)
        self.assertEqual(out["strict_both"][1]["interaction_lo"],1)

    def test_real_cells(self):
        plans=audit.plans()
        cells={(j["adapter"],route) for j in plans.values() if j["action"]=="eval"
               for route in j["routes"] if route!="policy_image"}
        self.assertEqual(len(cells),42)
        grid=set()
        for mode in audit.MODES:
            for a,e,x,y in audit.squares():
                self.assertNotIn("anchor",x+y)
                for tr in (x,y):
                    for deploy in (x,y):
                        grid.add((mode,tr,deploy))
                        if tr.startswith("rest"):
                            self.assertIn(deploy,("wide","action_"+a,f"rest_{a}_peak",f"rest_{a}_value"))
                        else:
                            self.assertIn((f"c5_{mode}_{tr}",deploy),cells)
        self.assertEqual(len([c for c in grid if c[1].startswith("rest")]),28)

    def test_auc_sign(self):
        samples=[]
        for i in range(8):
            positive=i%2
            y=(0,positive,0,1-positive)
            samples.append(("dev1",dict(visibility="visible" if positive else "normal",category=i//2),
                            {k:dict(margin=y[k]) for k in range(4)}))
        _,_,out=next(audit.measurements(samples,range(4),"auc_normal",50,9))
        self.assertEqual((out["xx"],out["xy"],out["yx"],out["yy"]),(.5,1.,.5,0.))
        self.assertEqual(out["interaction_hi"],-1.)

    def test_donor_and_map_drift(self):
        block={}
        d=np.random.default_rng(20).normal(size=256).tolist()
        plan={"cells":dict(primary=0,near=1,second=31)}
        for action in audit.b5.ACTIONS:
            opened=[0,plan["cells"][action]]
            for mode in ("base","value","peak"):
                idx,sources,peaks=audit.b5.expected(d,opened,mode)
                meta=dict(plan=plan,opened=opened,peaks=peaks,selected_wide=[d[i] for i in peaks],
                          protected=sorted(i for c in opened for i in audit.b5.CELLS[c]))
                block[audit.b5.routes(action)[mode]]=dict(meta=meta,idx=idx,sources=sources,extra_sha256="ok")
        audit.layout(block)
        bad=deepcopy(block)
        bad["rest_near_value"]["extra_sha256"]="drift"
        with self.assertRaisesRegex(ValueError,"content intervention"):
            audit.layout(bad)
        bad=deepcopy(block)
        bad["rest_second_peak"]["sources"][0]=[256]
        with self.assertRaisesRegex(ValueError,"opened cells"):
            audit.layout(bad)


if __name__=="__main__":
    unittest.main()
