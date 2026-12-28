import unittest
import numpy as np

from lt import offset_quality as q


class Decomposition(unittest.TestCase):
    def test_primary_and_efficiency(self):
        x = {m:np.array([3*bool(i&1)+bool(i&2)+5*bool(i&4), i==7],float)
             for m,i in q.BITS.items()}
        out = {(f,k):b-a for f,k,a,b in q.contrasts(x)}
        np.testing.assert_array_equal(out["shared","add_6"],[3,1])
        np.testing.assert_array_equal(out["shared","add_0"],[3,0])
        for f,v in (("shared",3),("object",1),("spatial",5)):
            np.testing.assert_allclose(out[f,"shapley"], [v,1/3])
            np.testing.assert_allclose(out[f,"mean"], [v,1/4])
        del x["center"]
        with self.assertRaises(ValueError):
            list(q.contrasts(x))

    def test_control_drift(self):
        p = dict(first_id=1,pred="A",logits=[3,2],length=250,option_order=["x","y"])
        q.compare({"x":p},{"x":p})
        for change in [dict(first_id=2),dict(logits=[3,2.1]),dict(length=249)]:
            with self.assertRaises(ValueError):
                q.compare({"x":p},{"x":dict(p,**change)})

    def test_paired_interaction(self):
        rows = [dict(visibility=("visible","visible","normal","invisible")[i%4],category=i//8%24)
                for i in range(384)]
        def obs(i,a,m):
            pos = rows[i]["visibility"]=="visible"
            v = int(bool(q.BITS[m]&1) and a=="t320" and i%8==0)
            return dict(**{k:v for k in q.COUNT},ce=2-v,invalid=0,vis_score=1 if pos else -1)
        cells = {(k,b,a,m):[obs(i,a,m) for i in range(len(rows))]
                 for k in q.fo.BUDGETS for b in q.fo.BASES for a in q.ARCHES for m in q.fo.MODES}
        report = q.analyze(rows,cells,draws=10)
        def get(t):
            return next(x for x in report[t] if x["panel"]=="pooled" and x["metric"]=="singles"
                        and x["arch"]=="t320" and x["factor"]=="shared" and x["kind"]=="add_6")
        self.assertEqual((get("effects")["up"],get("effects")["down"]),(48,0))
        for field in ["lo","hi","delta"]:
            self.assertAlmostEqual(get("interactions")[field],.25)
        self.assertTrue(all(x["value"]==1 for x in report["counts"] if x["metric"]=="auc"))

