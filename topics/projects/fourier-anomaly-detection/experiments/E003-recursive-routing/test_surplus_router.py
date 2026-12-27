import unittest
from types import SimpleNamespace
import numpy as np
import torch
import joint
from test_joint_diagnostics import sample,prediction
from route_arms import row_signature
import surplus_router as r
import surplus_replay as g
from stage_surplus import design


class Paths(unittest.TestCase):
    def test_order(self):
        rng=np.random.default_rng(994)
        for equal in (True,False):
            mat=rng.normal(size=(576,8)).astype(np.float32)
            mat=mat/np.linalg.norm(mat,axis=1)[:,None]
            a=rng.random(576,dtype=np.float32)
            if equal:
                a[:]=.1;mat[:]=mat[0]
            gram=mat@mat.T
            field=SimpleNamespace(a=torch.tensor(a),gram=gram)
            d,_=joint.select(a,gram,192,"diverse",inspect=True)
            parent=prediction(sample(),r.D,d.tolist(),first=float(a[d[0]]))
            parent.update(maps_sha=row_signature(a),gram_sha=row_signature(gram))
            group={}
            for arm in [r.CHECK,*r.ARMS]:
                order,info=r.pick(field,arm,192)
                group[arm]=dict(prediction(sample(),arm,order.tolist()),**info)
            r.check_one(group,parent)
            group.pop(r.CHECK)
            r.check_one(group,parent)
            group[r.ARMS[0]]["d_order"]="tampered"
            with self.assertRaises(AssertionError):r.check_one(group,parent)

    def test_copy(self):
        make=lambda name,last:prediction(sample(),name,[*range(191),last])
        actions={arm:make(arm,i+192) for i,arm in enumerate(r.ARMS)}
        for branch in ("H","L"):
            old={r.D:make(r.D,220)}
            for i,(key,b) in enumerate(g.HIGH.items()):
                old[b]=dict(make(b,i+240),branch=branch,signals={"PKB0131":2. if branch=="H" else 1.})
                old["m15_p_d_"+key]=dict(old[b] if branch=="H" else old[r.D],branch=branch,signals=old[b]["signals"])
            rows=list(g.derive(actions,old))
            self.assertEqual(len(rows),12)
            for row in rows:
                arm,parent=g.ARMS[row["arm"]]
                self.assertEqual(row["branch"],branch)
                expected=old[parent] if branch=="H" else old[r.D] if arm==r.D else actions[arm]
                self.assertEqual(expected["score"],row["score"])
                self.assertEqual(expected["order"],row["order"])
            old["m15_p_d_j"]["score"]=-1.
            with self.assertRaises(AssertionError):list(g.derive(actions,old))

    def test_design(self):
        pairs,effects,side=design()
        self.assertEqual(len(side),10)
        self.assertEqual(len(effects),8)
        self.assertTrue(all(c in pairs for c in side))
        self.assertTrue(all(len(set(q))==4 for q in effects.values()))
        self.assertEqual(len(set(g.ARMS)),12)


if __name__=="__main__":unittest.main()
