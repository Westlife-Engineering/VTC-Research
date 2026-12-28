import copy
import unittest

import numpy as np
import torch

from lt import coordinate_edit as edit,coordinate_edit_audit as a
from lt.score_io import NONE


def responses(loc="upper-left",winner="upper-right"):
    def field(y,w,menu):
        return dict(raw=w,truth=y,forced=w,tied=False,
                    scores={q:float(q==w) for q in menu})
    return dict(loc=field(loc,winner,[*a.px.QUADS,NONE]),vis=field("Yes","Yes",["Yes","No"]),
                type=field("AK","AK",["AK","YW",NONE]),binding=field("test","test",["test",NONE]))


class EditAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gen=torch.Generator().manual_seed(888)
        cls.z=torch.randn(64,3584,generator=gen).bfloat16()
        cls.idx=torch.arange(0,256,4)

    def test_independent_reconstruction(self):
        d=a.movements(self.idx)
        torch.testing.assert_close(d["restore"],-d["reverse"])
        for view in ("WW","TW"):
            for name in edit.names(view):
                t,m=("original","original") if name==a.BASE else name.split("_")[1:]
                ref,meta=edit.transform(self.z,self.idx,name)
                out,v,_,_,_=a.expected(self.z,d[t],m)
                self.assertTrue(torch.equal(out,ref))
                self.assertLess(a.verify_dose(v,np.array(meta["measurements"]),"q","q"),1e-8)
        with self.assertRaises(ValueError):
            a.verify_dose(v,v,"x","y")
        wrong=v.copy()
        wrong[0,1]+=.001
        with self.assertRaises(ValueError):
            a.verify_dose(v,wrong,"x","x")

    def test_layout_invariants(self):
        base,ledger={},{}
        x=self.idx.tolist()
        q=dict(idx=x,sources=[[i] for i in x],meta=dict(name="wide",k=64,hw=[16,16]),
               feature_sha256=a.rs.signature(self.z))
        t=dict(slots=[dict(ref="W"),q],positions=[[1,3,4]])
        key=("m512","WW","sample")
        a.add_layout(t,key,base,ledger,"wide")
        name="pos_horizontal_read"
        post,meta=edit.transform(self.z,self.idx,name)
        new=copy.deepcopy(t)
        new["slots"][1]["feature_sha256"]=a.rs.signature(post)
        new["slots"][1]["meta"]["coordinate_edit"]=meta
        a.add_layout(copy.deepcopy(new),key,base,ledger,name)
        for part in ("support","coordinates","origin","scores"):
            bad=copy.deepcopy(new)
            if part=="support":
                bad["slots"][0]["ref"]="T"
            if part=="coordinates":
                bad["positions"][0][0]+=1
            if part=="origin":
                bad["slots"][1]["meta"]["coordinate_edit"]["original"]="corrupt"
            if part=="scores":
                bad["slots"][1]["meta"]["selected_wide"]=[]
            with self.assertRaises(ValueError):
                a.add_layout(bad,key,base,ledger,name)

    def test_axis_counterfactual(self):
        r=dict(visibility="visible",loc="upper-left")
        x=responses()
        p=a.stats(r,x,"horizontal")
        q=a.stats(r,x,"vertical")
        self.assertEqual((p["target_truth"],p["target_orth"],p["raw_target"]),(1.,1.,True))
        self.assertEqual((q["target_truth"],q["target_orth"],q["raw_target"]),(0.,-1.,False))
        x["loc"]["raw"]=NONE
        v=a.stats(r,x,"horizontal")
        self.assertFalse(v["raw_target"])
        self.assertTrue(v["forced_target"])
        self.assertEqual(v["true_forced_margin"],-1.)

    def test_product_pairing(self):
        rows=[dict(category="a"),dict(category="a"),dict(category="b")]
        compare=a.Paired(rows,400,12)
        x=[dict(value=1),dict(value=1),dict(value=-1)]
        y=[dict(value=0)]*3
        s=compare.compare({},[0,1,2],x,y)[0]
        self.assertEqual((s["n"],s["products"],s["up"],s["down"]),(3,2,2,1))
        self.assertAlmostEqual(s["delta"],1/3)
        self.assertEqual((s["lo"],s["hi"]),(-1.,1.))
        with self.assertRaises(ValueError):
            compare.compare({},[0,1],x,y)

    def test_contrasts(self):
        for view in a.VIEWS:
            pairs=a.comparisons(view)
            self.assertTrue(all(x in edit.names(view) and y in edit.names(view) for x,y in pairs))
            self.assertEqual(len(pairs),len(set(pairs)))
        rows=[dict(visibility="visible",loc="upper-left")]
        by={"pos_horizontal_read":[responses()],"pos_vertical_read":[responses(winner="lower-left")]}
        self.assertEqual(a.joint_response("WW",rows,by,[0],"read")[0]["target_orth"],1.)
        by={"pos_restore_read":[responses(winner="upper-left")],"pos_reverse_read":[responses()]}
        self.assertEqual(a.joint_response("TW",rows,by,[0],"read")[0]["loc_margin"],2.)


if __name__=="__main__":
    unittest.main()
