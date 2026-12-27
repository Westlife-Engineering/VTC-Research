import copy
import unittest
import switches as sw


def fixture(r=1.):
    rec=dict(role="A",id="test",sha256="f"*64)
    arms=["fg","A192",*sw.PAIRS["act"],"ag",sw.P61,sw.MERGER]
    group={}
    for j,name in enumerate(arms):
        item={k:"a" for k in sw.SIGNATURE}
        item.update(rec)
        order=list(range(j,j+192))
        item.update(arm=name,action=name,k=192,order=order,selected=order.copy(),steps=192,
                    readout_arm=name,position_hash=str(j),grid=[24,24],score=1.,yes=2.,no=1.,
                    hit=1,defect=1,coverage=1,branch="single")
        group[name]=item
    group["ag"]=dict(group["A192"],arm="ag",r=r)
    binary={}
    for n,b in enumerate(sw.GATES):
        high=bool(n%2)
        signals={"PKB0131":2. if high else 0.}
        a=sw.PAIRS["act"][int(high)]
        binary[b]=dict(group[a],arm=f"b6_{b}_bin",signals=signals,branch="H" if high else "L")
        if n<2:
            group[arms[5+n]].update(signals=signals,branch="B" if high else "L")
    return copy.deepcopy((rec,group,binary))


class TestSwitches(unittest.TestCase):
    def test_role(self):
        for x in (0,.5,.999999,1.):
            rows={r["arm"]:r for r in sw.derive(*fixture(x))}
            self.assertEqual(set(rows),set(sw.ARMS))
            self.assertEqual(rows["g7_sat_rank"]["action"],"A192" if x==1 else "fg")
            self.assertEqual(rows["g7_p_rank"]["action"],"fg")
            self.assertEqual(rows["g7_m_rank"]["action"],"A192")
            self.assertEqual(rows["g7_sat_act"]["action"],sw.PAIRS["act"][int(x==1)])
    def test_gate_integrity(self):
        for key,value in [("position_hash","d"),("action","wrong"),("branch","H"),
                          ("id","other"),("selected",[1]),("score",5.)]:
            r,g,b=fixture()
            b["p"][key]=value
            with self.assertRaises(ValueError): list(sw.derive(r,g,b))
    def test_sat(self):
        for r in (float("nan"),-1,1.01):
            with self.assertRaises(ValueError): list(sw.derive(*fixture(r)))
        r,g,b=fixture()
        g["ag"]["order"]=g["ag"]["order"][::-1]
        with self.assertRaises(ValueError): list(sw.derive(r,g,b))


if __name__=="__main__":
    unittest.main()
