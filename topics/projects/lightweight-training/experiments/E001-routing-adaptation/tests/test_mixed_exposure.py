"""A2/A3. All synthetic. No development or model input required."""
import unittest

import numpy as np

from lt import mixed_exposure as a


def panel():
    rows=[]
    for i in range(192):
        state=("visible","visible","normal","invisible")[i%4]
        q={}
        for f in a.F:
            neg="No" if f=="vis" else "no-visible-defect"
            answer="A" if state=="visible" else "B"
            opt={"A":f+"-positive","B":neg}
            q[f]=dict(answer=answer,option_ids=opt,semantic_answer=opt[answer],prompt=f+str(i%2))
        rows.append(dict(group_id=i,visibility=state,code="a",loc="b",camera="q",category=str(i%5),
                         questions=q,role="train",support_role="train",support_view_ids=["n"]))
    return rows


def make(n):
    data,inputs={},{}
    for k in a.spec.BUDGETS:
        for m in a.spec.TRAIN:
            routes=a.MIX.get(m,(m,))
            inputs[k,m]=np.array([f"{routes[i%len(routes)]} {i} {k}" for i in range(n)])
            ce=data[k,m]=np.ones((n,3),float)
            if m in a.MIX:
                ce[8:,2]+=k
                if m=="wideMix":
                    ce[8:,0]+=.5
    return data,inputs


class Checks(unittest.TestCase):
    def test_signature(self):
        item=dict(i=1,epoch=0,view_id="v",route="global",k=16,supports=["s"],qids=[1,2,3],
                  step=0,lengths=[12,13,14],ce=[0,1,2],slots=["a","b"])
        h=a.signature(item)
        self.assertEqual(h,a.signature(dict(item,ce=[1,1,2])))
        for field in set(item)-{"ce"}:
            self.assertNotEqual(h,a.signature(dict(item,**{field:None})))
        with self.assertRaises(ValueError):
            a.signature(dict(item,missing=1))

    def test_order(self):
        original=panel()
        after=[original[i] for i in a.stratified_order(original)]
        self.assertGreater(a.verify_schedule(original,after)["moved"],0)
        after[0],after[1]=after[1],after[0]
        with self.assertRaises(ValueError):
            a.verify_schedule(original,after)

    def test_pairing(self):
        data,keys=make(192)
        self.assertEqual(len(a.aligned(data,keys)),12)
        keys[64,"div"][10]="wrong"
        with self.assertRaises(ValueError):
            a.aligned(data,keys)
        data,keys=make(192)
        data[16,"mixed"][0,0]=1.01
        with self.assertRaises(ValueError):
            a.aligned(data,keys)

    def test_interaction(self):
        rows=panel()
        data,_=make(len(rows))
        effects,cohort=a.summaries(rows,data,100,42)
        self.assertEqual(len(cohort),32)
        self.assertEqual(len(a.compact(effects)),11)
        self.assertEqual(len(list(a.matched_items(rows,data))),4*len(rows))
        table={(v["contrast"],v["route"],v["subset"],v["k"],v["field"]):v for v in effects}
        z=table["mixed","div","q4","64-16","loc"]
        self.assertEqual((z["before"],z["after"],z["delta"],z["lo"],z["hi"]),(0,48,48,48,48))
        z=table["mixed","all","q3","16","mean"]
        self.assertAlmostEqual(z["delta"],16/3)
        z=table["replace_global_with_wide","shared","q2","64","vis"]
        self.assertEqual(z["delta"],.5)
        self.assertEqual(z["n"],32)
        self.assertEqual(table["wideMix","wide","all","16","mean"]["n"],64)

    def test_probabilities(self):
        rows=panel()
        data,_=make(len(rows))
        prob=np.array([[.7,.1,.2],[.7,.1,.2]])
        result=a.probabilities(-np.log(prob),["visible","invisible"])
        self.assertAlmostEqual(result[0,0],.7)
        self.assertTrue(np.isnan(result[0,1:]).all())
        np.testing.assert_allclose(result[1],[.3,.9,.8])
        table=a.alarm(rows,data,100,42)
        self.assertEqual(len(table),132)
        self.assertTrue(all(abs(r["delta"])<1e-10 for r in table
                            if r["mix"]=="mixed" and r["metric"]=="yes"))
        self.assertFalse(any(r["subset"]=="visible" and r["metric"]!="yes" for r in table))

    def test_aliases(self):
        i=np.arange(192)
        perf=a.alias_score(i%3,i%3,i//48)[0]
        self.assertEqual(perf["cv_predict"],1)
        self.assertEqual(perf["shared"],0)
        rare=a.alias_score(i,i%3,i//48)[0]
        self.assertAlmostEqual(rare["cv_predict"],1/3)
        self.assertEqual(rare["cv_overlap"],0)
        good=a.alias_score(i%2,i%3,i//48)[0]
        self.assertEqual(good["max_tv"],0)
        self.assertAlmostEqual(good["cv_predict"],1/3)
        alias,levels=a.aliases(panel())
        self.assertEqual(len(alias),31)
        self.assertTrue(all(len(v["value"])==64 for v in levels if v["feature"].endswith("_prompt")))


if __name__=="__main__":
    unittest.main()
