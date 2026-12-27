import unittest
import gate_scores as gs


class ScoreDiagnostic(unittest.TestCase):
    def test_strict_ties_and_transition(self):
        ids={}; scores={"risk":{},"language":{}}
        for j in range(24):
            s=f"id{j}"
            ids[s]=dict(id=s,dataset="D",product="product",role="A" if j>=20 else "calibration",
                       group_id=s,label=int(j>=22),tiny=j==22)
            for arm in scores:
                scores[arm][s]=(0. if j<=20 else
                   float(j!=21) if arm=="risk" else float(j!=22))
        r=gs.analyze(ids,scores,[("risk","language")])
        t=next(x for x in r["thresholds"] if x["arm"]=="risk")
        self.assertEqual(t["equal_cal"],20)
        self.assertEqual(t["over_cal"],0)
        self.assertEqual(t["tied_A"],2)
        self.assertEqual(r["rates"][0]["macro_auroc"]["point"],100)
        pair=r["contrasts"][0]
        self.assertEqual(pair["transitions"]["fpr"],dict(n=2,rescued=1,lost=0))
        self.assertEqual(pair["transitions"]["tiny_recall"],dict(n=1,rescued=1,lost=0))
        self.assertEqual(pair["recall"]["point"],50)
        self.assertEqual(pair["tiny_recall"]["valid"],2000)
        self.assertNotIn("fixed_threshold",pair)

    def test_arms(self):
        pairs=gs.comparison_list()
        self.assertEqual(len(set(pairs)),len(pairs))
        self.assertTrue(all(a!=b for a,b in pairs))


if __name__=="__main__":
    unittest.main()
