"""D131 normal scale cells are independent of the A timing matcher."""
import unittest
import numpy as np

from scale_events import summarize
from timing_sensitivity import masks,quantiles


class ScaleEvents(unittest.TestCase):
    def test_cohorts(self):
        arms=["a","b"]
        rows=[]
        data={}
        for d,j in (("MVTec",4),("VisA",2)):
            for x in range(j):
                i=d+str(x)
                rows.append(dict(dataset=d,product="cup",group_id=i,id=i,label=0,role="scale"))
                data[i]={(v,a):{"ms":float((x+j+v)*(k+1))} for v in (0,1) for k,a in enumerate(arms)}
        report=summarize(rows,arms,data,[["b","a"]])
        self.assertEqual(len(report["timing"]),6)
        for r in report["timing"]:
            samples=[data[z["id"]][j,r["arm"]]["ms"] for z in rows for j in (0,1)
                     if r["dataset"] in (z["dataset"],"mixed")]
            self.assertEqual(r["observations"],len(samples))
            for p in (50,95):
                self.assertAlmostEqual(r["p"+str(p)]["point"],np.percentile(samples,p))
        for r in report["ratios"]:
            for p in ("p50","p95"):
                self.assertEqual(r[p]["valid"],2000)
                self.assertEqual(r[p]["lo"],2)
                self.assertEqual(r[p]["hi"],2)

    def test_pair_and_image_denominators(self):
        keep=masks(np.array([1,0,0,0,0,0],bool),np.array([0,0,0,1,0,0],bool))
        self.assertEqual({k:v.sum() for k,v in keep.items()},dict(all=6,pass_clean=4,image_clean=2))
        w=np.array([[1,1,1],[1,0,2]])
        x=np.arange(6,dtype=float)
        for mask in keep.values():
            result=quantiles(x,w,mask)
            for i,m in enumerate(w):
                values=np.repeat(x[mask],np.repeat(m,2)[mask])
                for p in (50,95):
                    self.assertAlmostEqual(result["p"+str(p)][i],np.percentile(values,p))
