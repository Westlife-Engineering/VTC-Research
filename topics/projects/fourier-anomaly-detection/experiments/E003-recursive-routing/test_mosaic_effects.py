"""D97j synthetic checks. No runtime registry, models, image files or actual samples."""
from copy import deepcopy
import unittest

import numpy as np

import mosaic_effects as m


def report():
    # One tiny, one normal. Four cuts are respectively 1, 2, 3 and 0.
    # Tiny probabilities exceed all but the first cut. Normal exceeds the first only.
    rows = [
        dict(scores=[1.,4.,5.,1.], area=[100,100,0], label=True, tiny=True, role="A"),
        dict(scores=[3.,1.,2.,-1.], area=[0,0,0], label=False, tiny=False, role="A"),
        dict(scores=[1.,2.,3.,0.], area=[0,0,0], label=False, tiny=False, role="calibration")]
    for i, row in enumerate(rows):
        row.update(id=str(i),group=str(i),ds="test",product="p",active=list("xyzw"),position=list("abab"))
    q = dict(dataset="test",product="p",quality=[],effects=[],pairs=[],calibration=1,calibration_groups=1,
             thresholds={a:dict(point=rows[-1]["scores"][j]) for j,a in enumerate(m.NAMES)})
    metrics = ("tiny_recall","recall","fpr")
    for j,a in enumerate(m.NAMES):
        tp,fp = int(j != 0), int(j == 0)
        hits = dict(tiny_recall=tp,recall=tp,fpr=fp)
        q["quality"].append(dict(dataset="test",arm=a,numerator=hits,
                  denominator=dict(tiny_recall=1,recall=1,fpr=1,macro_auroc=1),
                  macro_auroc=dict(point=100*tp), **{k:dict(point=100*v) for k,v in hits.items()}))
    for i,j in m.PAIRS:
        a,b = m.NAMES[i],m.NAMES[j]
        # Reference always correct. R at B or S cutoff misses the tiny, only at S is the normal a FP.
        diff = [-100,-100,100] if i == 0 else [0,0,0]
        fx = {("m97_residual","m97_blur"):[-100,-100,0],
              ("m97_shift","m97_blur_shift"):[0,0,100],
              ("m97_residual","m97_shift"):[-100,-100,100],
              ("m97_blur","m97_blur_shift"):[0,0,100]}[a,b]
        q["pairs"].append(dict(dataset="test",candidate=a,reference=b,
                      fixed_threshold={k:dict(point=v) for k,v in zip(metrics,fx)},
                      transitions={k:dict(rescued=0,lost=int(i==0),n=1) for k in metrics},
                      **{k:dict(point=v) for k,v in zip(metrics,diff)}))
    for contrast in ("first","second","interaction"):
        n = 100 if contrast == "interaction" else 50
        q["effects"].append(dict(dataset="test",factorial="alignment_detail",effect=contrast,
                                 tiny_recall=dict(point=-n),recall=dict(point=-n),fpr=dict(point=n)))
    return rows,q


class MosaicEffects(unittest.TestCase):
    def test_points_scope_and_counterexamples(self):
        data,q = report()
        tables,cases,n = m.summarize(data,m.NAMES,q,[q])
        self.assertGreater(n,0)
        self.assertEqual([x["id"] for x in cases],["0"])
        self.assertIn("clean_loss",cases[0]["flags"])
        self.assertNotIn("all_cut_loss",cases[0]["flags"])
        tiny = next(r for r in tables["interaction"] if r["product"] == "ALL" and
                    r["event"] == "all" and r["size"] == "tiny")
        self.assertEqual((tiny["own_pp"],tiny["matched_pp"],tiny["common_pp"]),(-100.,-100.,-200.))
        self.assertTrue(all(r["n"]==0 and "own_pp" not in r for r in tables["interaction"]
                            if r["size"]=="other"))
        normal = next(r for r in tables["pairs"] if r["size"]=="normal"
                      and r["candidate"]==m.NAMES[0] and r["reference"]==m.NAMES[2])
        self.assertEqual((normal["own_lost"],normal["fixed_lost"],normal["threshold_only"]),(1,0,1))

    def test_registered_scorer(self):
        from io import StringIO
        import paired
        data,_ = report()
        # Two calibration groups allow delete-one sensitivity as in the real scorer.
        data.append(dict(data[-1],id="3",group="3"))
        ids = {r["id"]:dict(id=r["id"],group_id=r["group"],dataset="test",product="p",
                             role=r["role"],label=int(r["label"]),tiny=r["tiny"]) for r in data}
        pred = {a:{r["id"]:((r["scores"][j],"b",None,None,None) if r["role"]=="A"
                              else r["scores"][j]) for r in data} for j,a in enumerate(m.NAMES)}
        d = dict(arms=list(m.NAMES),pairs=m.config()["pairs"],
                 factorials={"alignment_detail":[m.NAMES[j] for j in (m.T,m.B,m.S,m.R)]})
        q,detail = paired.quality(ids,pred,d,StringIO())
        _,_,checks = m.summarize(data,m.NAMES,q,detail["products"])
        self.assertGreater(checks,0)

    def test_corrupt_parents(self):
        rows,q = report()
        bad = deepcopy(q)
        bad["effects"][-1]["recall"]["point"] += 1
        with self.assertRaises(AssertionError):
            m.summarize(rows,m.NAMES,bad,[q])
        bad = deepcopy(q)
        bad["quality"][0]["denominator"]["fpr"] = 2
        with self.assertRaises(AssertionError):
            m.summarize(rows,m.NAMES,q,[bad])
        rows[0]["active"][0] = rows[0]["active"][2]
        with self.assertRaises(AssertionError):
            m.summarize(rows,m.NAMES,q,[q])

    def test_cut_rank_and_matched_control(self):
        values = np.arange(40,dtype=float)[:,None]
        for n, expected in ((19,18),(20,18),(39,37),(40,37)):
            self.assertEqual(m.threshold(values[:n])[0],expected)
        scores = np.array([[2., 2., 2., 2.]])
        cuts = np.array([[1., 2., 2., 2.]])
        d = m.contrasts(scores,cuts)
        self.assertEqual([v.item() for v in d.values()],[1,0,0,1,0])
        f = m.failures(np.array([[0.,5.,2.,1.]]),cuts,np.array([[4,2,0]]))
        self.assertTrue(f["all_cut_loss"][0])

    def test_masks_and_order(self):
        data = dict(id="test",group_id="grp",role="A",product="p",dataset="d",sha256="i",
                    pixel_sha="x",annotation_sha256="y",area=1,label=1,tiny=True)
        ids = list(range(16))
        shifted = [12*(i//12)+(i+6)%12 for i in ids]
        r = dict(data,size="tiny",scores={"residual":[1.]*144},
                 order=dict(residual=ids,shift=shifted),area144=[0]*144)
        r["area144"][12] = r["area144"][18] = 72
        self.assertEqual(m.geometry(data,r),((144,72,72),ids,sorted(shifted)))
        r["order"]["shift"] = ids
        self.assertRaises(AssertionError,m.geometry,data,r)
        cells = {(event,cell):int(mask.sum()) for size,event,cell,mask in m.strata(
            np.ones(4,bool),np.ones(4,bool),np.array([[4,2,0],[4,0,2],[4,3,3],[4,0,0]]))
                 if size=="tiny"}
        for key in m.CELLS:
            self.assertEqual((cells["half",key],cells["zero",key]),(1,1))


if __name__ == "__main__":
    unittest.main()
