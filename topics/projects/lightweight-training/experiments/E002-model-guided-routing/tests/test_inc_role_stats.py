import unittest
import numpy as np

from e002 import inc_ownership_stats as study


class OwnershipTest(unittest.TestCase):
    def test_direction(self):
        for ref in ("A","B"):
            for fst,snd in ((1,0),(0,1),(1,1)):
                values={c:2+fst*(c[0] in "VD")+snd*(c[1]=="V") for c in study.CELLS}
                eff=study.effects(values,ref)
                self.assertEqual((eff["F"],eff["B"]),(snd,fst))
                self.assertEqual(eff["repeated"],fst+snd)
                self.assertEqual(eff["normal_first"],snd-fst)
                self.assertEqual(eff["donor_interaction"],0)
                self.assertEqual(eff["donor_N"],fst)
                self.assertEqual(eff["second_on_V"],snd)
                self.assertEqual(eff["B_minus_halfF"],fst-.5*snd)

    def test_aggregate(self):
        # Product, then batch and camera. Only one route reads the second image alone.
        data,index={},{}
        for i in range(360):
            index[i]=dict(product="p"+str(i//20) if i>=20 else "phone_battery",
                          code="QS" if i%2 else "AK",bin="tiny",batch=str(i%2),
                          camera=str((i%20)//4),donor_id=i^2)
            for route in study.ROUTES:
                for c in study.CELLS:
                    response=int((c[0] in "DV" and route != "ad") or c[1]=="V")
                    data[i,route,c]=dict(m=2.*response-1, g16=response,
                        **{k:response for k in study.FLAGS})
        out=study.summarize(data,index)
        for z in out["decision"]:
            if z["route"]=="paired-ad":
                self.assertEqual(z["cmp_direction"],1)
            if z["route"]=="ad":
                self.assertEqual(z["reverse_weak"],1)
            if z["route"]=="paired":
                self.assertEqual(z["reverse_strong"],1)
            if z["route"]=="all28-full":
                self.assertEqual(z["extra_short"],0)
        self.assertTrue(all(np.isfinite(z["lo"]) for z in out["main"]))
