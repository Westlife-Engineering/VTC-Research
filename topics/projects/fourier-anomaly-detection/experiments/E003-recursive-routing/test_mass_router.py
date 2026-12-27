import unittest
import numpy as np

import mass_router as mr
import mass_replay as mix
from binary_inputs import SOURCE


class MassRouterTest(unittest.TestCase):
    def test_shapes(self):
        rng=np.random.default_rng(123)
        for n in (17,64):
            a=rng.random(n,dtype=np.float32)
            gram=rng.random((n,n),dtype=np.float32)
            for mode in [mr.CHECK,*mr.ARMS]:
                o,stats=mr.compute(a,gram,12,mode,trace=True,check=True)
                self.assertEqual(o[0],a.argmax())
                self.assertEqual(stats["first_score"],a.max())
                measured,_=mr.compute(a,gram,12,mode)
                np.testing.assert_array_equal(o,measured)
                self.assertEqual(mr.needs(mode),((),("merger",)))

    def test_shortcuts(self):
        def row(a,value,branch):
            rec=dict.fromkeys(SOURCE,1)
            rec.update(arm=a,action=a,score=value,branch=branch,signals={"PKB0131":1.256},
                       readout_arm=a,order=[1],selected=[1])
            return rec
        act={a:row(a,0.5,"single") for a in mr.MODES}
        for b in ("H","L"):
            old={a:row(a,1.25,b) for a in mix.HIGH.values()}
            actual=list(mix.derived(act,old))
            self.assertEqual(len(actual),6)
            for r in actual:
                self.assertEqual(r["branch"],b)
                self.assertEqual(r["score"],1.25 if b=="H" else 0.5)
                self.assertEqual(r["readout_arm"],r["action"])
            act["r25_mass"]["visual_hash"]="wrong"
            with self.assertRaises(AssertionError):list(mix.derived(act,old))
            act["r25_mass"]["visual_hash"]=1


if __name__=="__main__":
    unittest.main()
