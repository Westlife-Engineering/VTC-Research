"""Test exact loss categories, paired changes and differences of changes."""
import unittest
import numpy as np

from lt import fit_exposure as fx


class Exposure(unittest.TestCase):
    def test_first_failed_condition(self):
        data=dict(vis_alarm=np.array([0,1,1,1,1]), type_alarm=np.array([0,1,1,1,0]),
                  loc_alarm=np.array([1,0,1,1,1]),singles=np.array([0,0,0,1,0]))
        pos=np.ones(5,dtype=bool)
        old=fx.errors(data,pos)
        np.testing.assert_array_equal(old,[0,1,2,3,1])
        changes={(r["before_error"],r["after_error"]):r["count"]
                 for r in fx.transitions(old,np.array([3,3,2,0,1]))}
        self.assertEqual((sum(changes.values()),changes["correct","missed"],
                          changes["attribute_null_or_invalid","correct"]),(5,1,1))
        data["singles"][4]=1
        with self.assertRaises(Exception):
            fx.errors(data,pos)

    def test_misalignment(self):
        for other in ([-1],[1,2],[4]):
            with self.assertRaises(Exception):
                list(fx.transitions(np.array([1]),np.array(other)))

    def test_effects(self):
        key=("visible","raw",None,"singles")
        keys={a:((a,"repeat",192),(a,"original",384)) for a in ("m512","t320")}
        stats={}
        for a,(r,t) in keys.items():
            for k,z in ((r,[1,0,0,0]),(t,[0,1,1,int(a=="t320")])):
                stats[k]={key:(np.repeat(np.mean(z),4),np.array(z))}
        m,x,j=list(fx.effects(keys,stats))
        self.assertEqual((m["up"],m["down"],x["delta"],j["delta"]),(2,1,.5,.25))
        self.assertIsNone(j["up"])
        self.assertEqual(j["lo"],j["hi"])


if __name__=="__main__":
    unittest.main()
