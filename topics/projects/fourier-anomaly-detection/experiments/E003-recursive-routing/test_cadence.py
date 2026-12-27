import unittest
from unittest.mock import patch
import cadence as c


CFG=dict(idle_before_ns=c.IDLE_NS,stage="latency",cadence_record="records/T-cadence.md",
         code=["cadence.py","records/T-cadence.md"])


class CadenceTest(unittest.TestCase):
    def test_strict(self):
        self.assertEqual(c.prepare({}),0)
        for k,v in [("stage","inference"),("idle_before_ns",50),("code",[])]:
            with self.assertRaises(AssertionError):c.prepare(dict(CFG,**{k:v}))

    def test_pause(self):
        with patch("cadence.time.monotonic_ns",side_effect=[0,0,1000,c.IDLE_NS]),patch("cadence.time.sleep") as f:
            c.pause(0)
            c.pause(c.IDLE_NS)
            self.assertEqual(f.call_count,2)

    def test_each_interval(self):
        q=[dict(seq=i,mono_ns=t) for i,t in enumerate([0,500000000,500001000,1000001000,1000001111,1000001222])]
        self.assertEqual(c.verify(q,{}),{})
        self.assertEqual(c.verify(q,CFG)["requests"],2)
        for i in (1,3):
            q[i]["mono_ns"]-=1
            with self.assertRaises(AssertionError):c.verify(q,CFG)
            q[i]["mono_ns"]+=1


if __name__=="__main__":
    unittest.main()
