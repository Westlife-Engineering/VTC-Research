import json
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from timing_devices import qualify,arrange


class TestTimingDevices(unittest.TestCase):
    def test_stable(self):
        cards=[dict(uuid="GPU-"+str(j),used=1,pids=[],free=24145) for j in range(2)]
        self.assertEqual(arrange(cards,None),cards)
        self.assertEqual(arrange(cards,["GPU-2","GPU-1"]),[cards[1]])
        with self.assertRaises(RuntimeError):
            arrange(cards,["GPU-other"])
        cards[0]["pids"]=[101]
        with self.assertRaises(AssertionError):arrange(cards,["GPU-0"])

    def test_no_speed_selection(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"trace"
            rows=[dict(uuid=f"GPU-{j}",index=j,sample=i,run="x",reason=4+(64 if i==0 and j==7 else 0),
                       temp=60-j) for i in range(3) for j in range(8)]
            p.write_text("".join(json.dumps(x)+"\n" for x in rows))
            r=qualify(p,["GPU-6"])
            self.assertEqual(r["priority"],[f"GPU-{j}" for j in (5,4,3,2,1,0,7)])
            self.assertEqual(r["summary"]["GPU-7"]["reject"],1)
            p.write_text("".join(json.dumps(x)+"\n" for x in rows[1:]))
            with self.assertRaises(AssertionError):qualify(p,["GPU-6"])
