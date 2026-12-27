"""CPU-only lease tests. No calls to the real operator script."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import subprocess as sp
import sys
import unittest
from unittest.mock import patch
import control as c
import launch as j


class ControlTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory(dir=os.environ["TMPDIR"])
        self.addCleanup(tmp.cleanup)
        self.tmp=Path(tmp.name)
        (self.tmp/"locks").mkdir()
        (self.tmp/"logs").mkdir()
        context=patch.object(c,"R",self.tmp)
        context.start()
        self.addCleanup(context.stop)

    def toy(self,body,fd=()):
        script='from pathlib import Path\nimport time\n'+body
        t=time.monotonic()
        p=sp.Popen([sys.executable,"-B","-c",script],cwd=self.tmp,pass_fds=fd,
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=""))
        self.addCleanup(p.wait)
        return dict(proc=p,work=self.tmp,start=t)

    def test_done_wake(self):
        t=self.toy('Path("first.json").touch();Path("done.json").touch()')
        self.assertTrue(j.wait_jobs([t],poll=.005))
        self.assertEqual(t["rc"],0)
        self.assertIsNotNone(t["end"])

    def test_failure(self):
        t=self.toy('raise SystemExit(17)')
        self.assertFalse(j.wait_jobs([t],poll=.005))
        self.assertEqual(t["rc"],17)

    def test_timeout(self):
        t=self.toy('time.sleep(10)')
        self.assertFalse(j.wait_jobs([t],poll=.01,toy_timeout=.2))
        self.assertLess(t["seconds"],3)
        self.assertLess(t["rc"],0)

    def test_missing_first(self):
        t=self.toy('Path("done.json").touch()')
        self.assertFalse(j.wait_jobs([t],poll=.005))

    def test_lease_exclusion_and_orphan(self):
        with c.lock("scheduler"):
            self.assertTrue(c.occupied("scheduler"))
            with self.assertRaises(BlockingIOError):
                with c.lock("scheduler"):
                    self.fail()
        with c.lock("workers",shared=True) as f:
            t=self.toy("time.sleep(.3)",(f.fileno(),))
        with patch.object(c,"holding",return_value=False), patch.object(c,"ensure_hold") as ensure:
            self.assertTrue(c.occupied("workers"))
            c.watchcheck(time.monotonic())
            ensure.assert_not_called()
            self.assertEqual(t["proc"].wait(),0)
            self.assertFalse(c.occupied("workers"))
            c.watchcheck(time.monotonic())
            ensure.assert_called_once()

    def test_handover_subprocess_survives_parent(self):
        with c.lock("switch") as f:
            t=self.toy("time.sleep(.3)",(f.fileno(),))
        self.assertTrue(c.occupied("switch"))
        self.assertEqual(t["proc"].wait(),0)
        self.assertFalse(c.occupied("switch"))

    def test_disk(self):
        self.assertTrue(c.disks(0,enforce=True))
        with self.assertRaises(OSError):
            c.disks(100_000_000_000_000,enforce=True)
        with self.assertRaises(ValueError):
            c.disks(None,enforce=True)

    def test_durable_key(self):
        path=self.tmp/"record.json"
        rec={"run":"test","hash":c.digest([1,2,3]),"index":11}
        c.put(path,rec,new=True)
        with self.assertRaises(FileExistsError):
            c.put(path,{"bad":1},new=True)
        self.assertEqual(c.get(path),rec)
        prog=self.toy('import json; x=json.load(open("record.json")); assert x["index"]==11;'
                      'Path("first.json").touch(); Path("done.json").touch()')
        self.assertTrue(j.wait_jobs([prog],poll=.01))

    def test_sealed(self):
        for name in ("B","latency_B","../B","unknown"):
            with self.assertRaises(ValueError):
                j.manifest(name)


if __name__=="__main__":
    unittest.main()
