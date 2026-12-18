from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch

import context as policy
from control import END, GUARD, Handoff, ROOT, SPACE_FLOOR, halt, lockfile, pending_slots, stop
from common6 import load, put, run_dir
import authority


class Test(unittest.TestCase):
    def setUp(self):
        self.dir=tempfile.TemporaryDirectory(dir=ROOT/'operations')
        self.addCleanup(self.dir.cleanup)
        d=Path(self.dir.name)
        self.f=f=SimpleNamespace(F=d,SLOTS=d/'slots',CONTROL=d/'control',ACTIVE=d/'active',
                                 announce=lambda *a,**k:None)
        for path in (f.SLOTS,f.CONTROL,f.ACTIVE):
            path.mkdir()
        (f.CONTROL/'heartbeat').touch()

    def test_halt(self):
        self.assertFalse(halt(END-121,SPACE_FLOOR,False))
        self.assertTrue(halt(END-121,SPACE_FLOOR-1,False))
        self.assertTrue(halt(END-120,SPACE_FLOOR,False))
        self.assertTrue(halt(END-121,SPACE_FLOOR,True))
        self.assertEqual([GUARD[k] for k in ('gpu_hours','disk_gib','hours_from_first')],[None]*3)
        self.assertEqual(GUARD['max_gpus'],8)

    def test_historical(self):
        receipt=load(run_dir('extra-cal-MVTec')/'config.json')
        run=authority.allocate(receipt['tag'],receipt['parents'],**receipt['scope'])
        self.assertEqual(run.name,receipt['run'])
        with self.assertRaises(Exception):
            authority.allocate(receipt['tag'],receipt['parents'],changed=True)

    def test_stop_formats(self):
        path=self.f.CONTROL/'stop'
        self.assertFalse(stop(self.f,time.time()))
        path.touch()
        self.assertTrue(stop(self.f,time.time()))
        path.unlink()
        now=time.time()
        put(path,dict(retire_scheduler=policy.AUTH,time=now))
        self.assertFalse(stop(self.f,now-.001))
        self.assertFalse(stop(self.f,now+.001))
        self.assertTrue(stop(self.f,now+46.))

    def test_concurrent(self):
        f=self.f
        resource=Handoff(f,False)
        self.addCleanup(resource.owned.close)
        self.addCleanup(resource.takeover.close)
        with self.assertRaises(BlockingIOError):
            Handoff(f,False)

    def test_open_slot(self):
        first=self.f.SLOTS/'g0-01'
        last=self.f.SLOTS/'g0-02'
        first.mkdir()
        last.mkdir()
        put(first/'start.json',dict(physical=0))
        put(last/'start.json',dict(physical=0))
        put(first/'end.json',dict())
        self.assertEqual(pending_slots([first,last]),{0:last})

    def test_handoff(self):
        f=self.f
        before=lockfile(f.F/'scheduler.lock')
        self.addCleanup(before.close)
        gate=f.CONTROL/'enabled'
        gate.touch()
        prev=f.SLOTS/'g0-01'
        prev.mkdir()
        put(prev/'start.json',dict(physical=0))
        def delay(_):
            p=f.CONTROL/'heartbeat'
            import os
            t=p.stat().st_mtime_ns+1000000
            os.utime(p,ns=(t,t))
        with patch('control.time.sleep',delay):
            h=Handoff(f,True)
        self.addCleanup(h.takeover.close)
        self.assertFalse(gate.exists())
        self.assertTrue(h.accepting())
        self.assertEqual(h.advance(),{0:prev})
        self.assertFalse((f.CONTROL/'stop').exists())
        put(prev/'end.json',dict())
        self.assertEqual(h.advance(),{})
        self.assertTrue((f.CONTROL/'stop').exists())
        self.assertFalse(stop(f,time.time()))
        before.close()
        self.assertEqual(h.advance(),{})
        self.addCleanup(h.owned.close)
        self.assertTrue(gate.exists())
        self.assertFalse((f.CONTROL/'stop').exists())
        self.assertTrue(h.accepting())

    def test_scope(self):
        for name,(sub,*_) in policy.SCOPES.items():
            self.assertEqual(policy.scope_for(ROOT/sub/'fleet/slots/g0-aa'),name)
        with self.assertRaises(Exception):
            policy.scope_for(ROOT/'bogus/slots/g2')


if __name__=='__main__':
    unittest.main()
