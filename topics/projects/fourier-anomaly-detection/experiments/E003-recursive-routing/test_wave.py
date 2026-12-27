"""CPU-only tests of next-wave registration, shared resources and readout delegation."""
from pathlib import Path
import os
import subprocess as sp
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch,Mock
import numpy as np
import torch
import control
import worker
import study


class ReservationTest(TestCase):
    def setUp(self):
        space=TemporaryDirectory()
        self.addCleanup(space.cleanup)
        self.root=Path(space.name)
        (self.root/"locks").mkdir()
        (self.root/"state").mkdir()
        for mod in (study,control):
            change=patch.object(mod,"R",self.root)
            change.start();self.addCleanup(change.stop)

    def test_running_reservation(self):
        control.put(self.root/"runs/example/study.json",dict(config=dict(reserve_bytes=25000)))
        idx=self.root/"analyses/a.json"
        control.put(idx,dict(run_id="example",status="running"))
        for dev in control.disks(200).values():
            self.assertEqual(dev["cpu"],25000)
            self.assertEqual(dev["free"]-dev["projected"],control.RESERVE+25200)
        control.put(idx,dict(run_id="example",status="passed"))
        self.assertTrue(all(not v["cpu"] for v in control.disks().values()))

    def test_stop_before_work(self):
        (self.root/"state/stop").touch()
        with self.assertRaisesRegex(RuntimeError,"researcher stop"):
            study.cpu_new(self.root/"absent.json")

    def test_meter_lock_lifetime(self):
        with control.lock("timing") as h:
            toy=sp.Popen(["bash","-c","read -r line"],stdin=sp.PIPE,pass_fds=(h.fileno(),))
        try:
            with self.assertRaises(BlockingIOError):
                with control.lock("timing",shared=True):
                    pass
        finally:
            toy.communicate(input=b"done\n",timeout=5)
        with control.lock("timing",shared=True):
            with control.lock("timing",shared=True):
                with self.assertRaises(BlockingIOError):
                    with control.lock("timing"):
                        pass


class ReuseBoundaryTest(TestCase):
    def test_selector_still_runs_on_hit(self):
        f=SimpleNamespace(query=torch.empty(576,1))
        sig=dict(text_rows=37)
        same=dict(score=0.,yes=-1.,no=-1.,position_hash="pos")
        positions=torch.zeros((3,1,229),dtype=torch.int64)
        commands=[
            (np.arange(192,dtype=np.int64),dict(action="one")),
            (np.arange(191,-1,-1,dtype=np.int64),dict(action="two")),
            (np.arange(1,193,dtype=np.int64),dict(action="three"))]
        pick=Mock(side_effect=commands)
        prior=Mock(side_effect=[("ag",same),None])
        with patch.object(worker,"prompt_signature",return_value=sig),patch.object(
                worker,"score",return_value=(1.,-2.,-3.,positions)) as actual:
            records=worker.infer_one(None,f,None,None,["one","two","three"],dict(k=192,audit=False),
                                     None,extra=pick,prior=prior)
        self.assertEqual(pick.call_count,3)
        self.assertEqual(prior.call_count,2)
        self.assertEqual(actual.call_count,1)
        self.assertEqual([r["readout_arm"] for r in records],["@R01/ag","@R01/ag","three"])
        self.assertNotEqual(records[0]["order"],records[1]["order"])
        self.assertEqual(records[0]["position_hash"],records[1]["position_hash"])
        self.assertNotEqual(records[0]["score"],records[2]["score"])
