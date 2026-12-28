import unittest
from datetime import timedelta

from lt.window_account import START, STOP, span, check_devices, combine


class TestWindow(unittest.TestCase):
    def test_cutoff(self):
        self.assertEqual(span(START,START+timedelta(seconds=20),20.2),(False,20.2))
        self.assertEqual(span(START-timedelta(minutes=2),START+timedelta(seconds=63),183.1),(True,63))
        self.assertEqual(span(STOP-timedelta(seconds=52),STOP,52),(False,52))

    def test_time_boundary(self):
        for a,b,t in ((START,START+timedelta(minutes=30),1800),
                      (STOP,STOP+timedelta(seconds=1),1),(START,START,8)):
            with self.assertRaises(ValueError):
                span(a,b,t)

    def test_overlap(self):
        def item(t,b,gpu=0,uuid="A"):
            return dict(gpu=gpu,uuid=uuid,start=(START+timedelta(seconds=t)).isoformat(),
                        end=(START+timedelta(seconds=b)).isoformat())
        self.assertEqual(check_devices([item(0,3),item(3,4),item(1,4,1,"B")]),2)
        for r in (item(2,4),item(3,4,1),item(3,4,0,"B")):
            with self.assertRaises(ValueError):
                check_devices([item(0,3),r])

    def test_partial_only_once(self):
        rows=[dict(action="eval",crossed=1,seconds=180,within_seconds=30,free_bytes=80<<30),
              dict(action="eval",crossed=0,seconds=90,within_seconds=90,free_bytes=76<<30)]
        a,=combine(rows,("action",))
        self.assertEqual((a["issued"],a["already_running"],a["min_exit_gib"]),(1,1,76))
        self.assertAlmostEqual(a["total_gpu_h"],120/3600)
