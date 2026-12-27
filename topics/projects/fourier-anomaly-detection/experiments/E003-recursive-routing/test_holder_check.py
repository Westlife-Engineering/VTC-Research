"""Isolated fixture for occupancy log generations. No contact with the live holder."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest import TestCase
from unittest.mock import patch

from control import R
import holder_check as hc


class OccupancyEvidence(TestCase):
    def test_log_boundary(self):
        with TemporaryDirectory(dir=R/"tmp") as td:
            path=Path(td)/"log"
            start="2026-12-27 11:20:00 START gpus=0,1,2,3,4,5,6,7 repeats=500"
            recent=[start]+["2026-12-27 11:20:01 LAUNCH gpu7 vanilla repeats=500"]*40
            path.write_text("\n".join([start,"2026-12-27 11:19:00 STOP",*recent])+"\n")
            self.assertEqual(hc.current_log(path,71),recent)
            path.write_text(start+"\n2026-12-27 11:20:02 STOP\n")
            with self.assertRaises(AssertionError):
                hc.current_log(path)
            path.write_text(start.replace("6,7","6")+"\n")
            with self.assertRaises(AssertionError):
                hc.current_log(path)
            path.write_text("worker started")
            with self.assertRaises(ValueError):
                hc.current_log(path)

    def test_time_and_wait(self):
        self.assertLess(hc.supervisor_start(os.getpid()),time.time()+2)
        with patch("holder_check.Path.read_text",return_value="37 38"),patch("holder_check.arguments") as args:
            args.side_effect=lambda i:["sleep","5" if i==38 else "1"]
            self.assertTrue(hc.polling(29))
            args.side_effect=lambda i:["sleep","1"]
            self.assertFalse(hc.polling(29))
