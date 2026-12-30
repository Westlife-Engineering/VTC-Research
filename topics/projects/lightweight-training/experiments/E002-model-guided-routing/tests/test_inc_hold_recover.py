from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from e002 import inc_hold_recover as h


class Hold(unittest.TestCase):
    def test_identity(self):
        log = ["t END gpu1 x rc=143 after 10 s"]*5
        history = [dict(event="acquired",card=1,uuid="a",benchmark_pid=100,previous=[k],
                        restored_as="benchmark") for k in range(5)]
        def check():
            return h.caused_by_handoffs(log,history,1,"a",100)
        self.assertTrue(check())
        log.append("t END gpu1 x rc=1 after 10 s")
        self.assertFalse(check())
        log.pop()
        history[2]["previous"] = [1]
        self.assertFalse(check())
        history[2]["previous"] = [2]
        history[1]["benchmark_pid"] = 9
        self.assertFalse(check())

    def test_preexisting_marker(self):
        with tempfile.TemporaryDirectory() as d,patch.object(h.gpu,"BENCH",Path(d)):
            f = Path(d)/"gpu2.giveup"
            f.touch()
            lease = SimpleNamespace(card=2,uid="GPU",worker=(1,"a"))
            self.assertFalse(h.resume_if_ours(lease,f.stat().st_mtime+1))
            self.assertTrue(f.exists())
