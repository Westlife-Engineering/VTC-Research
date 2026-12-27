"""Absolute, inclusive stop and fail-closed checks with fake time and temporary state."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import research_limit as window


class Window(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.state=self.root/"state"
        self.state.mkdir()
        self.file=self.state/"deadline.json"
        self.file.write_text(json.dumps(dict(deadline_utc=window.END,received_utc=window.START,final=True)))
        self.record=patch.object(window,"LOCK",window.sha256(self.file.read_bytes()).hexdigest())
        self.record.start()
        self.addCleanup(self.record.stop)

    def test_absolute(self):
        when=window.datetime.fromisoformat("2026-12-27T15:10:47+08:00").timestamp()
        start=window.datetime.fromisoformat("2026-12-26T19:10:47+00:00").timestamp()
        self.assertEqual(when,window.EPOCH)
        self.assertEqual(when-start,43200)
        for t in (when,when+1):
            with patch.object(window.time,"time",return_value=t):
                self.assertRaises(RuntimeError,window.admit,self.root)
                self.assertRaises(RuntimeError,window.remaining)

    def test_reserve(self):
        with patch.object(window.time,"time",return_value=window.EPOCH-3600):
            window.admit(self.root,window.CPU_RESERVE)
            self.assertRaises(RuntimeError,window.admit,self.root,window.GPU_RESERVE)
        with patch.object(window.time,"time",return_value=window.EPOCH-100):
            window.admit(self.root)
            self.assertRaises(RuntimeError,window.admit,self.root,window.CPU_RESERVE)

    def test_early_stop(self):
        with patch.object(window.time,"time",return_value=window.EPOCH-5000):
            window.admit(self.root,window.GPU_RESERVE)
            (self.state/"stop").touch()
            self.assertRaises(RuntimeError,window.admit,self.root)

    def test_durable_stop_even_if_first_marker_is_lost(self):
        with patch.object(window.time,"time",return_value=window.EPOCH-5000):
            (self.root/"provenance").mkdir()
            for name in ("state/finish-watcher","provenance/research-closed.json"):
                f=self.root/name
                f.touch()
                self.assertRaises(RuntimeError,window.admit,self.root)
                f.unlink()
                f.symlink_to(self.root/"absent")
                self.assertRaises(RuntimeError,window.admit,self.root)
                f.unlink()

    def test_drift(self):
        self.file.write_text("{}")
        self.assertRaises(RuntimeError,window.admit,self.root)
        self.file.unlink()
        self.assertRaises(FileNotFoundError,window.admit,self.root)
