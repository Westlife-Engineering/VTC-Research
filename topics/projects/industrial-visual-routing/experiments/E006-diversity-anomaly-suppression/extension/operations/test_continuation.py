"""Regression against an accidental return to the archived operating limits."""
from pathlib import Path
from unittest.mock import patch
import tempfile
import time
import unittest

from context import AUTH, END, GUARD, ROOT, SCOPES, elapsed_hours, setup
from control import halt,predecessor
from common6 import load,run_dir


class Continuation(unittest.TestCase):
    def test_serial_evidence(self):
        for name,source in [('wide','wide_fleet.ready'),('expanded_normal','en_fleet.wide_ready'),
                            ('site_intervention','site_fleet.predecessor_release'),
                            ('spatial_coverage','wc_fleet.predecessor_release')]:
            with self.subTest(name=name):
                setup(name)
                with patch(source,return_value=None):
                    with self.assertRaisesRegex(ValueError,'check'):
                        predecessor(name)
                with patch(source,return_value=True):
                    predecessor(name)

    def test_dispatch(self):
        # No worker or live control file is touched. An unexpected callback fails before execution.
        for name in SCOPES:
            with self.subTest(name=name):
                f=setup(name)
                self.assertIs(f.elapsed_hours,elapsed_hours)
                self.assertIs(f.GUARD,GUARD)
                self.assertEqual(f.WALL,END)
                self.assertEqual(f.HERE,Path(__file__).resolve().parent)
                with tempfile.TemporaryDirectory(dir=ROOT/'operations') as d:
                    old=f.CONTROL
                    try:
                        f.CONTROL=Path(d)
                        now=END-3600
                        self.assertEqual(f.elapsed_hours([dict(start=now-36*3600)]*8,now),288.)
                        self.assertFalse(halt(now,40*2**30,False))
                        self.assertFalse((f.CONTROL/'stop').exists())
                    finally:
                        f.CONTROL=old

    def test_frozen_and_current_receipts(self):
        old=load(run_dir('extra-cal-MVTec')/'config.json')
        self.assertNotIn('authorization',old)
        for tag in ('extra-test-MVTec','specific-exchange-bootstrap','equal-dev'):
            rec=load(run_dir(tag)/'config.json')
            self.assertEqual(rec['authorization'],AUTH)
            self.assertEqual(rec['budgets'],GUARD)
        self.assertEqual([GUARD[k] for k in ('disk_gib','gpu_hours','hours_from_first')],[None]*3)


if __name__=='__main__':
    unittest.main(verbosity=2)
