"""Smoke checks for the non-timing stage registry and PID handback."""
import unittest

from launch import ENTRY
from partial_hold import PARTIAL_STAGES,ready_cards


class Partial(unittest.TestCase):
    def test_quality_stages(self):
        self.assertEqual(PARTIAL_STAGES,set(ENTRY)-{"latency"})
        self.assertNotIn("latency",PARTIAL_STAGES)
        self.assertIn("mosaic",PARTIAL_STAGES)
        self.assertIn("partition",PARTIAL_STAGES)
        self.assertIn("directed",PARTIAL_STAGES)
        self.assertIn("origin",PARTIAL_STAGES)
        self.assertIn("geometry",PARTIAL_STAGES)
        self.assertIn("overlap",PARTIAL_STAGES)
        self.assertIn("budget",PARTIAL_STAGES)
        self.assertIn("budget_rgb",PARTIAL_STAGES)
        self.assertIn("mask_audit",PARTIAL_STAGES)
        self.assertIn("anchor_mix",PARTIAL_STAGES)
        self.assertIn("anchor_dose",PARTIAL_STAGES)
        self.assertIn("packed_query",PARTIAL_STAGES)
        self.assertIn("packed_exchange",PARTIAL_STAGES)
        self.assertIn("depth",PARTIAL_STAGES)
        self.assertIn("phase_grid",PARTIAL_STAGES)
        self.assertIn("carrier",PARTIAL_STAGES)
        self.assertIn("resolution_bank",PARTIAL_STAGES)
        self.assertIn("resolution",PARTIAL_STAGES)
        self.assertIn("angular",PARTIAL_STAGES)
        self.assertIn("propagation",PARTIAL_STAGES)
        self.assertIn("confirmation",PARTIAL_STAGES)
        self.assertIn("corner_audit",PARTIAL_STAGES)
        self.assertIn("width_audit",PARTIAL_STAGES)

    def test_retired(self):
        live=[dict(uuid="a",index=3,pids=[11]),dict(uuid="b",index=2,pids=[]),dict(uuid="c",index=5,pids=[44])]
        self.assertEqual(ready_cards(live,{"a":11,"b":22},{"b"}),[2])
        with self.assertRaises(AssertionError):
            ready_cards(live,{"a":11,"b":22},set())
        with self.assertRaises(AssertionError):
            ready_cards(live,{"a":31},{"b"})
        with self.assertRaises(AssertionError):
            ready_cards(live,{"a":31},set())
        live[1]["pids"]=[99]
        self.assertEqual(ready_cards(live,{"a":11,"b":22},{"b"}),[])


if __name__=="__main__":unittest.main()
