"""Check ties and the gate-independent geometry for P7/P8."""
import unittest

from e002.inc_cheapgeo import QUADS, plurality
from e002.inc_reweight_geo import options
from e002.inc_views_check import label


class GeometryControl(unittest.TestCase):
    def test_priority_only_among_ties(self):
        a, b, c, d = QUADS
        self.assertEqual(plurality([b, a, b, a]), b)
        self.assertEqual(plurality([b, d, a, d]), d)
        self.assertEqual(plurality([d, a, c, b]), d)
        with self.assertRaises(AssertionError):
            plurality([a, b, c, "invalid"])

    def test_orientation_reversal_and_no_mutation(self):
        a, b, c, d = QUADS
        scores = {v:{q:0.0 for q in QUADS} for v in ("I", "HV")}
        # The gap sits between log(4/2) and log(19/7).
        scores["I"][b] = 0.9
        scores["HV"][label(d, "HV")] = 7.0
        pred = options(scores, [a,a,a,b])
        self.assertEqual(pred["I"], b)
        self.assertEqual(pred["I-HV"], d)
        self.assertEqual(pred["vote.4"], a)
        self.assertEqual(pred["I.vote4"], b)
        self.assertEqual(pred["I.vote24"], a)
        self.assertEqual(pred["I-HV.vote24"], d)
        self.assertEqual(sum(scores["HV"].values()), 7.0)

    def test_no_oracle_tie_break(self):
        scores = {v:dict.fromkeys(QUADS, 0) for v in ("I","HV")}
        proposed = list(QUADS)[::-1]
        pred = options(scores, proposed)
        self.assertEqual(pred["vote.4"], QUADS[-1])
        self.assertEqual(pred["I.vote24"], QUADS[0])
        self.assertEqual(pred["I-HV.vote4"], QUADS[0])
