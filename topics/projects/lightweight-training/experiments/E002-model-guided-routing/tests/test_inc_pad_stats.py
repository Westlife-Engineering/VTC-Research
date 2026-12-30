import unittest

import numpy as np

from e002.inc_pad_stats import criterion, paired_counts


class Decisions(unittest.TestCase):
    def test_boundaries(self):
        self.assertFalse(criterion("batch_hit10", -.02))
        self.assertFalse(criterion("within_auc", -.01 + 1.e-16))
        self.assertTrue(criterion("V_type", -.02-1.e-16))
        self.assertFalse(criterion("N_location", -.02001))
        self.assertTrue(criterion("N_location", -.019))

    def test_transitions(self):
        self.assertEqual(paired_counts([1,0,np.nan,1,1],[0,0,np.nan,0,1]),
                         dict(n=4,original=1,current=3,added=2,lost=0))

    def test_different_population(self):
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            paired_counts([0, np.nan], [np.nan, 1])

    def test_missing_group(self):
        self.assertEqual(paired_counts([np.nan],[np.nan]),dict(n=0,original=0,current=0,added=0,lost=0))
