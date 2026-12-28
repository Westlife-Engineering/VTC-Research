import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from lt import matched_drift_audit as m


class Assessment(unittest.TestCase):
    def test_ranking(self):
        d = dict(primary=.005, loc_all=-.01, k16_tiny=-.01)
        c = dict(primary=.0001)
        self.assertEqual(m.eligible(d,c), dict(ranking=True,spatial=False))
        self.assertFalse(m.eligible(d,dict(primary=0))["ranking"])
        self.assertFalse(m.eligible(dict(d,k16_tiny=-.010001),c)["ranking"])

    def test_secondary_matched(self):
        d = dict(primary=-.005, loc_all=.018, k16_tiny=.021)
        c = dict(primary=1, loc_all=.01, k16_tiny=0)
        self.assertFalse(m.eligible(d,c)["spatial"])
        self.assertTrue(m.eligible(d,dict(c,k16_tiny=.001))["spatial"])
        self.assertFalse(m.eligible(dict(d,primary=-.006),dict(c,k16_tiny=.001))["spatial"])

    def test_mutation_precedes_labels(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            (p/"lock.json").write_text(json.dumps({"maps":"0"*64}))
            (p/"maps.jsonl").write_text("{}\n")
            with patch.object(m,"panel",side_effect=RuntimeError) as panel:
                with self.assertRaises(AssertionError):
                    m.verified(p)
                panel.assert_not_called()

    def test_balanced_macro(self):
        pos = np.array([1,0,1,1,0],bool)
        group = m.compare_groups(pos,~pos,np.array(["a","a","b","b","b"]),
                                 np.array(["C1"]*5),np.array([2,1,3,2,3]))
        self.assertEqual(group["b","C1"]["auc"],.25)
        val = m.estimate([1,.25],np.arange(2),np.array([[1,1],[2,0],[0,2]]))
        np.testing.assert_equal(val,[.625,1,.25])

