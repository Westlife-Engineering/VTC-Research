"""Camera and permutation controls must survive the same simple checks as real pairs."""
from copy import deepcopy
import unittest

from lt.data_audit import validate_pairs
from lt.data_extra import bundles


class ControlsTest(unittest.TestCase):
    def setUp(self):
        states = [('visible', 'invisible')] * 2 + [('invisible', 'visible')] * 2 + [('normal', 'normal')] * 4
        self.records = []
        self.groups = {}
        for i, (x, y) in enumerate(states):
            gid = str(i)
            left, right = [dict(group_id=gid, category='cat', camera=c, role='design', visibility=v,
                                questions={'vis': {'prompt': 'same'}})
                           for c, v in [('C1', x), ('C2', y)]]
            self.groups[gid] = {'C1': left, 'C2': right,
                                **{f'C{k}': dict(visibility='normal' if i >= 4 else 'excluded')
                                   for k in (3, 4, 5)}}
            self.records.append(dict(group_id=gid, permuted_group_id=str(i ^ 1), bundle_id='bundle',
                                     left=left, right=right, relation='change' if i < 4 else 'stable'))

    def test_camera_balance(self):
        validate_pairs(self.records)
        broken = deepcopy(self.records)
        broken[1]['left']['camera'] = 'C2'
        with self.assertRaises(ValueError):
            validate_pairs(broken)
        self.records[2]['permuted_group_id'] = '2'
        with self.assertRaises(ValueError):
            validate_pairs(self.records)

    def test_no_reuse(self):
        omit = set()
        result = bundles(self.groups, omit, 'design', 1)
        self.assertEqual(len(result), 1)
        self.assertEqual(omit, self.groups.keys())
        with self.assertRaises(ValueError):
            bundles(self.groups, omit, 'design', 1)
