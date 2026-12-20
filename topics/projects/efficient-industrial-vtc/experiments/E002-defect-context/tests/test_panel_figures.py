"""No GPU or live panel required for the plot alignment checks."""
import unittest

from panel_figures import ORDER, count, baseline


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.geometry = {key:dict(views='4', recall_macro='.25', intact='0.5') for key in ORDER}
        self.outcomes = {(*key, kind):dict(n='4', full='3', original='2') for key in ORDER
                         for kind in ('type', 'location', 'both', 'tau')}
        self.alarm = {(*key, side):dict(n='4', arms_tau_alarm='[0.75,0.5]')
                      for key in ORDER for side in ('visible', 'normal')}
        self.qa = {(*key, task):dict(n='4', arms_strict_correct='[0.75,0.5]') for key in ORDER
                   for task in ('type', 'location')}
        self.joint = {key:dict(n='4', both_correct='[0.75,0.5]') for key in ORDER}

    def data(self):
        return baseline({'pairs':4}, self.geometry, self.outcomes, self.alarm, self.qa, self.joint)

    def test_same_sample(self):
        data = self.data()
        self.assertEqual(len(data), 7)
        self.assertEqual(data[0][-1], (.75, '3/4'))
        self.assertEqual(data[1][-1], (.5, '2/4'))
        with self.assertRaises(ValueError):
            count('0.3', 4)

    def test_different_full_anchor_on_normal_side(self):
        self.alarm[(*ORDER[0], 'normal')]['arms_tau_alarm'] = '[0.5,0.5]'
        with self.assertRaisesRegex(ValueError, 'Different Full'):
            self.data()

    def test_independent_summary_disagrees(self):
        self.joint[ORDER[-1]]['both_correct'] = '[0.75,0.75]'
        with self.assertRaisesRegex(ValueError, 'readouts disagree'):
            self.data()

    def test_empty_task_requires_zero_independent_coverage(self):
        self.joint.clear()
        with self.assertRaisesRegex(ValueError, 'Missing baseline'):
            self.data()
        for key in ORDER:
            self.qa.pop((*key, 'location'))
            for task in ('both', 'location'):
                self.outcomes[(*key, task)] = dict(n='0', original='0', full='0')
        self.assertTrue(all(row[3:5] == [(None, '缺题')]*2 for row in self.data()))
