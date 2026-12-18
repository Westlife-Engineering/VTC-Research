"""CPU checks of the P17 curve design and publication contract."""

from collections import Counter
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import site_curves as sc


class SiteCurvesTest(unittest.TestCase):
    def test_complete_design_and_interaction_direction(self):
        design = sc.DESIGN
        self.assertEqual(Counter(spec.group for spec in design),
                         {'AP192': 56, 'placebo': 14, 'tail': 14, 'random': 14,
                          'insert': 28, 'remove_by_insert': 21})
        self.assertEqual([spec.arms[0][0] for spec in design[:56]], list(sc.ARMS))
        spec = next(spec for spec in design if spec.name == 'critical-placebo_signal-ap_6')
        self.assertEqual(spec.tags()['terms'],
                         'SITE_6_critical_signal - SITE_6_placebo_signal - SITE_6_critical_ap + SITE_6_placebo_ap')
        rows = dict(zip((a for a, _ in spec.arms),
                        ({'ap': x} for x in (.7, .6, .65, .62)), strict=True))
        self.assertAlmostEqual(spec.estimate(rows, 'ap'), .07)
        rows[spec.arms[1][0]]['ap'] = ''
        self.assertEqual(spec.estimate(rows, 'ap'), '')

    def test_intervals_and_family_radius(self):
        row = dict(delta='2.5', low='2.8', high='3.1', valid='2000', radius='3.1',
                   joint_low='-.6', joint_high='5.6', family='21')
        self.assertEqual(sc.check_interval(row, 2.5, 21, 'interaction'), (3.1, 2000))
        with self.assertRaisesRegex(ValueError, 'inconsistent interval'):
            sc.check_interval(dict(row, joint_low='-.601'), 2.5, 21, 'interaction')
        with self.assertRaisesRegex(ValueError, 'inconsistent interval'):
            sc.check_interval(dict(row, joint_valid='2001'), 2.5, 21, 'interaction')

    def test_alarm_directions_and_denominator(self):
        row = dict(arm='a', reference='b', micro_tp_plus='4', micro_tp_minus='1',
                   micro_tp_both='7', micro_tp_neither='2')
        left = dict(micro='14', micro_tp='11')
        right = dict(micro='14', micro_tp='8')
        sc.check_switch(row, left, right, 'micro_tp')
        with self.assertRaisesRegex(ValueError, 'inconsistent switch counts'):
            sc.check_switch(dict(row, micro_tp_plus='1', micro_tp_minus='4'), left, right, 'micro_tp')
        with self.assertRaisesRegex(ValueError, 'inconsistent switch counts'):
            sc.check_switch(dict(row, micro_tp_neither='3'), left, right, 'micro_tp')

    def test_empty_cohort_stays_blank_when_deriving_shifts(self):
        full = dict(raw_delta_mean='-0.2', normal_adjusted_delta_mean='0.6',
                    cutoff_adjusted_delta_mean='-0.2')
        empty = dict.fromkeys(full, '')
        observed, missing = sc.response_rows([full, empty])
        self.assertAlmostEqual(observed['normal_mean_shift'], -.8)
        self.assertEqual(observed['cutoff_shift'], 0)
        self.assertEqual(missing['normal_mean_shift'], '')
        self.assertEqual(missing['cutoff_shift'], '')

    def test_cohort_inventory_keeps_empty_rows_and_rejects_missing_arms(self):
        rows = [dict(category='ALL', risk=risk, truth='micro', arm=a, k=str(k),
                     remove=remove, add=add, images='0')
                for risk in sc.RISK for a, (k, remove, add) in sc.ARM_DOSE.items()]
        index = sc.cohort_rows('Synthetic', rows, ('micro',))
        self.assertEqual(len(index), 3 * 56)
        self.assertEqual(index['high', 'micro', 'SITE_96_random_signal']['images'], '0')
        with self.assertRaisesRegex(ValueError, 'incomplete mechanism inventory'):
            sc.cohort_rows('Synthetic', rows[:-1], ('micro',))

    def test_csv_and_byte_verification(self):
        records = [dict(k=0, note='AP192'), dict(k=1, note='a,b')]
        raw = sc.csv_bytes(records)
        self.assertEqual(list(csv.DictReader(io.StringIO(raw.decode()))),
                         [dict(k='0', note='AP192'), dict(k='1', note='a,b')])
        with TemporaryDirectory() as root:
            folder = Path(root) / 'curves'
            outputs = {'quality.csv': raw, 'quality.svg': b'<svg/>'}
            sc.publish(folder, outputs)
            sc.publish(folder, outputs, verify=True)
            with self.assertRaisesRegex(ValueError, 'bytes differ'):
                sc.publish(folder, dict(outputs, **{'quality.svg': b'wrong'}), verify=True)
            with self.assertRaisesRegex(ValueError, 'inventory differs'):
                sc.publish(folder, {'quality.csv': raw}, verify=True)
            self.assertEqual((folder / 'quality.svg').read_bytes(), b'<svg/>')


if __name__ == '__main__':
    unittest.main()
