import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from lt.score import bootstrap, interval
import formal_stats as stats
from quality import Panel, interactions
from repeated_interactions import METRICS, write_table
from test_formal_stats import adaptive_predictions, make_row


ARMS = ('A', 'B', 'C', 'D')
GROUPS = {'cross': ARMS}
VISIBLE = ('v0', 'v1', 'v2', 'v3', 'v4')
PRODUCTS = ['p0', 'p0', 'p0', 'p1', 'p1']
ORIGINAL = [2, -2, 1, -1, 0]
REPEAT = [1, -1, -2, 2, 2]
THIRD = [-1, -2, 2, 1, 1]
MARKS = {-2: (0, 1, 1, 0), -1: (0, 1, 0, 0), 0: (0, 1, 0, 1),
         1: (0, 0, 0, 1), 2: (1, 0, 0, 1)}


def panel(deltas, *, split='dev1', reverse=False, seed=42):
    rows = [make_row(gid, 'visible', category=product)
            for gid, product in zip(VISIBLE, PRODUCTS, strict=True)]
    rows += [make_row('n0', 'normal', category='p0'),
             make_row('n1', 'normal', category='p1'),
             make_row('i', 'invisible', category='p0')]
    if reverse:
        rows.reverse()
    preds = {}
    for i, name in enumerate(ARMS):
        correct = {gid for gid, delta in zip(VISIBLE, deltas, strict=True) if MARKS[delta][i]}
        margins = {'n0': 3, 'n1': 1} if name == 'D' else {}
        if name == 'C':
            margins['i'] = 2
        preds[name] = adaptive_predictions(name, rows, margins, correct=correct)
    return Panel(split, seed, False, rows, specs={name: {'k': 16} for name in ARMS}, pred=preds)


def table(panels, by, draws=2000):
    with TemporaryDirectory() as root:
        write_table(panels, GROUPS, by, Path(root), draws)
        with (Path(root) / 'repeated-interactions.csv').open(newline='') as f:
            return {row['metric']: row for row in csv.DictReader(f)}


class RepeatedInteractionsTest(unittest.TestCase):
    def test_repeat_matches_quality_with_one_workpiece_denominator(self):
        original, repeated = panel(ORIGINAL), panel(REPEAT, reverse=True, seed=2027)
        items = table((original, repeated), 'support')
        self.assertEqual(set(items), set(METRICS))
        for label, condition in (('original', original), ('repeat', repeated)):
            cuts = condition.result(draws=0)['thresholds']
            expected = interactions(condition, GROUPS, cuts)['cross']['metrics']
            for key in METRICS:
                row = items[key]
                self.assertEqual(int(row['n']), expected[key]['n'])
                for effect in ('first', 'second', 'interaction'):
                    self.assertEqual(int(row[f'{effect}_net_{label}']), expected[key][effect])
                for bound in ('lo', 'hi'):
                    want = expected[key]['ci95'][bound]
                    actual = row[f'interaction_ci95_{bound}_{label}']
                    self.assertEqual(float(actual) if actual else None, want)

        joint = items['visible_joint']
        self.assertEqual([int(joint[key]) for key in
                          ('n', 'products', 'positive_all', 'negative_all', 'reversed_sign')], [5, 2, 1, 1, 2])
        self.assertEqual(int(joint['repeat_minus_original_net']), 2)
        paired = (np.asarray(REPEAT) - ORIGINAL)[:, None]
        expected = interval(bootstrap(paired, PRODUCTS, 2000, 42)[:, 0])
        for bound in ('lo', 'hi'):
            self.assertEqual(float(joint[f'repeat_minus_original_ci95_{bound}']), expected[bound])
        a, b, c, d = np.asarray([MARKS[delta] for delta in ORIGINAL]).T
        for label, contrast in (('first', b - a), ('second', d - c)):
            expected = interval(bootstrap(contrast[:, None], PRODUCTS, 2000, 42)[:, 0])
            for bound in ('lo', 'hi'):
                self.assertEqual(float(joint[f'{label}_ci95_{bound}_original']), expected[bound])

        normal = items['normal_fpr']
        self.assertEqual((normal['n'], normal['products'], normal['interaction_net_original']), ('2', '2', '2'))
        invisible = items['invisible_fpr']
        self.assertEqual((invisible['n'], invisible['products'], invisible['interaction_net_original']),
                         ('1', '1', '-1'))
        self.assertEqual(invisible['interaction_ci95_lo_original'], '')

    def test_seed_average_resamples_workpieces_after_averaging(self):
        rows = table(tuple(panel(deltas) for deltas in (ORIGINAL, REPEAT, THIRD)), 'seeds')
        joint = rows['visible_joint']
        self.assertEqual([int(joint[f'interaction_net_{seed}']) for seed in (42, 43, 44)], [0, 2, 1])
        self.assertEqual([int(joint[k]) for k in ('n', 'products', 'positive_all', 'negative_all',
                                                 'reversed_sign', 'min_interaction_net',
                                                 'max_interaction_net')], [5, 2, 0, 1, 3, 0, 2])
        self.assertEqual(float(joint['mean_interaction_net']), 1)
        means = np.asarray([ORIGINAL, REPEAT, THIRD]).mean(axis=0)
        expected = interval(bootstrap(means[:, None], PRODUCTS, 2000, 42)[:, 0])
        for bound in ('lo', 'hi'):
            self.assertAlmostEqual(float(joint[f'mean_interaction_ci95_{bound}']), expected[bound])

    def test_locked_thresholds_are_read_per_arm_and_condition(self):
        original = panel([1] * len(VISIBLE), split='dev2')
        repeated = panel([1] * len(VISIBLE), split='dev2')
        for p, cut in ((original, 1), (repeated, 2)):
            p.thresholds = {name: dict(value=cut if name == 'D' else 5, operator='>', target_fpr=.1)
                            for name in ARMS}
        with patch.object(stats, '_threshold', side_effect=AssertionError('locked threshold was refit')):
            rows = table((original, repeated), 'batch', draws=0)
            joint = rows['visible_joint']
            self.assertEqual((joint['interaction_net_original'], joint['interaction_net_repeat']), ('5', '5'))
            recall = rows['threshold_visible_recall']
            self.assertEqual((recall['interaction_net_original'], recall['interaction_net_repeat'],
                              recall['repeat_minus_original_net']), ('5', '0', '-5'))
            self.assertEqual(recall['repeat_minus_original_ci95_lo'], '')
            del repeated.thresholds['D']
            with patch.object(stats, '_observations', side_effect=AssertionError('scored incomplete locks')):
                with self.assertRaisesRegex(ValueError, 'missing locked dev1 threshold'):
                    table((original, repeated), 'batch', draws=0)
