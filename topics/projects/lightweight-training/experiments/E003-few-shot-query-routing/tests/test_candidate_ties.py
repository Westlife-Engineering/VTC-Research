from copy import deepcopy
from math import nextafter
from unittest import TestCase

import numpy as np

from candidate_ties import analyze, answer_flags
from lt.score import bootstrap, interval
from quality import Panel
from test_formal_stats import adaptive_predictions, make_row, prediction


class CandidateTies(TestCase):
    def panel(self):
        rows = [make_row(f'v{j}', 'visible', f'p{j >= 2}') for j in range(6)]
        rows.append(make_row('n', 'normal'))
        panel = Panel('dev1', 42, False, rows)
        for arm in ('base', 'other'):
            panel.specs[arm] = dict(k=16)
            panel.pred[arm] = adaptive_predictions(arm, rows)
            panel.layout[arm] = {row['group_id']: dict(
                group_id=row['group_id'], view_id=row['view_id'], arm=arm, layout_id=row['group_id'] + arm)
                for row in rows}
        for arm, idx, field, logits, pred in (
            ('base', 0, 'loc', [1, 2, 0], 'B'),
            ('other', 0, 'loc', [2, 0, 2], 'A'),
            ('base', 1, 'type', [2, 2, 0], 'A'),
            ('other', 1, 'type', [2, 0, 1], 'ILLEGAL'),
            ('base', 2, 'loc', [2, 2, 0], 'A'),
            ('other', 3, 'loc', [2, 2, 0], 'A'),
            ('base', 4, 'loc', [2, 0, 1], 'ILLEGAL'),
            ('base', 5, 'loc', [2, 2, 0], 'B'),
        ):
            replacement = prediction(arm, rows[idx], field, logits, pred=pred)
            panel.pred[arm][replacement['question_id']] = replacement
        for arm, predictions in panel.pred.items():
            for pred in predictions.values():
                pred['layout_id'] = panel.layout[arm][pred['group_id']]['layout_id']
        return panel

    def test_strict_means_exact_and_keeps_no_defect(self):
        row = make_row('v', 'visible')
        loc = row['questions']['loc']
        for logits, first, expected in (
            ([2.0, 1.0, 2.0], 'A', (True, False, True)),
            ([nextafter(2.0, 3.0), 1.0, 2.0], 'A', (True, True, False)),
            ([2.0, 2.0, 1.0], 'B', (False, False, True)),
            ([2.0, 1.0, 0.0], 'ILLEGAL', (False, False, False)),
        ):
            with self.subTest(logits=logits, first=first):
                pred = prediction('a', row, 'loc', logits, pred=first)
                self.assertEqual(answer_flags(loc, pred), expected)

    def test_raw_and_strict_transitions_and_bootstrap(self):
        panel = self.panel()
        (pair, reverse), detail = analyze(panel, [('base', 'other'), ('other', 'base')])
        expected = {
            'first_joint': (3, 5, 3, 1, 2),
            'strict_joint': (1, 3, 3, 1, 2),
            'first_loc': (3, 6, 3, 0, 3),
            'strict_loc': (2, 4, 3, 1, 2),
        }
        for endpoint, values in expected.items():
            with self.subTest(endpoint=endpoint):
                keys = ('base', 'other', 'rescued', 'lost', 'net')
                self.assertEqual(tuple(pair[f'{endpoint}_{k}'] for k in keys), values)
                self.assertEqual(reverse[f'{endpoint}_net'], -values[-1])
        self.assertEqual(pair['n'], 6)
        self.assertEqual(pair['first_joint_rescued_target_tie'], 1)
        self.assertEqual(pair['first_joint_rescued_loc_tie'], 1)
        self.assertEqual(pair['first_joint_lost_target_tie'], 1)
        self.assertEqual(pair['first_joint_lost_loc_tie'], 0)
        self.assertEqual(reverse['first_joint_lost_loc_tie'], 1)
        self.assertEqual(pair['first_loc_rescued_target_tie'], 1)
        self.assertEqual(pair['first_loc_lost_target_tie'], 0)
        self.assertEqual(detail['paired_ties'][0]['first_joint_rescued_loc_tie'], ['v0'])
        self.assertEqual(detail['paired_ties'][0]['first_joint_lost_target_tie'], ['v1'])
        self.assertEqual(detail['target_top_ties']['base']['loc']['incorrect'], ['v5'])
        expected_ci = interval(bootstrap(np.array([0, 0, 1, -1, 1, 1])[:, None],
                                       np.array(['p0', 'p0', 'p1', 'p1', 'p1', 'p1']), 2000, 42)[:, 0])
        for endpoint in ('strict_joint', 'strict_loc'):
            self.assertEqual(pair[f'{endpoint}_ci_lo'], expected_ci['lo'])
            self.assertEqual(pair[f'{endpoint}_ci_hi'], expected_ci['hi'])

    def test_rejects_label_and_layout_mismatch(self):
        panel = self.panel()
        for field, value in (('target', 1), ('option_order', ['wrong', 'order', 'labels']),
                             ('first_id', 200)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bad = deepcopy(panel)
                bad.pred['base']['v0-loc'][field] = value
                analyze(bad, [('base', 'other')])
        bad = deepcopy(panel)
        bad.pred['base']['v0-loc']['layout_id'] = 'v1base'
        with self.assertRaisesRegex(RuntimeError, 'prediction layout differs'):
            analyze(bad, [('base', 'other')])
        bad = deepcopy(panel)
        bad.layout['base']['v0']['view_id'] = 'wrong-view'
        with self.assertRaisesRegex(RuntimeError, 'layout identity differs'):
            analyze(bad, [('base', 'other')])
