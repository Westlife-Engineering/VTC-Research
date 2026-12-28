"""CPU fixture tests for image counterfactuals, menu changes and frozen FPR thresholds."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import unittest

from lt.data_build import NONE, questions, render
from lt.data_controls import calibration_table, control, matched, thresholds, vis_margin


def example(i, state, role='design'):
    row = dict(view_id=f'view{i}', group_id=f'group{i}', visibility=state, category='cat', camera='C1',
               support_role='bank', supports=['uri1'], support_view_ids=['ref1'], support_group_ids=['s1'],
               support_sha256s=['hash'], image_sha256=f'd{i}', questions={}, role='design',
               mask_pixels=10 if state == 'visible' else 0, code='AK' if state == 'visible' else NONE,
               loc='upper-left' if state == 'visible' else NONE)
    render(row, 'vis', dict(Yes='Yes', No='No'), ['No', 'Yes'], 'Yes' if state == 'visible' else 'No')
    row['role'] = role
    return row


def scores(rows, values):
    arm = {}
    for r, v in zip(rows, values, strict=True):
        q = r['questions']['vis']
        logits = [v if q['option_ids'][k] == 'Yes' else 0 for k in q['letters']]
        arm[q['question_id']] = dict(adapter='A', route='R', group_id=r['group_id'], view_id=r['view_id'],
                                     question_id=q['question_id'], field='vis', target=q['target'], logits=logits,
                                     support_view_ids=r['support_view_ids'],
                                     prompt_sha256=sha256(q['prompt'].encode()).hexdigest())
    return rows, arm


class ControlsTest(unittest.TestCase):
    def test_matching(self):
        pos, neg, inv = example(1, 'visible'), example(2, 'normal'), example(3, 'invisible')
        questions(pos, neg, Counter())
        inv['questions'] = deepcopy(neg['questions'])
        panel = dict(matched('dev1', [inv, pos, neg]))
        self.assertEqual(set(panel), {'dev1_pair', 'dev1_pair_rev'})
        for rows in panel.values():
            self.assertEqual({r['group_id'] for r in rows}, {'group1', 'group2'})
            for field, a in rows[0]['questions'].items():
                b = rows[1]['questions'][field]
                self.assertEqual(a['prompt'], b['prompt'])
                self.assertNotEqual(a['answer'], b['answer'])
        neg['camera'] = 'C3'
        self.assertEqual(dict(matched('dev1', [pos, neg]))['dev1_pair'], [])

    def test_truth_required(self):
        pos, neg = example(4, 'visible'), example(5, 'normal')
        questions(pos, neg, Counter())
        neg['questions']['binding']['semantic_answer'] = 'absent'
        with self.assertRaises(ValueError):
            list(matched('dev1', [pos, neg]))

    def test_reversal(self):
        pos, neg = example(1, 'visible'), example(2, 'invisible')
        questions(pos, neg, Counter())
        for source in (pos, neg):
            rev = control(source, 'dev1_rev')
            for field, q in source['questions'].items():
                after = rev['questions'][field]
                self.assertEqual(q['semantic_answer'], after['semantic_answer'])
                self.assertNotEqual(q['answer'], after['answer'])
                self.assertEqual(set(q['options'].values()), set(after['options'].values()))
        with self.assertRaises(ValueError):
            vis_margin(pos['questions']['vis'], [0, float('nan')])

    def test_ties(self):
        self.assertEqual(thresholds(range(1, 481)), {'5%': 456, '10%': 432})
        self.assertEqual(thresholds([1] * 240), {'5%': 1, '10%': 1})
        for bad in ([], [0, float('inf')]):
            with self.assertRaises(ValueError):
                thresholds(bad)

    @staticmethod
    def fixtures():
        cal = [control(example(i, 'normal', 'calibration'), 'cal') for i in range(240)]
        dev = [example(240+i, state) for i, state in enumerate(('visible', 'normal', 'invisible'))]
        return (scores(cal, range(1, 241)), scores([control(r, 'cal_rev') for r in cal], [0]*240),
                scores(dev, [230, 228, 215]), scores([control(r, 'dev1_rev') for r in dev], [1, 0, 1]))

    def test_score(self):
        table = calibration_table(*self.fixtures())
        self.assertEqual(len(table), 6)
        by = {(r['mode'], r['target']): r for r in table}
        self.assertEqual(by['original', '5%']['threshold'], 228)
        self.assertEqual(by['mean', '5%']['threshold'], 114)
        self.assertEqual(by['reverse', '5%']['cal_fpr'], 0)
        self.assertEqual(by['mean', '5%']['cal_fpr'], .05)
        self.assertEqual(by['original', '10%']['cal_fpr'], .10)
        self.assertEqual(by['mean', '5%']['tiny_recall'], 1)
        self.assertEqual(by['mean', '5%']['normal_fpr'], 0)
        self.assertEqual(by['reverse', '5%']['invisible_fpr'], 1)

    def test_alignment_guards(self):
        cal, rev, dev, other = self.fixtures()
        with self.assertRaises(ValueError):
            calibration_table(cal, rev, dev, dev)
        other[1][next(iter(other[1]))]['route'] = 'different'
        with self.assertRaises(ValueError):
            calibration_table(cal, rev, dev, other)
        with self.assertRaises(ValueError):
            calibration_table(cal, rev, cal, rev)
