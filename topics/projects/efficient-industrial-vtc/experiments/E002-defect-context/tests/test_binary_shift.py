from copy import deepcopy
import json
import unittest

import numpy as np

import binary_shift as binary


def item(index, side, scores):
    name = f'view-{index}-{side}'
    pair = dict(pair_id=str(index), category='one', camera='front')
    for role in binary.SIDES:
        pair[role + '_view_id'] = f'view-{index}-{role}'
        pair[role + '_group_id'] = f'piece-{index}-{role}'
    paths = {arm: f'{arm[0]}-{arm[1]}' for arm in binary.ARMS[1:]}
    cases = dict(visibility=side, category='one', view='front', piece=pair[side + '_group_id'])
    plan = dict(view_id=name, pair_id=str(index), case=cases, pair=pair,
                starts=[dict(selector=arm[0], divisor=576//arm[1], path_id=path) for arm, path in paths.items()])
    source = {arm: dict(k=arm[1], option_ids=[9454, 2753], yes=scores.get(arm, scores[binary.ANCHOR])-3,
                       no=-3, s=scores.get(arm, scores[binary.ANCHOR])) for arm in binary.ARMS}
    answers = {'full': source[binary.ANCHOR], **{path: source[arm] for arm, path in paths.items()}}
    question = dict(kind='binary', labels=['Yes', 'No'], truth='Yes' if side == 'visible' else 'No', answers=answers)
    return dict(plan=plan, category='one', questions=[question])


class BinaryShiftTest(unittest.TestCase):
    def setUp(self):
        full, short = binary.ANCHOR, ('uniform', 192)
        self.items = [item(0, 'visible', {full: 1}), item(1, 'visible', {full: -1, short: 1}),
                      item(0, 'normal', {full: -1}), item(1, 'normal', {full: -1, short: 0})]
        self.scores, self.strata = binary.paired_scores(reversed(self.items), 2)

    def test_rankings_and_exact_threshold(self):
        full, short, *_ = binary.summarize(self.scores, self.strata, 0, 200, 42)
        self.assertEqual((full['auroc'], full['ap']), (.75, .75))
        self.assertEqual((short['auroc'], short['ap'], short['delta_auroc']), (1, 1, .25))
        self.assertEqual((short['delta_auroc_lo'], short['delta_auroc_hi']), (0, .5))
        self.assertEqual((short['normal_delta_mean'], short['normal_delta_median']), (.5, .5))
        self.assertEqual((short['visible_delta_mean'], short['visible_delta_median']), (1, 1))
        self.assertEqual((short['normal_alarms'], short['normal_threshold_ties'], short['visible_new_alarms']), (0, 1, 1))
        self.assertEqual(list(binary.cumulative(self.scores[('uniform', 192)][:, 1], [-2, -1, 0])), [0, .5, 1])
        singleton = binary.summarize(self.scores, ['a', 'b'], 0, 20, 42)[1]
        self.assertIsNone(singleton['delta_auroc_lo'])

    def test_rejects_incomplete_or_mismatched_view_pairs(self):
        with self.assertRaisesRegex(ValueError, 'incomplete physical pairs'):
            binary.paired_scores(self.items[:-1], 2)
        with self.assertRaisesRegex(ValueError, 'Repeated view'):
            binary.paired_scores([*self.items, self.items[0]], 2)
        wrong = deepcopy(self.items)
        wrong[0]['questions'][0]['truth'] = 'No'
        with self.assertRaisesRegex(ValueError, 'frozen side'):
            binary.paired_scores(wrong, 2)
        wrong = deepcopy(self.items)
        wrong[0]['questions'][0]['answers']['full']['s'] = 0
        with self.assertRaisesRegex(ValueError, 'unrounded difference'):
            binary.paired_scores(wrong, 2)

    def baseline(self):
        result = []
        for selector, k in binary.ARMS[1:]:
            for column, side in enumerate(binary.SIDES):
                full = self.scores[binary.ANCHOR][:, column]
                short = self.scores[selector, k][:, column]
                a, b = full > 0, short > 0
                result.append(dict(selector=selector, k=str(k), visibility=side, comparison='full-vs-original',
                                   kind='binary', area='all', subset='available', phase='first',
                                   terms='[["full",-1],["original",1]]', n='2', eligible='2', first_n='2',
                                   missing_initial='0', missing_replay='0', arms_s=json.dumps([full.mean(), short.mean()]),
                                   s=str((short-full).mean()), arms_tau_alarm=json.dumps([a.mean(), b.mean()]),
                                   new_yes_tau=str((~a & b).sum()), removed_yes_tau=str((a & ~b).sum()),
                                   both_yes_tau=str((a & b).sum()), neither_yes_tau=str((~a & ~b).sum())))
        return result

    def test_audit_rejects_frozen_table_mismatch(self):
        rows = self.baseline()
        binary.audit_baseline(self.scores, rows, 2, 0)
        for key, value in [('n', '1'), ('arms_s', '[0,0]'), ('arms_tau_alarm', '[1,1]'), ('new_yes_tau', '2'),
                           ('terms', '[["original",-1],["full",1]]')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                binary.audit_baseline(self.scores, [{**rows[0], key: value}, *rows[1:]], 2, 0)
        with self.assertRaisesRegex(ValueError, 'Incomplete frozen'):
            binary.audit_baseline(self.scores, rows[1:], 2, 0)

    def test_expected_array_rejects_nonfinite_score(self):
        wrong = deepcopy(self.items)
        wrong[0]['questions'][0]['answers']['full']['yes'] = np.inf
        with self.assertRaisesRegex(ValueError, 'unrounded difference'):
            binary.paired_scores(wrong, 2)
