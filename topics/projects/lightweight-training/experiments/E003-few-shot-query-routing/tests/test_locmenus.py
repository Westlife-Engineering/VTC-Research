from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import permutations
import json
import unittest

from lt import data_build, score_io

import locmenus


def make_row(index, truth, target, variant):
    row = dict(group_id=f'group-{index}', view_id=f'view-{index}', role='train', loc=truth,
               visibility='normal' if truth == score_io.NONE else 'visible', image=f'image-{index}',
               refs=[('ref', 'ref-view', 'ref-hash')],
               questions=dict(vis={'detail': index}, type={'detail': index}, binding={'detail': index}))
    choices = score_io.NAMES['loc']
    orders = list(permutations(sorted(choices.keys() - {truth})))
    order = list(orders[variant])
    order.insert(target, truth)
    data_build.render(row, 'loc', choices, order, truth)
    row['questions']['loc']['fixture_metadata'] = index
    return row


def menu(question):
    return tuple(question['option_ids'][letter] for letter in question['letters'])


def json_sha(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return sha256(encoded).hexdigest()


class LocalizationMenuTests(unittest.TestCase):
    def setUp(self):
        specifications = [(truth, spot, variant) for truth in (score_io.NONE, 'upper-left')
                          for spot in (0, 2) for variant in (0, 0, 1, 1, 2)]
        self.rows = [make_row(i, *spec) for i, spec in enumerate(specifications)]

    def test_reassigns_only_the_loc_menu_and_preserves_joint_distribution(self):
        original = deepcopy(self.rows)
        for mode in locmenus.MODES:
            with self.subTest(mode=mode):
                result, evidence = locmenus.transform(self.rows, mode)
                self.assertEqual(self.rows, original)
                self.assertEqual((result, evidence), locmenus.transform(self.rows, mode))
                self.assertEqual(evidence, json.loads(json.dumps(evidence, allow_nan=False)))
                self.assertEqual(evidence['count'], len(self.rows))
                self.assertEqual(evidence['menu_changes'], len(self.rows))
                self.assertEqual(evidence['letter_changes'], len(self.rows) if mode == 'cross_letter' else 0)
                self.assertEqual(evidence['input_sha256'], json_sha(self.rows))
                self.assertEqual(evidence['output_sha256'], json_sha(result))
                self.assertEqual(evidence['mapping_sha256'], json_sha(evidence['rows']))
                self.assertEqual(sorted(r['donor_index'] for r in evidence['rows']), list(range(len(self.rows))))
                for before, after, entry in zip(self.rows, result, evidence['rows'], strict=True):
                    old, new = before['questions']['loc'], after['questions']['loc']
                    self.assertEqual({k: v for k, v in before.items() if k != 'questions'},
                                     {k: v for k, v in after.items() if k != 'questions'})
                    self.assertEqual({k: v for k, v in before['questions'].items() if k != 'loc'},
                                     {k: v for k, v in after['questions'].items() if k != 'loc'})
                    for key in ('question_id', 'semantic_answer', 'fixture_metadata'):
                        self.assertEqual(old[key], new[key])
                    self.assertNotEqual(menu(old), menu(new))
                    self.assertNotEqual(old['prompt'], new['prompt'])
                    self.assertEqual(old['answer'] != new['answer'], mode == 'cross_letter')
                    score_io.validate_question(after, 'loc', new)
                    donor = self.rows[entry['donor_index']]
                    donor_question = donor['questions']['loc']
                    self.assertNotEqual(donor['group_id'], before['group_id'])
                    self.assertEqual(entry['donor_group_id'], donor['group_id'])
                    self.assertEqual(entry['donor_question_id'], donor_question['question_id'])
                    self.assertEqual(entry['old_menu_sha256'], json_sha(menu(old)))
                    self.assertEqual(entry['new_menu_sha256'], json_sha(menu(new)))
                    self.assertEqual(entry['old_prompt_sha256'], sha256(old['prompt'].encode()).hexdigest())
                    self.assertEqual(entry['new_prompt_sha256'], sha256(new['prompt'].encode()).hexdigest())
                    self.assertEqual(menu(donor_question), menu(new))
                    self.assertEqual(donor_question['semantic_answer'], new['semantic_answer'])
                distributions = [Counter((row['loc'], menu(row['questions']['loc'])) for row in rows)
                                 for rows in (self.rows, result)]
                self.assertEqual(*distributions)
                _, reversed_evidence = locmenus.transform(self.rows[::-1], mode)
                for series in (evidence['rows'], reversed_evidence['rows']):
                    self.assertEqual(len(series), len(self.rows))
                self.assertEqual({r['group_id']: r['donor_group_id'] for r in evidence['rows']},
                                 {r['group_id']: r['donor_group_id'] for r in reversed_evidence['rows']})

    def test_odd_cross_letter_stratum(self):
        rows = [make_row(i, 'upper-left', spot, 0) for i, spot in enumerate((0, 0, 1, 1, 2))]
        _, evidence = locmenus.transform(rows, 'cross_letter')
        self.assertEqual(evidence['letter_changes'], len(rows))
        self.assertEqual(evidence['strata'], [dict(key=['upper-left'], count=5, shift=2, largest_key_count=2)])

    def test_rejects_infeasible_controls(self):
        with self.assertRaisesRegex(ValueError, 'infeasible.*fixed_letter'):
            locmenus.transform(self.rows[:2], 'fixed_letter')
        with self.assertRaisesRegex(ValueError, 'infeasible.*cross_letter'):
            locmenus.transform(self.rows[:6], 'cross_letter')
        with self.assertRaisesRegex(ValueError, 'infeasible.*fixed_letter'):
            locmenus.transform(self.rows[:1], 'fixed_letter')

    def test_rejects_mixed_roles_and_duplicate_identity(self):
        self.rows[0]['role'] = 'design'
        with self.assertRaisesRegex(ValueError, 'training-only'):
            locmenus.transform(self.rows, 'fixed_letter')
        self.rows[0]['role'] = 'train'
        self.rows[0]['group_id'] = self.rows[1]['group_id']
        with self.assertRaisesRegex(ValueError, 'unique group'):
            locmenus.transform(self.rows, 'fixed_letter')

    def test_rejects_original_question_drift(self):
        row = self.rows[0]
        question = row['questions']['loc']
        question['prompt'] = 'Unrelated stem\n' + question['prompt'].split('\n', 1)[1]
        score_io.validate_question(row, 'loc', question)
        with self.assertRaisesRegex(ValueError, 'differs from E001 rendering'):
            locmenus.transform(self.rows, 'fixed_letter')


if __name__ == '__main__':
    unittest.main()
