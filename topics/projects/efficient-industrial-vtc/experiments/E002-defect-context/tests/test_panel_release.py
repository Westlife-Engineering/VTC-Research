from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import panel_release as publish


def row():
    q = dict.fromkeys(publish.KEY + publish.SHAPE + publish.STRICT + publish.BINARY, '')
    q.update(k='72', divisor='8', selector='s0', phase='first', kind='location', area='all',
             visibility='visible', contrast_role='matched', comparison='defect-remove', subset='available',
             terms='[["ordinary",-1],["target",1]]', first_n='4', eligible='4', n='4', sensitivity_n='3',
             missing_initial='0', missing_replay='0', arms_strict_correct='[0.5,0.25]',
             wrong_to_right_strict='1', right_to_wrong_strict='2')
    for name in ('correct_strict', 's', 'alarm_tau', 'alarm_zero', 'correct_tolerant', 'margin'):
        q.update({name:'-0.25', name+'_lo':'-0.6', name+'_hi':'-0.1', name+'_macro':'-0.26'})
    return q


class PublicationTests(unittest.TestCase):
    def test_absent_question_side_requires_matching_replay_roster(self):
        questions = {(side, kind): 4 for side in ('normal', 'visible')
                     for kind in ('binary', 'type', 'location') if (side, kind) != ('visible', 'location')}
        source = dict(questions=20, pairs=4)
        counts = {(h, k, side, task): n for (side, task), n in questions.items()
                  for h in publish.ROSTER for k in ('192', '72')}
        publish.check_roster(source, questions, counts)
        with self.assertRaises(ValueError):
            publish.check_roster(dict(source, questions=24), questions, counts)
        counts.pop(('s0', '72', 'normal', 'location'))
        with self.assertRaises(ValueError):
            publish.check_roster(source, questions, counts)

    def test_two_arms(self):
        self.assertEqual(publish.contrast(dict(row(), arms_margin='[0.5,0.25]'))['direction'], 'supports')
        for broken in (dict(missing_initial='1'), dict(missing_replay='1'), dict(phase='stable'),
                       dict(arms_strict_correct='[0.5,1.0]'), dict(wrong_to_right_strict='2')):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                publish.contrast(row() | broken)

    def test_interaction_has_no_simple_transitions(self):
        q = row() | dict(contrast_role='interaction', comparison='factorial-near1', wrong_to_right_strict='',
                         right_to_wrong_strict='', arms_margin='[0,0,0,-0.25]',
                         terms='[["neither",1],["d",-1],["c",-1],["both",1]]',
                         arms_strict_correct='[0,0.5,0.5,0.75]')
        self.assertEqual(publish.contrast(q)['direction'], 'opposes')

    def test_alarm_boundary_and_population(self):
        self.assertEqual(publish.alarm_check('', ''), 'undetermined')
        self.assertEqual(publish.alarm_check('0', '0'), 'undetermined')
        self.assertEqual(publish.alarm_check('-0.02', '0.02'), 'within')
        self.assertEqual(publish.alarm_check('.0201', '.04'), 'above')
        self.assertEqual(publish.alarm_check('.02', '.04'), 'undetermined')
        q = row() | dict(visibility='normal', kind='binary', comparison='full-vs-original',
                         new_yes_tau='0', removed_yes_tau='1')
        self.assertEqual(publish.contrast(q)['alarm_check'], 'within')
        self.assertEqual(publish.contrast(dict(q, area='tiny'))['alarm_check'], '')
        with self.assertRaisesRegex(ValueError, 'alarm changes'):
            publish.contrast(dict(q, removed_yes_tau='0'))

    def test_joint_eligibility(self):
        arm = dict(both_correct=.5, type_only=.25, location_only=.25, both_wrong=0.)
        record = dict(eligible=4, missing_initial=0, missing_replay_n=0, selector='s0', visibility='visible',
                      comparison='defect-remove', contrast='target-vs-ordinary', scope=None,
                      terms=[('ordinary', -1), ('target', 1)], sensitivity_n=2, divisor=3)
        joint = dict(n=4, pieces=4, arms={'ordinary':arm, 'target':arm},
                     both_correct_effect={'mean':0., 'class_macro':0., 'ci95':None},
                     transitions={'wrong_to_right':1., 'right_to_wrong':1.})
        out = publish.joint_row(record, joint)
        self.assertEqual((out['k'], out['gained'], out['lost'], out['lo']), (192, 1, 1, None))
        with self.assertRaisesRegex(ValueError, 'partition'):
            publish.joint_row(record, dict(joint, arms={'ordinary':dict(arm, type_only=0), 'target':arm}))

    def test_missing_or_edited_shard(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            f = root/'qa-01.csv'
            f.write_text('a,b\n1,2\n')
            m = dict(rows={'qa':1}, files={f.name:dict(sha256=publish.sha(f), bytes=f.stat().st_size)})
            publish.check_files(root, m['files'])
            self.assertEqual(list(publish.rows(root, m, 'qa')), [{'a':'1','b':'2'}])
            f.write_text('a,b\n2,1\n')
            with self.assertRaises(ValueError):
                publish.check_files(root, m['files'])
            with self.assertRaises(ValueError):
                list(publish.rows(root, dict(m, files={}), 'qa'))
