import unittest

import bridge_joint as joint


def fixture():
    panel, rows = {}, {}
    for group, visibility in [('visible-1','visible'),('normal-1','normal'),('invisible-1','invisible')]:
        panel[group] = dict(group_id=group,visibility=visibility,
            questions={name:dict(question_id=f'{group}-{name}',target=0,semantic_answer='Yes') for name in joint.b.SINGLES})
        for field, quest in panel[group]['questions'].items():
            yes = dict(first=1,semantic='Yes',logits=[1.0625,1.])
            no = dict(first=2,semantic='No',logits=[1.,1.125])
            unknown = dict(first=7,semantic=None,logits=[1.,1.125])
            row = dict(group_id=group,field=field,qid=quest['question_id'],option_token_ids=[1,2],
                       b1=yes,b3=yes,b4=yes)
            if group == 'visible-1' and field == 'loc':
                row['b3'] = no
            if group == 'visible-1' and field == 'type':
                row['b1'] = no
            if group == 'normal-1' and field == 'vis':
                row['b1'] = row['b4'] = no
            if group == 'invisible-1' and field == 'vis':
                row['b1'] = unknown
            rows[group,field] = row
    return panel, rows


class BridgeJointTests(unittest.TestCase):
    def test_three_matched_questions_only_and_alarm_direction(self):
        panel, rows = fixture()
        report, details = joint.aggregate(panel,{'wide':rows},{'wide':dict(k=16)})
        score = report[0]['scores']
        self.assertEqual(score['b4']['visible_joint'],{'count':1,'n':1})
        self.assertEqual(score['b1']['visible_joint'],{'count':0,'n':1})
        self.assertEqual(score['b3']['normal_false_alarm'],{'count':1,'n':1})
        self.assertEqual(score['b1']['invisible_false_alarm'],{'count':0,'n':1})
        b1b4, b3b4, b1b3 = report[0]['pairs']
        self.assertEqual(b1b4['workpieces']['visible_joint']['true_to_false'],1)
        self.assertEqual(b3b4['workpieces']['normal_false_alarm']['false_to_true'],1)
        self.assertEqual(b1b3['workpieces']['visible_joint']['false_to_true'],0)
        self.assertEqual(b1b4['questions']['candidate_to_candidate'],1)
        self.assertEqual(b1b4['questions']['invalid_in_either'],1)
        self.assertEqual(b1b4['questions']['candidate_gap_bands'][0],
                         dict(max_candidate_gap=.0625,near_questions=8,near_flips=2,far_questions=1,far_flips=0))
        self.assertTrue(any(d['kind']=='workpiece_transition' and len(d['question_ids'])==3 for d in details))

    def test_rejects_impossible_candidate_order_reversal(self):
        panel, rows = fixture()
        row = rows['visible-1','loc']
        row['b3'] = dict(first=2,semantic='No',logits=[1.125,1.])
        with self.assertRaisesRegex(ValueError,'candidate order cannot account'):
            joint.question_pair(row['b4'],row['b3'],row,panel['visible-1'],('b4','b3'))
