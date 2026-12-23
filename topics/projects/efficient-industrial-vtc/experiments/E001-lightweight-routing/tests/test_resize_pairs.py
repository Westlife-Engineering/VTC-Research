import unittest
from types import SimpleNamespace as Box
from real_eval.paired import Reading
from resize_pairs import compare, report


class ResizePairTests(unittest.TestCase):
    def setUp(self):
        self.questions = {key:Box(category='a',piece=key,kind='binary',
                                  visibility='visible' if i%2 else 'normal',truth='Yes' if i%2 else 'No')
                          for i,key in enumerate(('a','b','c','d'))}
        yes = Reading({},None,'Yes','Yes','Yes')
        no = Reading({},None,'No','No','No')
        self.reference = dict(a=no,b=no,c=yes,d=yes)
        self.route = dict(a=yes,b=yes,c=yes,d=yes)

    def test_visible_and_normal_cancel(self):
        rows = {(r['task'],r['visibility'],r['rule']):r for r in
                compare(self.questions,self.reference,self.route,self.questions.keys())}
        r = rows['binary','all','common']
        self.assertEqual((r['wrong_to_right'],r['right_to_wrong'],r['net']), (1,1,0))
        self.assertEqual(rows['binary','normal','period']['net'], -1)
        self.assertEqual(rows['binary','visible','period']['net'], 1)
        self.assertEqual(rows['binary','all','generated']['candidate_invalid'], 4)

    def test_disallow_incomplete_coverage_or_unmatched_quality(self):
        with self.assertRaisesRegex(ValueError,'Unequal'):
            list(compare(self.questions,self.reference,self.route,set('abcdE')))
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            list(compare(self.questions,self.reference,self.route,set('abcd'), ({},{})))

    def test_unequal_transition_arithmetic(self):
        with self.assertRaisesRegex(ValueError,'transition'):
            report(('type','all','generated'),dict(wrong_to_right=1,right_to_wrong=0,after=1,before=1),0,0)
