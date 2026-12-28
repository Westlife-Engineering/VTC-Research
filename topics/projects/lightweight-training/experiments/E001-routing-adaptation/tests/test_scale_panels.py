"""Synthetic DScale2 checks. No training or evaluation data required."""
from copy import deepcopy
from unittest.mock import patch
import unittest

from lt import scale_panels as sp


class PanelsTest(unittest.TestCase):
    @staticmethod
    def example():
        base = dict(camera='C1',category='a',code='HS',loc='upper-left',visibility='visible',
                    support_group_ids=['s'],support_view_ids=['s1'],
                    questions={f:dict(question_id=f,semantic_answer='x',answer='A',prompt='q',
                                      target=0,letters=['A','B'],option_ids={'A':'x','B':'y'})
                               for f in sp.FIELDS})
        prefix = [dict(base,group_id=i,visibility=s)
                  for i,s in enumerate(('normal','visible','invisible','visible')*6)]
        new = [dict(r,group_id=100+i) for i,r in enumerate(prefix)]
        cam = [dict(r,camera='C2',support_view_ids=['s2']) for r in prefix]
        return prefix,dict(zip(sp.NAMES,[new,deepcopy(prefix),cam]))

    @patch.object(sp,'N',24)
    def test_protections(self):
        prefix,arms = self.example()
        unused = set(range(100,124))
        sp.validate_alignment(arms,prefix,unused)
        for n,field,value in [(0,'group_id',222),(1,'camera','C3'),(2,'visibility','visible'),
                              (2,'camera','C1'),(2,'code','AK'),(2,'support_group_ids',['t']),
                              (0,'category','b')]:
            altered = deepcopy(arms)
            altered[sp.NAMES[n]][0][field] = value
            with self.assertRaises(ValueError):
                sp.validate_alignment(altered,prefix,unused)

    @patch.object(sp,'N',24)
    def test_route(self):
        prefix,arms = self.example()
        for rows in arms.values():
            rows[0],rows[4] = rows[4],rows[0]
        with self.assertRaisesRegex(ValueError,'original row or route'):
            sp.validate_alignment(arms,prefix,set(range(100,124)))

    def test_choice(self):
        prefix,_ = self.example()
        r = prefix[0]
        fresh = {'questions':{'loc':dict(question_id='fresh',semantic_answer='y')}}
        sp.replay_menu(r,fresh,'loc')
        q = fresh['questions']['loc']
        self.assertEqual((q['question_id'],q['answer'],q['target'],q['prompt']),('fresh','B',1,'q'))
        self.assertEqual(r['questions']['loc']['answer'],'A')

    def test_sibling(self):
        p,_ = self.example()
        r = p[1]
        pairs = [(dict(r,camera='C2'),('HS','lower-right')),
                 (dict(r,camera='C2'),('AK','upper-left')),
                 (dict(r,camera='C2',visibility='normal'),('HS','upper-left')),
                 (r,('HS','upper-left'))]
        self.assertEqual(sp.candidates([r],{1:pairs}),{0:pairs[:1]})

    def test_camera(self):
        options = {i:[(dict(camera=c,view_id=f'{i}-{c}'),None) for c in ('C1','C2')]
                   for i in range(10)}
        chosen = sp.camera_assignment({'a':options})
        self.assertEqual(sum(r['camera']=='C1' for r,_ in chosen.values()),5)

    @patch.object(sp,'N',24)
    def test_pair_flow(self):
        p,arms = self.example()
        new = {r['group_id']:(r,(r['code'],r['loc'])) for r in arms[sp.NAMES[0]]}
        pairs = [x for state in sp.BLOCK for x in sp.couple(p,range(24),new,state)]
        self.assertEqual(len(set(i for i,gid in pairs)),24)
        self.assertEqual(len(set(gid for i,gid in pairs)),24)
        self.assertTrue(all(p[i]['visibility']==new[gid][0]['visibility'] for i,gid in pairs))

    def test_negative_truth(self):
        p,arms = self.example()
        n,r,_ = arms.values()
        n = deepcopy(n)
        n[0]['questions']['loc']['semantic_answer'] = 'y'
        with patch.object(sp,'N',24), self.assertRaisesRegex(ValueError,'semantic remapping'):
            sp.validate_alignment(dict(zip(sp.NAMES,[n,r,arms[sp.NAMES[2]]])),p,set(range(100,124)))
