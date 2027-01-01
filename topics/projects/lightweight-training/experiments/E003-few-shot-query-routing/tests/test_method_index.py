"""The displayed deployment must distinguish the query router, LM reference and training source."""
from copy import deepcopy
import unittest

import method_index as methods


class MethodIndexTest(unittest.TestCase):
    def setUp(self):
        self.items = [
            dict(name='k16.ct_b_on_a',k=16,mode='wide',which='A', model=dict(weights='b-trained')),
            dict(name='k16.wide_b',k=16,mode='wide',which='B', model=dict(weights='full')),
            dict(name='k16.transfer',k=16,mode='r2',which='AB',controls=dict(output_mode='centered'),
                 model=dict(weights='donor',adapter_from='recipient',head='p5',input_mode='peak')),
            dict(name='k16.early',k=16,mode='wide',which='AB',
                 model=dict(weights='early',details=dict(weights='late'))),
            dict(name='k16.mask',k=16,mode='r3_r2',which='AB',model=dict(weights='full'),router_head='r2'),
            dict(name='k16.raw',k=16,mode='wide',which='AB',model=dict(native=True))]

    @staticmethod
    def resolve(key, *, router=False):
        return ('r3-' if router else '') + key

    def test_separate_sources(self):
        r = methods.recipes(self.items, self.resolve)
        self.assertEqual((r[0]['adapter'],r[0]['which']),('b-trained','A'))
        self.assertEqual((r[1]['adapter'],r[1]['which']),('full','B'))
        self.assertEqual((r[2]['adapter'],r[2]['head_source'],r[2]['output_mode']),
                         ('recipient','donor','centered'))
        self.assertEqual((r[3]['adapter'],r[3]['detail_override']),('early','late'))
        self.assertEqual((r[4]['router_source'],r[4]['adapter']),('r3-r2','full'))
        self.assertEqual(r[5]['adapter'],'T0')
        self.assertEqual(len(methods.encode(r).splitlines()),len(self.items)+1)

    def test_reject_hidden_intervention_or_duplicate(self):
        bad = deepcopy(self.items)
        bad[1]['controls']={'unexpected':1}
        with self.assertRaisesRegex(ValueError,'intervention'):
            methods.recipes(bad,self.resolve)
        with self.assertRaisesRegex(ValueError,'duplicate'):
            methods.recipes(self.items+[self.items[0]],self.resolve)
