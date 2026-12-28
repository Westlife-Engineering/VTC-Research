import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from lt.host import slot_info
from lt.learn import inputs, question_record
from lt.reference_format import KINDS
from lt.routes import Routes


def sample():
    return dict(hw=(16,16), z=torch.randn(256,44).bfloat16(), h16=torch.randn(256,4,20).bfloat16())


class FormatTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.p=Routes(sample(),[sample()])
        self.c=dict(ref_k=[16],slots=[0],feature='map',action='eval',adapter='e1_map')

    def test_invariance(self):
        for route in ('wide','global'):
            normal=inputs(self.p,route,64,self.c)
            single={}
            for kind in KINDS:
                a=inputs(self.p,f'format_{route}_{kind}_1',64,self.c)
                b=inputs(self.p,f'format_{route}_{kind}_2',64,self.c)
                self.assertEqual(slot_info(normal)[1],slot_info(a)[-1])
                self.assertEqual(slot_info(normal)[1],slot_info(b)[-1])
                self.assertEqual(len(a),2)
                self.assertEqual(len(b),3)
                for v in ('idx','z'):
                    self.assertTrue(torch.equal(torch.cat([r[v] for r in b[:-1]]),a[0][v]))
                self.assertEqual(b[0]['sources']+b[1]['sources'],a[0]['sources'])
                single[kind]=a[0]
            for v in ('idx','z'):
                self.assertTrue(torch.equal(normal[0][v],single['fine'][v]))
            self.assertTrue(torch.equal(single['coarse']['z'][[0,1,2,3,8,9,10,11]],single['repeat']['z'][:8]))
            self.assertTrue(torch.equal(single['coarse']['idx'],single['tile']['idx']))
            self.assertTrue(torch.equal(single['tile']['z'],single['repeat']['z']))
            self.assertFalse(torch.equal(single['tile']['idx'],single['repeat']['idx']))
            pair=Routes(self.p.q,list(self.p.refs)*2)
            orig=inputs(pair,route,64,dict(self.c,slots=[0,0],ref_k=[8,8]))
            dup=inputs(self.p,f'format_{route}_repeat_2',64,self.c)
            for u,v in zip(orig,dup,strict=True):
                self.assertTrue(torch.equal(u['idx'],v['idx']) and torch.equal(u['z'],v['z']))
            self.assertTrue(torch.equal(orig[-1]['extra'],dup[-1]['extra']))

    def test_cost_by_unique_support(self):
        name='format_wide_coarse_2'
        a=inputs(self.p,name,64,self.c)
        host=SimpleNamespace(text=SimpleNamespace(tok=SimpleNamespace(decode=lambda _: 'X')))
        row=dict(group_id='g', object_id='g', view_id='q', support_view_ids=['a','b'])
        q=dict(question_id='k', target=0, option_ids={'A':'No'},letters=['A'],prompt='x')
        r=question_record(host,Path('r'),self.c,row,'vis',q,name,a,9,[0],200,1)
        self.assertEqual((r['support_view_ids'],r['slot_kr'],r['kr'],r['kq']),(['a'],[8,8],[16],64))

    def test_forbidden(self):
        for c in (dict(action='train'),dict(slots=[0,0]),dict(ref_k=[8,8])):
            with self.assertRaises(ValueError):
                inputs(self.p,'format_wide_coarse_2',64,dict(self.c,**c))
        with self.assertRaises(ValueError):
            inputs(self.p,'format_wide_fine_3',64,self.c)
