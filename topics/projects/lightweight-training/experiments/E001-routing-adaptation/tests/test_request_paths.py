"""CPU tests for the scoped serial timing entry and the request path locks."""
import copy
import unittest
from unittest.mock import patch
from pathlib import Path
import torch

from lt.request_paths import decode_position
from lt.request_timing import identity, validate_traces
from lt.request_protocol import CATALOG, describe, read
from lt.serial_timing import ALLOWED, mask, choose
from lt.timing_panel import arm_order


class Protocol(unittest.TestCase):
    def test_budget_taps(self):
        catalog = read(Path(__file__).resolve().parents[1]/'configs'/CATALOG)
        for group in catalog['groups'].values():
            for name in group['arms']:
                self.assertEqual(describe(name,catalog,group['side'])['name'],name)
        for name in ['d5m.wide.8','none.full.64','a13mw.div.16','a13td.wide.16',
                     'a13tw.wide.64','a7m.wide.16.both','a7m.full.256.both']:
            with self.assertRaises(ValueError):
                describe(name,catalog,448)
        self.assertEqual(describe('d5m.div.16',catalog,448)['taps'],[])
        self.assertEqual(describe('d5m.wide.16',catalog,448)['taps'],[16])
        self.assertEqual(describe('d5m.r69-1s.16',catalog,448)['taps'],[8,16,24])

    def test_held_cards(self):
        self.assertEqual(mask(ALLOWED),'4')
        for cards in [(0,), (1,), (2,), (3,), (5,), (6,), (7,), (4,4), (), (4,5)]:
            with self.assertRaises(RuntimeError):
                mask(cards)
        with patch('lt.dispatch.owned_card',return_value=True):
            self.assertEqual(choose({4:{}},[4]),4)
            with self.assertRaises(RuntimeError):
                choose({},[1])
        with patch('lt.dispatch.owned_card',return_value=False):
            with self.assertRaises(RuntimeError):
                choose({4:{}},[4])

    def test_normal_in_selection_only(self):
        from lt.request_paths import select_slots
        from lt.routes import Routes
        catalog = read(Path(__file__).resolve().parents[1]/'configs'/CATALOG)
        g = torch.Generator().manual_seed(38)
        query,normal = [dict(z=torch.randn(576,8,generator=g),hw=(24,24),
                             h16=torch.randn(576,4,8,generator=g)) for _ in range(2)]
        single = describe('none.wide.192.solo',catalog,672)
        pair = describe('d5m.wide.192.resident',catalog,672)
        selected, = select_slots(None,single,query,normal,{},'product')
        support, matched = select_slots(None,pair,query,normal,{},'product')
        self.assertEqual(len(support['idx']),16)
        self.assertEqual(len(selected['idx']),192)
        self.assertTrue(torch.equal(matched['z'],selected['z']))
        self.assertTrue(torch.equal(selected['idx'],Routes(query,[normal]).route('wide',192)['idx']))
        full = describe('none.full.576.solo',catalog,672)
        straight, = select_slots(None,full,query,None,{},'product')
        self.assertTrue(torch.equal(query['z'],straight['z']))

    def test_dense_position(self):
        pos = torch.tensor([[1,22,25,92],[1,20,28,92],[1,15,35,92]])
        for n in (1,2,7):
            self.assertTrue(torch.equal(decode_position(pos,n),torch.full((3,1,1),92+n)))

    def test_controlled_reference(self):
        item = dict(group_id='g',view_id='v',support_view_ids=['normal'],field='vis',
                    questions={'vis':dict(question_id='q',answer='A',letters=['A','B'])})
        arms = [dict(name=mode,key='d5m',route='wide',k=16,kr=16,taps=[16])
                for mode in ('cold','resident','prefetch','upload')]
        c = dict(timing_arms=arms,repeats=1,side=448,max_ids=8,suite='pilot')
        rows = [dict(**identity(item),repeat=0,index=0,order=i,arm=a,kv_length=54,input_length=53,side=448,
                     generated=2,ids=[32,151645],taps=[16],kr=16,kq=16,positions='xy',pred='A',
                     layout=[{'idx':list(range(16))},{'idx':list(range(16)),'meta':{'name':'wide'}}],
                     text_ok=True,invalid=False,option_ids=[32,33],options=[1.,0.],text='A',stop='eos',packed_sha256='z')
                for i,a in enumerate(arm_order([a['name'] for a in arms],0,0))]
        self.assertEqual(validate_traces(c,[],[item],rows),rows)
        for key,value in [('packed_sha256','other'),('ids',[32,33]),('positions','other'),
                          ('kv_length',53),('taps',[]),('text_ok',False),('options',[0.,1.]),('pred','B'),('reference','wrong')]:
            changed=copy.deepcopy(rows)
            changed[-1][key]=value
            with self.assertRaises(ValueError):
                validate_traces(c,[],[item],changed)
        with self.assertRaises(ValueError):
            validate_traces(c,[],[item],rows+rows[:1])


if __name__=='__main__':
    unittest.main()
