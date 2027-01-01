import copy
from pathlib import Path
import tempfile
import unittest

import torch

import engine as e
from full import parent
from matrix import initial, newfit, freeze_arms, quality_spec
from study import rotate_options


class ProtocolTest(unittest.TestCase):
    def test_question_permutation(self):
        rows = e.panel('pilot48')
        for r in rows:
            changed = copy.deepcopy(r)
            rotate_options(changed)
            for f in e.SINGLES:
                a,b=r['questions'][f],changed['questions'][f]
                self.assertEqual(a['question_id'],b['question_id'])
                self.assertEqual(a['semantic_answer'],b['semantic_answer'])
                self.assertNotEqual(a['answer'],b['answer'])
                e.score_io.validate_question(changed,f,b)

    def test_t1_and_controls(self):
        jobs = initial()['jobs']
        self.assertEqual(len(jobs),8)
        for j in range(3):
            f = jobs[j]['runs'][0]
            self.assertEqual([f['mode'],f['which'],f['k'],f['seed']], ['full','',256,42+j])
        self.assertEqual(jobs[-1]['action'],'r3')
        self.assertEqual({(j['runs'][0]['which'],j['runs'][0]['k']) for j in jobs[3:-1]},
                         {(which,k) for which in ('A','AB') for k in (16,64)})

    def test_adapter_seed_and_p2(self):
        base = e.Branch()
        other = e.Branch(head='p2')
        self.assertEqual(e.weights(base.adapter),e.weights(other.adapter))
        self.assertNotEqual(e.weights(base.adapter),e.weights(e.Branch(43).adapter))
        idx = torch.arange(16)
        raw = dict(z=torch.randn(16,3584).bfloat16(),idx=idx)
        slot,_,hint=other.apply_slot(raw,42)
        self.assertTrue(torch.equal(raw['z'],slot['z']))
        self.assertEqual(hint.count_nonzero(),0)

    def test_p4_disable_at_deployment_preserves_adapter(self):
        model=e.Branch(native=True,head='p4',input_mode='global')
        raw=dict(z=torch.randn(16,3584).bfloat16(),idx=torch.arange(16))
        with torch.no_grad():
            model.head.offset.copy_(torch.tensor([.2,-.4]))
        with self.assertRaisesRegex(RuntimeError,'training'):
            model.apply_slot(raw,42,controls=dict(output_mode='zero'))
        model.eval()
        on,_,_=model.apply_slot(raw,42)
        off,_,_=model.apply_slot(raw,42,controls=dict(output_mode='zero'))
        self.assertTrue(torch.equal(on['z'],off['z']))
        self.assertTrue(torch.equal(on['idx'],off['idx']))
        self.assertTrue(model.rotary_offsets(on,42).abs().min()>0)
        self.assertEqual(model.rotary_offsets(off,42).count_nonzero(),0)
        with self.assertRaises(RuntimeError):
            model.apply_slot(raw,42,controls=dict(output_mode='unknown'))

    def test_no_temporary_parent_or_unlocked_dev2(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'smoke-full'
            p.mkdir()
            e.write(p/'fit.json',{})
            with self.assertRaises(RuntimeError):
                parent({'parent':str(p)})
            with self.assertRaises(RuntimeError):
                quality_spec('reject','no lock',[{'name':'a','which':'A'}],1,split='dev2')
            with self.assertRaises(RuntimeError):
                freeze_arms([dict(name='a')],p/'fail.json','no calibration',thresholds={},sources=[])
