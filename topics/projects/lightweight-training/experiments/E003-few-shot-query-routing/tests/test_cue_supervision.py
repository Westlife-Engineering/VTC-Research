import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import confirmation
import cue_supervision as cs
import engine as e
import peak_direction


class CueSupervisionTest(unittest.TestCase):
    def test_loss_gradient_partition(self):
        ce=torch.tensor([.2,1.,.45],requires_grad=True)
        total=ce.mean()/8
        gradients=[]
        for rule,grad in [('loc',[0.,0.,1.]),('other',[1.,1.,0.])]:
            part=cs.partial_loss(ce,cs.mask(rule,'cpu'))
            self.assertTrue(torch.equal(total,part))
            gradients.append(torch.autograd.grad(part,ce)[0])
            self.assertTrue(torch.equal(gradients[-1],torch.tensor(grad)/24))
        self.assertTrue(torch.equal(sum(gradients),torch.autograd.grad(total,ce)[0]))
        with self.assertRaises(RuntimeError):
            cs.mask('all','cpu')
        with self.assertRaises(RuntimeError):
            cs.partial_loss(ce.detach(),cs.mask('loc','cpu'))

    def test_locked_branches(self):
        fits={'t1-s42':dict(path='a',final=dict(sha256='p'))}
        plan=cs.training(fits)
        self.assertEqual(len(plan['jobs']),2)
        self.assertEqual(plan['train']['gradient_fields']['other'],['type','vis'])
        for j in [*plan['jobs'],*peak_direction.training(fits,16,'t2')['jobs']]:
            for s in j['runs']:
                self.assertEqual(s['parent_sha256'],'p')
                fits[s['name']]=dict(spec=s,final=dict(step=96))
        controls=cs.evaluate(fits)
        self.assertEqual(len(controls),19)
        design=cs.design()
        names={'k16.wide_ab'}|{cs.key(r,s,a) for r in ('all','loc','other') for s in cs.SOURCES for a in cs.MODES}
        self.assertTrue({item['name'] for item in controls} < names)
        confirmation.comparisons(dict(arms=names,design=design))
        self.assertEqual(len(design['groups']),6)
        self.assertEqual(len(design['controls']),6)
        fits['t2-k16-grad_other_peak-s42']['spec']['cue_supervision']='loc'
        with self.assertRaisesRegex(RuntimeError,'endpoint'):
            cs.evaluate(fits)

    def test_gradient_trace_cannot_claim_unobserved_exclusion(self):
        s=dict(type='t2',k=16,mode='wide',which='AB',head='p5',input_mode='peak',cue_supervision='loc')
        fit=dict(cue_supervision=dict(rule='loc',fields=list(e.SINGLES),
                 gradient_mask=[False,False,True],question_weight=1/24))
        rows=[dict(router_scores='0'*64,hint_direction=i%4,ce_gradient=[0,0,1/24]) for i in range(768)]
        with TemporaryDirectory() as td, patch.object(e,'lines',return_value=rows):
            self.assertEqual(cs.inspect(s,fit,Path(td))['active'],768)
            rows[-1]['ce_gradient'][0]=1/24
            with self.assertRaisesRegex(RuntimeError,'gradients'):
                cs.inspect(s,fit,Path(td))
