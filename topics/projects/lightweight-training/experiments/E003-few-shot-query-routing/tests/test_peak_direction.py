import unittest
import torch

import design
import engine as e
from position_extra import P5, hint_ratios
import peak_direction as pd


class PeakTest(unittest.TestCase):
    def setUp(self):
        self.idx = torch.tensor([*range(15),255])
        self.score = torch.linspace(-1,0,256)
        self.score[self.idx]=1.
        self.score[255]=2.
        self.z = torch.randn(16,3584).bfloat16()
        self.raw = dict(z=self.z,idx=self.idx)

    def test_zero_path_and_gradient(self):
        base=e.Branch()
        for mode in P5.MODES:
            model=e.Branch(head='p5',input_mode=mode)
            self.assertEqual(e.weights(model.adapter),e.weights(base.adapter))
            slot,pre,hint=model.apply_slot(self.raw,123,scores=self.score)
            self.assertTrue(torch.equal(slot['z'],self.z) and torch.equal(pre,self.z))
            self.assertFalse(hint.count_nonzero())
            slot['z'].float().mean().backward()
            grad=model.head.vectors.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum()>0)
            self.assertEqual(int((grad.abs().sum(1)>0).sum()),1)

    def test_energy_and_ranking(self):
        net=P5()
        def choice(mode):
            return int(P5(mode).select(self.idx,self.score,42))
        self.assertEqual(choice('peak'),3)
        self.assertEqual(choice('count'),0)
        self.assertEqual(choice('constant'),0)
        self.assertIn(choice('shuffled'),(0,1))
        self.assertEqual(choice('shuffled'),choice('shuffled'))
        with torch.no_grad():
            net.vectors.normal_(0,.001)
        def intervene(mode):
            _,h=net(self.z,self.idx,self.score,output_mode=mode,return_hint=True)
            return h
        actual=intervene('normal')
        ratios=hint_ratios(self.z,actual)
        self.assertTrue((ratios>0).all() and (ratios<.1).all())
        for mode in ['random','opposite']:
            other=intervene(mode)
            self.assertFalse(torch.equal(actual,other))
            self.assertTrue(torch.allclose(hint_ratios(self.z,other),ratios,atol=1e-6))
        self.assertEqual(int(intervene('zero').count_nonzero()),0)
        self.assertTrue(torch.equal(intervene('random'),intervene('random')))
        with self.assertRaises(ValueError):
            net(self.z,self.idx,None)

    def test_common_plus_residual_preserves_unrounded_hint(self):
        net=P5()
        with torch.no_grad():
            net.vectors.normal_(0,.001)
        def hint(mode):
            return net(self.z,self.idx,self.score,output_mode=mode,return_hint=True)[1]
        with self.assertRaisesRegex(ValueError,'evaluation'):
            hint('common')
        net.eval()
        common=hint('common')
        residual=hint('centered')
        torch.testing.assert_close(common+residual,hint('normal'),atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(hint_ratios(self.z,residual),hint_ratios(self.z,hint('centered_opposite')))
        other=net(self.z,self.idx,-self.score,output_mode='common',return_hint=True)[1]
        self.assertTrue(torch.equal(common,other))
        self.assertFalse(torch.equal(residual,hint('centered_opposite')))
        from peak_components import geometry
        stats=geometry(net.vectors.detach())
        self.assertTrue(0<stats['fraction']<1)
        for name,v in [('common',common),('original',hint('normal')),('centered',residual)]:
            self.assertAlmostEqual(stats[name][3],hint_ratios(self.z,v).mean().item(),places=6)

    def test_counterfactual_directions(self):
        net=P5().eval()
        with torch.no_grad():
            net.vectors.normal_(0,.001)
        idx=torch.tensor([*range(14),128,136])
        scores=torch.zeros(256)
        scaled=net.vectors*.1/(net.vectors.square().mean(1,keepdim=True)+.003**2).sqrt()
        residual=scaled-scaled.mean(0)
        rms=self.z.float().square().mean(1,keepdim=True).sqrt()
        for p,cell in enumerate((0,8,128,136)):
            scores.zero_()[cell]=1.
            for mask,mode in enumerate(('centered','centered_lr','centered_ud','centered_opposite')):
                _,hint=net(self.z,idx,scores,output_mode=mode,return_hint=True)
                expected=residual[p^mask]*(residual[p].norm()/residual[p^mask].norm())
                torch.testing.assert_close(hint,expected[None,:]*rms,atol=1e-6,rtol=1e-5)
        for model in (P5(),P5('constant').eval()):
            with self.assertRaises(ValueError):
                model(self.z,idx,scores,output_mode='centered_ud')

    def test_spec(self):
        fits={'t1-s42':dict(path='a',final=dict(sha256='b'))}
        for kind in ('t2','t3'):
            plan=pd.training(fits,16,kind)
            for s in plan['jobs'][0]['runs']:
                self.assertEqual(s['parent'],'a')
                fits[s['name']]=dict(spec=s,final=dict(step=96))
        arms=pd.arms({k:v for k,v in fits.items() if k!='t1-s42'})
        self.assertEqual(len(arms),21)
        design_table=design.main_design([a['name'] for a in arms]+['k16.wide_ab','k16.r2_ab','k16.t3_wide_p0'])
        self.assertIn('k16.transfer_p5',design_table['groups'])
        self.assertIn(('k16.t3_wide_p5_count','k16.t3_wide_p5_peak'),design_table['pairs'])

    def test_centered_transfer_uses_all_four_signed_sides(self):
        a,b,c,d=names=['k16.'+s for s in ('wide_ab','t2_wide_p5_peak_centered',
                                          'r2_ab','t2_r2_p5_peak_centered')]
        plan=design.main_design(names)
        self.assertEqual(plan['groups']['k16.transfer_p5_centered'],names)
        self.assertTrue({(a,b),(a,c),(b,d),(c,d)}<=set(plan['pairs']))
        self.assertNotIn('k16.transfer_p5_centered',design.main_design(names[:3])['groups'])

    def test_matched_r2_direction_latency_pairs(self):
        import timing_results as tr
        plain='k16.r2_ab'
        peak='k16.t2_r2_p5_peak'
        centered=peak+'_centered'
        arms={n:dict(mode='r2',head=None if n.endswith('.r2_ab') else 'p5',k=16)
              for n in (plain,peak,centered,'k64.t2_r2_p5_peak')}
        arms['k64.t2_r2_p5_peak']['k']=64
        self.assertEqual(set(tr.comparisons(arms,())),{(plain,peak),(plain,centered),(peak,centered)})
