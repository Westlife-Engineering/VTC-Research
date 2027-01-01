from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch

import engine as e
import type_study as tx


class Study(unittest.TestCase):
    def test_control(self):
        fits={'t1-s42':dict(path='x',final=dict(sha256='y'))}
        for modes,count,uses in [(('specific_type','full_type'),2,False),(('pool_all','pool_positive','pool_random'),3,True)]:
            x=tx.spec(fits,modes)
            self.assertEqual(len(x['jobs'][0]['runs']),count)
            self.assertEqual(any('masks' in f for f in x['files']),uses)
            self.assertTrue(all(a['parent']=='x' and a['type_loss']==k for a,k in zip(x['jobs'][0]['runs'],modes)))
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            tx.spec(fits,['full_type','pool_positive'])

    def test_auxiliary_checkpoint_isolation(self):
        model=e.Branch()
        aux=torch.nn.Linear(3584,8)
        opt,sched=e.optimizer(torch.nn.ModuleList([model,aux]),.0001)
        x=torch.randn(2,3584)
        aux(model.adapter(x)).square().mean().backward()
        opt.step()
        with TemporaryDirectory() as d:
            r=e.checkpoint(model,Path(d),1,opt,sched,classifier=aux)
            saved=torch.load(r['path'],map_location='cpu',weights_only=True)
            self.assertEqual(set(saved['model']),set(model.state_dict()))
            self.assertTrue(torch.equal(aux.weight,saved['type_readout']['weight']))
            self.assertEqual(e.weights(e.load(e.Branch(),r)),e.weights(model))
            self.assertEqual(len(saved['opt']['state']),len(list(model.parameters()))+2)
