"""Run with env.sh, CUDA_VISIBLE_DEVICES empty. All adapters and image features are synthetic."""
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
from torch import nn

from lt.data import load_rows
from lt.locks import ROOT, digest
from lt.multiview import (grouped_pairs, flat_views, pair_losses, pair_metrics, train_pairs,
                          _scales, _weights, _examples)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.name = 'toy'
        self.down = nn.Linear(3, 4)
        self.up = nn.Linear(4, 2)

    def forward(self, x):
        return self.up(torch.tanh(self.down(x)))


class Host:
    def __init__(self):
        self.model = nn.Linear(2, 2).requires_grad_(False)

    def images(self, view, slots, must_hit):
        v = bytes.fromhex(view['image_sha256'][:6])
        return torch.tensor(list(v), dtype=torch.float32) / 255

    def pack(self, x, q, model):
        return model(x), None, [0, 1]

    def logits(self, batch):
        return torch.stack([v[0] for v in batch])


def predictions(rows, reverse=False):
    preds = {}
    for v in flat_views(rows, reverse):
        q = v['questions']['vis']
        qid = q['question_id']
        preds[qid] = dict(adapter='toy', route='toy', question_id=qid, view_id=v['view_id'],
                          group_id=v['group_id'], support_view_ids=v['support_view_ids'][:1],
                          target=q['target'], field='vis', pred=q['answer'],
                          prompt_sha256=sha256(q['prompt'].encode()).hexdigest(),
                          logits=[1. - q['target'], float(q['target'])])
    return preds


class MultiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_initialized()
        p = ROOT / 'manifests'
        cls.train = grouped_pairs(load_rows(p/'pair_train.jsonl'))
        cls.dev = grouped_pairs(load_rows(p/'pair_dev.jsonl'))
        cls.change = next(r for r in cls.train if r['left']['visibility'] == 'visible')
        cls.stable = next(r for r in cls.train if r['relation'] == 'stable')

    def test_class_balance(self):
        for mode, expected in [('natural',[.25,.25,.50]),('binary',[.5,1/6,1/3]),('panel',[.5,.25,.25])]:
            losses=[]
            names=['visible','invisible','normal']
            # The probability of a correct answer is exp(-L) with a state-specific L.
            target=torch.tensor([1.,2.,3.],requires_grad=True)
            for pair in self.train[:8]:
                sides=[pair['left'],pair['right']]
                scores=[]
                for side in sides:
                    logr=-target[names.index(side['visibility'])]
                    vals=torch.stack([logr,torch.log1p(-logr.exp())])
                    scores.append(vals.flip(0) if side['questions']['vis']['target'] else vals)
                losses.append(pair_losses(*sides,*scores,balance=mode)[0])
            loss=torch.stack(losses).mean()
            loss.backward()
            torch.testing.assert_close(target.grad,torch.tensor(expected))
            torch.testing.assert_close(loss,torch.tensor(expected).dot(target))

    def test_alignment_and_directions(self):
        a, b = self.change['left'], self.change['right']
        order = list(a['questions']['vis']['option_ids'].values())
        def make(margin):
            return torch.tensor([margin if v == 'Yes' else 0. for v in order], requires_grad=True)
        x, y = make(.6), make(.2)
        ce, kind, loss = pair_losses(a, b, x, y)
        self.assertEqual(kind, 'change')
        self.assertAlmostEqual(float(loss), .6, places=6)
        self.assertAlmostEqual(float(pair_losses(b, a, y, x)[2]), .6, places=6)
        loss.backward()
        self.assertEqual(float(x.grad[order.index('Yes')]), -1.)
        self.assertEqual(float(y.grad[order.index('Yes')]), 1.)
        self.assertAlmostEqual(float(pair_losses(a, b, make(2.), make(0.))[2]), 0.)
        s, t = self.stable['left'], self.stable['right']
        z = make(-.4)
        js = pair_losses(s, t, z, make(.3))[2]
        self.assertGreater(float(js), 0.)
        js.backward()
        self.assertGreater(float(z.grad.norm()), 0.)
        with self.assertRaises(ValueError):
            pair_losses(b, b, x, y)
        with self.assertRaises(ValueError):
            pair_losses(s, dict(t, object_id='another'), x, y)
        rev = flat_views([dict(self.change, left=dict(a, role='design'), right=dict(b, role='design'))], True)
        other = pair_losses(a, rev[1], x, y.flip(0))
        torch.testing.assert_close(other[0], ce)
        torch.testing.assert_close(other[2], loss)

    def test_bundle_and_eval_guards(self):
        batch = self.train[:8]
        true = list(_examples(batch, 'change'))
        swap = list(_examples(batch, 'permuted'))
        self.assertEqual(sorted(b['view_id'] for a,b in true), sorted(b['view_id'] for a,b in swap))
        self.assertEqual(sum(a['object_id'] != b['object_id'] for a,b in swap), 4)
        for (a,b),(x,y) in zip(true,swap,strict=True):
            self.assertEqual((b['visibility'],b['camera'],b['support_view_ids']),
                             (y['visibility'],y['camera'],y['support_view_ids']))
        broken = deepcopy(batch)
        broken[0]['left']['role'] = 'design'
        with self.assertRaises(ValueError):
            grouped_pairs(broken)
        with self.assertRaises(ValueError):
            pair_metrics(batch, predictions(batch))
        p, q = predictions(self.dev), predictions(self.dev, True)
        out = pair_metrics(self.dev, p, q)
        self.assertEqual(out['first']['change_all_correct'], 72)
        self.assertEqual(out['first']['stable_all_correct'], 72)
        self.assertEqual(out['first']['views'], 288)
        self.assertEqual(out['first']['requests'], 576)
        sample = next(iter(p.values()))
        sample['pred'] = '?'
        self.assertEqual(pair_metrics(self.dev, p, q)['first']['invalid'], 1)
        sample['support_view_ids'] = []
        with self.assertRaises(ValueError):
            pair_metrics(self.dev, p, q)

    def test_balance_and_gradient_equivalence(self):
        x = torch.linspace(-1, 1, 32).view(8, 2, 2).requires_grad_()
        batch = self.train[:8]
        import lt.multiview as mv
        a = []
        for i, (left, right) in enumerate(mv._examples(batch, 'both')):
            ce, kind, aux = pair_losses(left, right, *x[i])
            a.append((ce, kind, aux))
        loss = torch.stack([t[0] for t in a]).mean()
        for name, w in [('change', .17), ('stable', .3)]:
            loss = loss + w * torch.stack([t[2] for t in a if t[1] == name]).mean()
        ref = torch.autograd.grad(loss, x, retain_graph=True)[0]
        for ce, kind, aux in a:
            (ce / 8 + (.17 if kind == 'change' else .3) * aux / 4).backward()
        torch.testing.assert_close(x.grad, ref)
        stats = _scales([dict(norms=dict(task=1., change=3., stable=0.))], ['change', 'stable'], .3)
        self.assertAlmostEqual(stats['pair_weights']['change'], .05)
        self.assertNotIn('stable', stats['pair_weights'])
        c = dict(pair_mode='change', pair_weights=stats['pair_weights'], pair_schedule='linear')
        self.assertAlmostEqual(sum(_weights(c, i, 4)['change'] for i in range(4)), .2)

    def test_probe_training_resume(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            stack.enter_context(patch('lt.learn.frozen_init', side_effect=lambda c,h: Toy()))
            stack.enter_context(patch('lt.learn.inputs', side_effect=lambda x,*args: x))
            stack.enter_context(patch('lt.learn.slot_info', side_effect=lambda x: []))
            stack.enter_context(patch('torch.cuda.get_rng_state', return_value=None))
            stack.enter_context(patch('torch.cuda.set_rng_state'))
            def run(name, **override):
                out = Path(folder)/name
                out.mkdir()
                c = dict(action='train', fields=['vis'], pair_mode='both', routes=['global'],
                         slots=[0], objects_per_step=8, lr=.001, k=8, soft_limit=300, probe_steps=2,
                         pair_weights=dict(change=.1, stable=.2), save_steps=[1])
                torch.manual_seed(377)
                return train_pairs(Host(), self.train[:16], c | override, out, time.monotonic())
            probe = run('probe', pair_mode='probe')
            self.assertEqual(probe['probe_valid'], dict(task=2, change=2, stable=2))
            self.assertEqual(probe['step'], 0)
            full = run('full')
            self.assertTrue(full['complete'])
            for mode in ('task', 'change', 'stable', 'permuted'):
                other = run(mode, pair_mode=mode)
                self.assertEqual(other['exposure'], full['exposure'])
                self.assertEqual(other['step'], full['step'])
            partial = run('partial', soft_limit=0)
            self.assertFalse(partial['complete'])
            path = Path(folder)/'partial/step-00001.pt'
            resumed = run('resume', resume=path, resume_sha256=digest(path))
            self.assertEqual(resumed['model_hash'], full['model_hash'])
            with self.assertRaises(ValueError):
                run('bad', resume=path, resume_sha256=digest(path), pair_mode='task')
        assert not torch.cuda.is_initialized()


if __name__ == '__main__':
    unittest.main()
