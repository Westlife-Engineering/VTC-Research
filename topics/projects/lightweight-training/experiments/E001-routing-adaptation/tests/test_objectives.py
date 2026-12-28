import copy
import unittest

import torch
from torch.nn import functional as F

from lt.objectives import (FACTORS, NONE, SINGLES, batch_counts, decompose, factors, js_bernoulli,
                           objective, scales, shifted, supplement, terms, transfer, TRANSFER)


def question(names, answer):
    letters = list('ABCDEFGHI'[:len(names)])
    opts = dict(zip(letters, names))
    return dict(question_id='qid', letters=letters, option_ids=opts, options=opts,
                target=names.index(answer),semantic_answer=answer,answer=letters[names.index(answer)],
                prompt='What?\n'+'\n'.join(f'{k}. {v}' for k,v in opts.items())+'\nAnswer.')


def inputs(visible):
    qs={'vis':question(['No','Yes'], 'Yes' if visible else 'No'),
        'type':question([NONE,'type1','type2'], 'type2' if visible else NONE),
        'loc':question(['up','down',NONE], 'up' if visible else NONE)}
    x={'vis':torch.tensor([-1.,2.]),'type':torch.tensor([0.,1.,-2.]),'loc':torch.tensor([1.,-1.,2.])}
    return {k:v.double().requires_grad_(True) for k,v in x.items()},qs


def config(names):
    return dict(fields=SINGLES,action='train',auxiliary=list(names),objects_per_step=3)


class TestObjectives(unittest.TestCase):
    def test_teacher_gradients_and_masks(self):
        for positive in (True,False):
            x,qs=inputs(positive)
            vals=transfer(x,qs)
            for name in TRANSFER:
                self.assertEqual(terms(config([name])),(name,))
                grads=torch.autograd.grad(vals[name],tuple(x.values()),allow_unused=True,retain_graph=True)
                observed=[g is not None and bool(torch.any(g!=0)) for g in grads]
                from_vis=(name=='vis_teacher' or name in ('directed','direct_truth') and positive)
                self.assertEqual(observed, [not from_vis,from_vis,from_vis])
                self.assertGreaterEqual(float(vals[name]),0.)
            self.assertIs(vals['directed'],vals['vis_teacher' if positive else 'attr_teacher'])
            v=x['vis'][1]-x['vis'][0]
            a=torch.tensor([1.,-1.],dtype=torch.double)
            manual=F.binary_cross_entropy_with_logits(a,v.sigmoid().expand_as(a))
            own=F.binary_cross_entropy_with_logits(v,v.sigmoid())
            torch.testing.assert_close(vals['vis_teacher'],manual-own)

    def test_exclusive_transfer_coefficient(self):
        norms=dict(task=1.,**{k:2. for k in TRANSFER})
        coeff=scales([dict(norms=norms)]*3,.3,TRANSFER)
        for x in coeff['all_weights'].values():
            self.assertAlmostEqual(x,.15)
        for bundle in (TRANSFER,('vis_teacher','winner')):
            with self.assertRaises(AssertionError):
                terms(config(bundle))

    def test_ce_and_gradient_identity(self):
        torch.manual_seed(42)
        for n in (5,9):
            for index in range(n):
                names = [f'c{i}' for i in range(n)]
                names[index]=NONE
                for answer in (NONE,names[(index+1)%n]):
                    q=question(names,answer)
                    x=torch.randn(n,dtype=torch.double,requires_grad=True)
                    gate,cond,best,margin=decompose(x,q)
                    parts=gate if answer==NONE else gate+cond
                    ce=-x.log_softmax(0)[q['target']]
                    self.assertEqual(cond is None,answer==NONE)
                    torch.testing.assert_close(ce,parts)
                    torch.testing.assert_close(torch.autograd.grad(ce,x),torch.autograd.grad(parts,x))
                    self.assertTrue(torch.isfinite(best+margin))

    def test_conditional_invariant_to_null_logit(self):
        x,qs=inputs(True)
        value=factors(x,qs)['conditional']
        grad=torch.autograd.grad(value,(x['type'],x['loc']))
        self.assertEqual(float(grad[0][0]),0)
        self.assertEqual(float(grad[1][-1]),0)
        self.assertLess(float(grad[0][-1]),0)
        self.assertLess(float(grad[1][0]),0)
        x['type']=torch.tensor([1e5,1.,-2.],dtype=torch.double)
        torch.testing.assert_close(factors(x,qs)['conditional'],value)

    def test_winner_negatives_and_agreement(self):
        x,qs=inputs(False)
        v=factors(x,qs)
        self.assertIsNone(v['conditional'])
        g=torch.autograd.grad(v['winner'],x['type'],retain_graph=True)[0]
        self.assertLess(float(g[0]),0)
        self.assertGreater(float(g[1]),0)
        self.assertEqual(float(g[2]),0)
        grad=torch.autograd.grad(v['agreement'],tuple(x.values()))
        self.assertTrue(all(torch.isfinite(t).all() and t.abs().sum()>0 for t in grad))
        x=torch.tensor(1.3,dtype=torch.double,requires_grad=True)
        self.assertAlmostEqual(float(js_bernoulli([x]*3)),0.,places=12)
        loss=js_bernoulli([10000*x,-10000*x,x])
        self.assertTrue(torch.isfinite(loss+torch.autograd.grad(loss,x)[0]))

    def test_order_and_identity(self):
        x,q=inputs(True)
        shown=copy.deepcopy(q)
        original=factors(x,q)
        for k in SINGLES:
            candidate=shifted(q[k])
            self.assertEqual(candidate['semantic_answer'],q[k]['semantic_answer'])
            self.assertNotEqual(candidate['answer'],q[k]['answer'])
            self.assertNotEqual(candidate['question_id'],q[k]['question_id'])
            if k!='vis':
                self.assertEqual(supplement(q,'repeat_'+k),candidate)
        variant=factors({k:v.roll(-1) for k,v in x.items()},{k:shifted(v) for k,v in q.items()})
        for name in FACTORS:
            torch.testing.assert_close(original[name],variant[name])
        self.assertEqual(q,shown)

    def test_mixed_batch_average(self):
        rows=[]; expected=[]; actual=[]; task=[]
        for visible in (True,False,True):
            _,q=inputs(visible)
            rows.append(dict(questions=q,role='train',support_role='train',
                             visibility='visible' if visible else 'normal'))
        batch=[dict(i=i) for i in range(3)]
        denom=batch_counts(rows,batch,FACTORS)
        self.assertEqual(denom,dict(conditional=2,winner=3,agreement=3))
        weight={k:.17 for k in FACTORS}
        for i,row in enumerate(rows):
            q=row['questions']
            logits=torch.tensor([[0.,1.,2.],[1.,-1.,0.],[.2,-4.,.3]],dtype=torch.double,requires_grad=True)+i
            ex=[((None,None,list(range(len(q[k]['letters'])))),q[k]) for k in SINGLES]
            values={k:logits[j,p[2]] for j,(k,(p,_)) in enumerate(zip(SINGLES,ex))}
            ce=torch.stack([-values[k].log_softmax(0)[q[k]['target']] for k in SINGLES])
            task.append(ce.mean())
            loss,rec=objective(None,None,None,row,config(FACTORS),ex,logits,ce,denom,weight)
            actual.append(loss)
            expected.append(factors(values,q))
            self.assertAlmostEqual(float(loss),rec['objective'])
        average=torch.stack(task).mean()
        for name in FACTORS:
            average+=weight[name]*torch.stack([r[name] for r in expected if r[name] is not None]).mean()
        torch.testing.assert_close(torch.stack(actual).mean(),average)

    def test_extra_question_counts_once(self):
        class Toy:
            def pack(self,slots,q,model):
                return [1,2,3],None,list(range(len(q['letters'])))
            def logits(self,examples):
                self.seen=examples
                return torch.zeros(1,4,dtype=torch.float32,requires_grad=True)
        h=Toy()
        x,q=inputs(True)
        q['binding']=question(['A@0','B@0','B@1',NONE],'A@0')
        ce=torch.ones(3)
        for key,options in [('repeat_loc',3),('repeat_type',3),('binding',4)]:
            loss,audit=objective(h,None,None,dict(questions=q),config([key]),[1,2,3],None,ce,
                                 {key:3},{key:1./3.})
            self.assertEqual(len(h.seen),1)
            self.assertAlmostEqual(float(loss),1+float(torch.tensor(options).log())/3,places=6)
            self.assertEqual(audit['extra']['length'],3)

    def test_guardrails_and_scales(self):
        for names in ((),('bad',),('conditional','binding'),('binding','binding')):
            with self.assertRaises(AssertionError):
                terms(config(names))
        x,q=inputs(True)
        q['vis']=inputs(False)[1]['vis']
        with self.assertRaises(AssertionError):
            factors(x,q)
        with self.assertRaises(AssertionError):
            batch_counts([dict(role='design')],[dict(i=0)],FACTORS)
        s=scales([dict(norms=dict(task=3.,conditional=1.,winner=0.1,agreement=4.))]*3,.3)
        self.assertAlmostEqual(s['all_weights']['conditional'],.3)
        self.assertEqual(s['all_weights']['winner'],1.)
        self.assertAlmostEqual(s['all_weights']['agreement'],.075)

if __name__=='__main__':
    unittest.main()
